"""
Infraestrutura transversal: logging e conexao DuckDB.

Duas decisoes de engenharia moram aqui.

1. Logging no lugar de print. O print do v1 sumia do log do Airflow com
   buffering e nao carregava timestamp nem nivel. Com logging, a mesma linha
   aparece no terminal e no log da task, e da para filtrar por severidade
   quando algo quebra as duas da manha.

2. Conexao DuckDB sempre com teto de memoria. Sem 'SET memory_limit', o
   DuckDB assume ~80% da RAM da MAQUINA, nao do container. Dentro de um
   container limitado, ele planeja usar memoria que nao existe e o processo
   morre por OOM kill (exit 137) sem stacktrace nenhum. Com memory_limit e
   temp_directory configurados, ele derrama em disco em vez de morrer.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager

import duckdb

from finpulse.config import Settings, get_settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_configured = False


def setup_logging(level: int | str | None = None) -> None:
    """
    Configura o logging raiz uma unica vez por processo.

    Nao mexe na configuracao se o Airflow ja instalou os handlers dele,
    caso contrario a saida da task apareceria duplicada no log.
    """
    global _configured
    if _configured:
        return

    resolved = level or os.getenv("FINPULSE_LOG_LEVEL", "INFO")
    root = logging.getLogger()

    if not root.handlers:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        root.addHandler(handler)

    root.setLevel(resolved)
    logging.getLogger("finpulse").setLevel(resolved)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Logger nomeado sob o namespace 'finpulse'."""
    setup_logging()
    return logging.getLogger(f"finpulse.{name}")


@contextmanager
def duckdb_connection(
    settings: Settings | None = None,
    *,
    read_only_pragmas: bool = False,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """
    Abre uma conexao DuckDB em memoria com limites explicitos de recurso.

    Args:
        settings: configuracao do projeto. Usa get_settings() se omitido.
        read_only_pragmas: quando True, otimiza para leitura pura
            (desliga a preservacao de ordem de insercao, o que reduz
            bastante o pico de memoria em agregacoes grandes).

    Yields:
        Conexao pronta para uso. Fechada ao sair do bloco, inclusive em erro.
    """
    settings = settings or get_settings()
    settings.ensure_dirs()

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")
        con.execute(f"SET threads={settings.duckdb_threads}")
        # Sem temp_directory o spill nao acontece e o limite acima vira erro
        # "Out of Memory" em vez de degradacao graciosa para disco.
        con.execute(f"SET temp_directory='{settings.temp_dir}'")
        if read_only_pragmas:
            con.execute("SET preserve_insertion_order=false")

        log = get_logger("runtime")
        log.debug(
            "DuckDB conectado (memory_limit=%s, threads=%s, temp=%s)",
            settings.duckdb_memory_limit,
            settings.duckdb_threads,
            settings.temp_dir,
        )
        yield con
    finally:
        con.close()


def register_transactions_view(
    con: duckdb.DuckDBPyConnection,
    settings: Settings | None = None,
    view_name: str = "v_raw_transactions",
) -> int:
    """
    Registra a view sobre a camada Bronze e devolve a contagem de linhas.

    union_by_name casa as colunas pelo nome, e nao pela posicao no arquivo.
    """
    settings = settings or get_settings()
    glob = settings.transactions_glob.replace("\\", "/")

    con.execute(
        f"""
        CREATE OR REPLACE VIEW {view_name} AS
        SELECT
            user_id,
            timestamp,
            amount,
            transaction_type,
            category,
            is_fraud,
            cenario
        FROM read_parquet('{glob}', union_by_name=true)
        """
    )
    total = con.execute(f"SELECT COUNT(*) FROM {view_name}").fetchone()[0]

    if total == 0:
        raise RuntimeError(
            f"Camada Bronze vazia em {settings.transactions_dir}. "
            "Rode a geracao antes de processar."
        )
    return int(total)
