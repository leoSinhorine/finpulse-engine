"""
Carga das tabelas Gold no Data Warehouse.

Duas mudancas em relacao ao v1.

1. Adapter de destino. O v1 gravava direto em SQLite via sqlite3. Aqui o
   destino e escolhido por variavel de ambiente: sqlite para rodar local sem
   infraestrutura, postgres para quando o DW for gerenciado. O restante do
   pipeline nao sabe nem precisa saber qual dos dois esta ativo.

2. Carga em lotes. O Parquet e lido e gravado aos poucos, entao o pico de
   memoria nao cresce com o tamanho da tabela.

Do modelo, so os alertas vao para o banco. O score de todas as transacoes fica
em Parquet, que e mais leve para consultar em volume.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from finpulse.config import Settings, get_settings
from finpulse.runtime import get_logger

log = get_logger("database")


@contextmanager
def _connection(settings: Settings):
    """Abre a conexao correta conforme DW_TARGET e garante o fechamento."""
    if settings.dw_target == "sqlite":
        settings.dw_sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(settings.dw_sqlite_path)
        try:
            # WAL reduz bloqueio de escrita e acelera cargas sequenciais.
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            yield con
            con.commit()
        finally:
            con.close()
    else:
        from sqlalchemy import create_engine

        engine = create_engine(settings.dw_database_url, pool_pre_ping=True)
        try:
            with engine.begin() as conn:
                yield conn
        finally:
            engine.dispose()


def _iter_parquet_batches(path: Path, batch_rows: int) -> Iterator[pd.DataFrame]:
    """Percorre um Parquet em lotes de linhas, sem carregar o arquivo inteiro."""
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=batch_rows):
        yield batch.to_pandas()


def load_table(
    source: Path,
    table_name: str,
    settings: Settings,
) -> int:
    """
    Carrega um Parquet em uma tabela do DW, substituindo o conteudo anterior.

    O primeiro lote usa if_exists='replace' (recria a tabela com o schema
    correto) e os seguintes usam 'append'. Assim o replace acontece uma unica
    vez, e nao a cada lote, o que apagaria o que acabou de ser escrito.
    """
    if not source.exists():
        log.warning("Fonte ausente, tabela ignorada: %s", source)
        return 0

    started = time.perf_counter()
    total = 0

    with _connection(settings) as con:
        for index, chunk in enumerate(
            _iter_parquet_batches(source, settings.dw_load_chunk_rows)
        ):
            chunk.to_sql(
                table_name,
                con,
                if_exists="replace" if index == 0 else "append",
                index=False,
                method="multi" if settings.dw_target == "postgres" else None,
                chunksize=10_000,
            )
            total += len(chunk)

    log.info(
        "Tabela '%s' carregada | %s linhas | %.2fs",
        table_name,
        f"{total:,}",
        time.perf_counter() - started,
    )
    return total


def load_to_warehouse(settings: Settings | None = None) -> dict:
    """
    Ponto de entrada da task do Airflow: carrega as tres tabelas do modelo.

    Returns:
        Linhas carregadas por tabela e duracao total.
    """
    settings = settings or get_settings()
    started = time.perf_counter()

    destino = (
        str(settings.dw_sqlite_path)
        if settings.dw_target == "sqlite"
        else "postgres (DATABASE_URL)"
    )
    log.info("Iniciando carga no DW | destino=%s", destino)

    resultado = {
        "fato_diaria_transacoes": load_table(
            settings.fato_diaria_path, "fato_diaria_transacoes", settings
        ),
        "dim_perfil_cliente": load_table(
            settings.dim_perfil_path, "dim_perfil_cliente", settings
        ),
        "fato_alertas_fraude": load_table(
            settings.fato_alertas_path, "fato_alertas_fraude", settings
        ),
    }
    resultado["elapsed_seconds"] = round(time.perf_counter() - started, 3)

    _create_indexes(settings)

    log.info("Carga concluida em %.2fs", resultado["elapsed_seconds"])
    return resultado


def _create_indexes(settings: Settings) -> None:
    """
    Cria indices de leitura depois da carga.

    Depois e nao antes de proposito: indice existente durante insercao em
    massa custa reescrita de arvore a cada lote. Criar no fim e mais rapido.
    """
    indexes = {
        "ix_fato_diaria_data": "fato_diaria_transacoes (data_transacao)",
        "ix_dim_perfil_user": "dim_perfil_cliente (user_id)",
        "ix_fato_alertas_user": "fato_alertas_fraude (user_id)",
    }

    try:
        with _connection(settings) as con:
            for name, target in indexes.items():
                statement = f"CREATE INDEX IF NOT EXISTS {name} ON {target}"
                if settings.dw_target == "sqlite":
                    con.execute(statement)
                else:
                    from sqlalchemy import text

                    con.execute(text(statement))
        log.info("Indices verificados no DW")
    except Exception as exc:  # noqa: BLE001 - indice ausente nao invalida a carga
        log.warning("Nao foi possivel criar indices: %s", exc)


def preview(table: str = "fato_diaria_transacoes", limit: int = 5) -> pd.DataFrame:
    """Utilitario de inspecao manual, usado em debug e nos testes de fumaca."""
    settings = get_settings()
    if settings.dw_target != "sqlite":
        raise NotImplementedError("preview() implementado apenas para SQLite")

    with closing(sqlite3.connect(settings.dw_sqlite_path)) as con:
        return pd.read_sql_query(f"SELECT * FROM {table} LIMIT {limit}", con)


if __name__ == "__main__":
    load_to_warehouse()
