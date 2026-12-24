"""
Camadas Silver e Gold: modelagem dimensional sobre a Bronze.

Duas tabelas saem daqui, no formato Star Schema que o Power BI consome:

  fato_diaria_transacoes  grao: dia x canal x categoria
  dim_perfil_cliente      grao: user_id

Os nomes de coluna do v1 foram preservados integralmente. Isso e uma decisao
de compatibilidade, nao de estilo: existe um .pbix em producao com medidas DAX
apontando para esses nomes, e renomear coluna em camada Gold quebra relatorio
sem aviso. As colunas novas (taxa_fraude, qtd_usuarios_distintos) sao aditivas
e nao afetam nada do que ja existe.

O processamento inteiro acontece dentro do DuckDB, com COPY direto para
Parquet. Em nenhum momento o conjunto completo passa por pandas, que era o
caminho mais curto para um OOM kill dentro do container.
"""

from __future__ import annotations

import time

from finpulse.config import Settings, get_settings
from finpulse.runtime import duckdb_connection, get_logger, register_transactions_view

log = get_logger("analytics")


# Dinheiro e somado como DECIMAL. Com DOUBLE, a soma em paralelo muda na ultima
# casa conforme a ordem das linhas, e duas execucoes iguais dariam bytes diferentes.
SQL_FATO_DIARIA = """
CREATE OR REPLACE TABLE fato_diaria_transacoes AS
SELECT
    CAST(timestamp AS DATE)                            AS data_transacao,
    transaction_type,
    category,
    COUNT(*)                                           AS qtd_transacoes,
    COUNT(DISTINCT user_id)                            AS qtd_usuarios_distintos,
    SUM(valor)::DOUBLE                                 AS volume_total,
    SUM(valor)::DOUBLE / COUNT(*)                      AS ticket_medio,
    SUM(is_fraud)                                      AS qtd_fraudes,
    SUM(CASE WHEN is_fraud = 1 THEN valor ELSE 0 END)::DOUBLE AS volume_fraude,
    SUM(is_fraud) * 1.0 / NULLIF(COUNT(*), 0)          AS taxa_fraude
FROM (SELECT *, amount::DECIMAL(18, 2) AS valor FROM v_raw_transactions)
GROUP BY 1, 2, 3
ORDER BY 1, 2, 3
"""

SQL_DIM_PERFIL = """
CREATE OR REPLACE TABLE dim_perfil_cliente AS
SELECT
    user_id,
    COUNT(*)          AS total_transacoes,
    SUM(valor)::DOUBLE            AS volume_total_gastos,
    SUM(valor)::DOUBLE / COUNT(*) AS ticket_medio_cliente,
    MAX(amount)       AS maior_transacao,
    SUM(is_fraud)     AS total_fraudes_sofridas,
    CASE
        WHEN SUM(is_fraud) > 0     THEN 'ALTO RISCO'
        WHEN SUM(valor) > 50000    THEN 'ALTO VALOR'
        ELSE 'PADRAO'
    END               AS perfil_risco
FROM (SELECT *, amount::DECIMAL(18, 2) AS valor FROM v_raw_transactions)
GROUP BY user_id
"""


def run_analytics(settings: Settings | None = None) -> dict:
    """
    Le a camada Bronze completa e materializa as tabelas Gold em Parquet.

    Returns:
        Metadados da execucao: linhas lidas, linhas escritas por tabela e
        duracao. Esse dicionario vai para o XCom da DAG e serve de trilha de
        auditoria quando o numero do dashboard nao bate com o esperado.
    """
    settings = settings or get_settings()
    settings.ensure_dirs()

    started = time.perf_counter()

    with duckdb_connection(settings, read_only_pragmas=True) as con:
        total_rows = register_transactions_view(con, settings)
        log.info("Bronze registrada | %s linhas no data lake", f"{total_rows:,}")

        log.info("Materializando fato_diaria_transacoes...")
        con.execute(SQL_FATO_DIARIA)
        fato_rows = con.execute("SELECT COUNT(*) FROM fato_diaria_transacoes").fetchone()[0]
        _copy_to_parquet(con, "fato_diaria_transacoes", settings.fato_diaria_path)

        log.info("Materializando dim_perfil_cliente...")
        con.execute(SQL_DIM_PERFIL)
        dim_rows = con.execute("SELECT COUNT(*) FROM dim_perfil_cliente").fetchone()[0]
        _copy_to_parquet(con, "dim_perfil_cliente", settings.dim_perfil_path)

    elapsed = time.perf_counter() - started
    log.info(
        "Gold concluida em %.2fs | fato=%s linhas | dim=%s linhas",
        elapsed,
        f"{fato_rows:,}",
        f"{dim_rows:,}",
    )

    return {
        "bronze_rows": int(total_rows),
        "fato_diaria_rows": int(fato_rows),
        "dim_perfil_rows": int(dim_rows),
        "elapsed_seconds": round(elapsed, 3),
    }


def _copy_to_parquet(con, table: str, destination) -> None:
    """
    Exporta uma tabela do DuckDB para Parquet com escrita atomica.

    Grava em arquivo temporario e so entao renomeia. Sem isso, uma falha no
    meio do COPY deixaria um Parquet truncado no lugar do arquivo bom, e a
    proxima leitura do Power BI encontraria dado pela metade em vez de
    dado antigo. Rename dentro do mesmo filesystem e atomico.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(".parquet.tmp")

    con.execute(
        f"COPY {table} TO '{str(tmp_path).replace(chr(92), '/')}' "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    tmp_path.replace(destination)
    log.info("Exportado -> %s", destination)


if __name__ == "__main__":
    run_analytics()
