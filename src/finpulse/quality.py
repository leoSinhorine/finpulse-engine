"""
Portao de qualidade de dados.

Este modulo existe para uma coisa: impedir que dado corrompido chegue ao
Power BI. Ele roda entre a camada Gold e o Data Warehouse e levanta excecao
quando um contrato e violado, o que faz a task do Airflow falhar e interrompe
as tasks a jusante.

Um ponto que costuma passar batido: validar so o formato nao adianta. As
checagens abaixo incluem invariantes de negocio (fraude nunca pode superar o
total de transacoes, volume de fraude nunca pode superar o volume total)
porque sao exatamente essas as quebras que geram numero errado no dashboard
sem gerar erro nenhum no pipeline.
"""

from __future__ import annotations

import time

import pandas as pd
import pyarrow.parquet as pq

try:  # pandera >= 0.20 separa o backend pandas em submodulo proprio
    import pandera.pandas as pa
    from pandera.pandas import Check, Column, DataFrameSchema
except ImportError:  # pragma: no cover - compatibilidade com versoes antigas
    import pandera as pa
    from pandera import Check, Column, DataFrameSchema

from finpulse.config import Settings, get_settings
from finpulse.runtime import get_logger

log = get_logger("quality")

PERFIS_VALIDOS = ["ALTO RISCO", "ALTO VALOR", "PADRAO"]


class DataQualityError(RuntimeError):
    """Erro de contrato de dados. Interrompe a DAG deliberadamente."""


# ---------------------------------------------------------------------------
# Contratos
# ---------------------------------------------------------------------------
SCHEMA_FATO_DIARIA = DataFrameSchema(
    {
        "data_transacao": Column("datetime64[ns]", nullable=False, coerce=True),
        "transaction_type": Column(str, nullable=False),
        "category": Column(str, nullable=False),
        "qtd_transacoes": Column(int, Check.gt(0), nullable=False, coerce=True),
        "qtd_usuarios_distintos": Column(int, Check.ge(0), nullable=False, coerce=True),
        "volume_total": Column(float, Check.ge(0), nullable=False, coerce=True),
        "ticket_medio": Column(float, Check.gt(0), nullable=False, coerce=True),
        "qtd_fraudes": Column(int, Check.ge(0), nullable=False, coerce=True),
        "volume_fraude": Column(float, Check.ge(0), nullable=False, coerce=True),
        "taxa_fraude": Column(float, Check.in_range(0, 1), nullable=False, coerce=True),
    },
    checks=[
        Check(
            lambda df: df["qtd_fraudes"] <= df["qtd_transacoes"],
            name="fraudes_nao_excedem_transacoes",
            error="qtd_fraudes maior que qtd_transacoes",
        ),
        Check(
            lambda df: df["volume_fraude"] <= df["volume_total"] + 1e-6,
            name="volume_fraude_nao_excede_volume_total",
            error="volume_fraude maior que volume_total",
        ),
        Check(
            lambda df: df["qtd_usuarios_distintos"] <= df["qtd_transacoes"],
            name="usuarios_nao_excedem_transacoes",
            error="qtd_usuarios_distintos maior que qtd_transacoes",
        ),
    ],
    strict=False,
    name="fato_diaria_transacoes",
)

SCHEMA_DIM_PERFIL = DataFrameSchema(
    {
        "user_id": Column(int, nullable=False, unique=True, coerce=True),
        "total_transacoes": Column(int, Check.gt(0), nullable=False, coerce=True),
        "volume_total_gastos": Column(float, Check.ge(0), nullable=False, coerce=True),
        "ticket_medio_cliente": Column(float, Check.gt(0), nullable=False, coerce=True),
        "maior_transacao": Column(float, Check.gt(0), nullable=False, coerce=True),
        "total_fraudes_sofridas": Column(int, Check.ge(0), nullable=False, coerce=True),
        "perfil_risco": Column(str, Check.isin(PERFIS_VALIDOS), nullable=False),
    },
    checks=[
        Check(
            lambda df: df["total_fraudes_sofridas"] <= df["total_transacoes"],
            name="fraudes_nao_excedem_transacoes_do_cliente",
            error="total_fraudes_sofridas maior que total_transacoes",
        ),
        Check(
            lambda df: df["maior_transacao"] >= df["ticket_medio_cliente"] - 1e-6,
            name="maior_transacao_coerente_com_ticket_medio",
            error="maior_transacao menor que o ticket medio do cliente",
        ),
    ],
    strict=False,
    name="dim_perfil_cliente",
)

SCHEMA_FATO_SCORE = DataFrameSchema(
    {
        "user_id": Column(int, nullable=False, coerce=True),
        "timestamp": Column("datetime64[ns]", nullable=False, coerce=True),
        "amount": Column(float, Check.gt(0), nullable=False, coerce=True),
        "score_fraude": Column(float, nullable=False, coerce=True),
        "predicted_fraud": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
        "is_fraud": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
        "conjunto": Column(str, Check.isin(["TREINO", "TESTE"]), nullable=False),
    },
    strict=False,
    name="fato_score_fraude",
)


def _validate_frame(df: pd.DataFrame, schema: DataFrameSchema) -> None:
    """
    Aplica um contrato e converte a falha em DataQualityError legivel.

    lazy=True e essencial: sem isso o Pandera para na primeira violacao e o
    engenheiro corrige um problema por execucao. Com lazy, o log traz todas
    as violacoes de uma vez.
    """
    if df.empty:
        raise DataQualityError(f"Tabela '{schema.name}' esta vazia")

    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        failures = exc.failure_cases
        resumo = (
            failures[["check", "failure_case"]]
            .head(20)
            .to_string(index=False)
        )
        raise DataQualityError(
            f"Validacao falhou em '{schema.name}' "
            f"({len(failures)} violacao(oes)).\n{resumo}"
        ) from exc

    log.info("Contrato validado: %s (%s linhas)", schema.name, f"{len(df):,}")


def validate_fato_diaria(settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    df = pd.read_parquet(settings.fato_diaria_path)
    _validate_frame(df, SCHEMA_FATO_DIARIA)
    return len(df)


def validate_dim_perfil(settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    df = pd.read_parquet(settings.dim_perfil_path)
    _validate_frame(df, SCHEMA_DIM_PERFIL)
    return len(df)


def validate_fato_score(settings: Settings | None = None) -> int:
    """Valida TODAS as linhas do score, em lotes para nao encher a memoria."""
    settings = settings or get_settings()
    if not settings.fato_score_path.exists():
        raise DataQualityError("fato_score_fraude nao foi gerada")

    total = 0
    for batch in pq.ParquetFile(settings.fato_score_path).iter_batches(batch_size=500_000):
        _validate_frame(batch.to_pandas(), SCHEMA_FATO_SCORE)
        total += batch.num_rows
    if total == 0:
        raise DataQualityError("fato_score_fraude esta vazia")
    return total


def run_quality_checks(settings: Settings | None = None) -> dict:
    """
    Executa os contratos da camada Gold. O score e validado depois, em
    validate_fato_score, porque so existe apos o modelo rodar.

    Raises:
        DataQualityError: qualquer contrato violado. A excecao propaga de
            proposito para que o Airflow marque a task como falha e as tasks
            a jusante nao rodem.
    """
    settings = settings or get_settings()
    started = time.perf_counter()

    log.info("Iniciando portao de qualidade")
    resultado = {
        "fato_diaria_rows": validate_fato_diaria(settings),
        "dim_perfil_rows": validate_dim_perfil(settings),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    log.info("Portao de qualidade aprovado em %.2fs", resultado["elapsed_seconds"])
    return resultado


if __name__ == "__main__":
    run_quality_checks()
