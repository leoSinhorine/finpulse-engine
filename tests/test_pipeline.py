"""Testes de geracao, Gold, qualidade, carga e configuracao."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest


# ---------------------------------------------------------------------------
# Camada Bronze
# ---------------------------------------------------------------------------
def test_lote_respeita_schema_e_dia(settings):
    """O lote gerado adere ao contrato e nao vaza para outro dia calendario."""
    from finpulse.generator import BRONZE_SCHEMA, generate_transactions_batch

    dia = date(2026, 3, 15)
    df = generate_transactions_batch(20_000, dia, np.random.default_rng(7))

    assert len(df) == 20_000
    assert list(df.columns) == list(BRONZE_SCHEMA.keys())
    assert df["amount"].min() >= 1.0
    assert df["amount"].max() <= 50_000.0
    assert set(df["is_fraud"].unique()) == {0, 1}
    assert df["timestamp"].dt.date().unique().to_list() == [dia]


def test_geracao_e_deterministica(settings):
    """Mesma seed e mesmo dia produzem exatamente o mesmo lote."""
    from finpulse.generator import generate_transactions_batch

    dia = date(2026, 3, 15)
    a = generate_transactions_batch(500, dia, np.random.default_rng(99))
    b = generate_transactions_batch(500, dia, np.random.default_rng(99))
    assert a.equals(b)


def test_fraude_tem_padrao_de_comportamento(settings):
    """Cada tipo de fraude precisa se desviar do perfil do proprio cliente."""
    from finpulse.generator import USER_ID_MIN, build_profiles, generate_transactions_batch

    perfis = build_profiles(1_000, 42)
    df = generate_transactions_batch(200_000, date(2026, 3, 15), np.random.default_rng(7), perfis)
    cliente = df["user_id"].to_numpy() - USER_ID_MIN
    razao = df["amount"].to_numpy() / np.exp(perfis.log_amount[cliente])
    hora = df["timestamp"].dt.hour().to_numpy()
    distancia = 12 - np.abs(np.abs(hora - perfis.hour[cliente]) - 12)
    cenario = df["cenario"].to_numpy()

    assert np.median(razao[cenario == "FRAUDE_VALOR"]) > 5
    assert np.median(distancia[cenario == "FRAUDE_HORARIO"]) > 8
    assert np.median(distancia[cenario == "NORMAL"]) < 4
    # Casos dificeis: tambem existe cliente legitimo com valor muito alto.
    assert np.median(razao[cenario == "LEGITIMO_VALOR"]) > 4


def test_rotulo_tem_ruido(settings):
    """Nem toda fraude e reportada, e algumas compras boas sao contestadas."""
    from finpulse.generator import generate_transactions_batch

    df = generate_transactions_batch(200_000, date(2026, 3, 15), np.random.default_rng(7))
    fraude = df["cenario"].str.starts_with("FRAUDE").to_numpy()
    rotulo = df["is_fraud"].to_numpy()
    assert 0.90 < rotulo[fraude].mean() < 1.0
    assert 0 < rotulo[~fraude].mean() < 0.002


def test_bronze_e_idempotente(settings):
    """
    Reexecutar o mesmo dia nao pode duplicar linha nem mudar o conteudo.
    """
    from finpulse.generator import generate_day, partition_path
    from finpulse.runtime import duckdb_connection, register_transactions_view

    dia = date(2026, 3, 15)
    generate_day(dia, settings=settings)
    primeira = pl.read_parquet(partition_path(dia, settings) / "*.parquet")
    generate_day(dia, settings=settings)
    segunda = pl.read_parquet(partition_path(dia, settings) / "*.parquet")
    assert primeira.equals(segunda)

    with duckdb_connection(settings) as con:
        total = register_transactions_view(con, settings)

    assert total == settings.gen_rows_per_day


def test_dias_diferentes_acumulam(settings):
    """Idempotencia por particao nao pode virar sobrescrita do lake inteiro."""
    from finpulse.generator import generate_day
    from finpulse.runtime import duckdb_connection, register_transactions_view

    generate_day(date(2026, 3, 15), settings=settings)
    generate_day(date(2026, 3, 16), settings=settings)

    with duckdb_connection(settings) as con:
        total = register_transactions_view(con, settings)

    assert total == settings.gen_rows_per_day * 2


def test_dry_run_nao_escreve(settings):
    """O modo de simulacao nao pode tocar em disco."""
    from finpulse.generator import generate_day, partition_path

    dia = date(2026, 3, 15)
    generate_day(dia, settings=settings, dry_run=True)
    assert not list(partition_path(dia, settings).glob("*.parquet"))


# ---------------------------------------------------------------------------
# Camada Gold e qualidade
# ---------------------------------------------------------------------------
def test_gold_preserva_contrato_do_powerbi(gold, settings):
    """Os nomes de coluna do v1 nao podem mudar: existe DAX apontando neles."""
    import pandas as pd

    fato = pd.read_parquet(settings.fato_diaria_path)
    esperadas = {
        "data_transacao",
        "transaction_type",
        "category",
        "qtd_transacoes",
        "volume_total",
        "ticket_medio",
        "qtd_fraudes",
        "volume_fraude",
    }
    assert esperadas.issubset(set(fato.columns))
    assert (fato["qtd_fraudes"] <= fato["qtd_transacoes"]).all()

    dim = pd.read_parquet(settings.dim_perfil_path)
    assert dim["user_id"].is_unique
    assert set(dim["perfil_risco"].unique()).issubset(
        {"ALTO RISCO", "ALTO VALOR", "PADRAO"}
    )


def test_gold_e_identica_ao_reprocessar(gold, settings):
    """Nem a ultima casa decimal pode mudar entre duas execucoes."""
    from finpulse.analytics import run_analytics

    def ler() -> list[pl.DataFrame]:
        return [
            pl.read_parquet(settings.fato_diaria_path),
            pl.read_parquet(settings.dim_perfil_path).sort("user_id"),
        ]

    primeira = ler()
    run_analytics(settings)
    assert all(a.equals(b) for a, b in zip(primeira, ler(), strict=True))


def test_portao_de_qualidade_aprova_dado_bom(gold, settings):
    from finpulse.quality import validate_dim_perfil, validate_fato_diaria

    assert validate_fato_diaria(settings) > 0
    assert validate_dim_perfil(settings) > 0


def test_portao_de_qualidade_bloqueia_dado_corrompido(gold, settings):
    """
    Injeta a corrupcao mais perigosa possivel: mais fraudes que transacoes.

    E perigosa porque nao gera erro em lugar nenhum do pipeline, so um numero
    errado no dashboard. Se este teste passar, o portao esta funcionando.
    """
    import pandas as pd

    from finpulse.quality import DataQualityError, validate_fato_diaria

    df = pd.read_parquet(settings.fato_diaria_path)
    df.loc[0, "qtd_fraudes"] = int(df.loc[0, "qtd_transacoes"]) + 10
    df.to_parquet(settings.fato_diaria_path, index=False)

    with pytest.raises(DataQualityError, match="fato_diaria_transacoes"):
        validate_fato_diaria(settings)


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
def test_carga_no_sqlite(gold, settings):
    import sqlite3

    from finpulse.database import load_to_warehouse

    load_to_warehouse(settings)
    resultado = load_to_warehouse(settings)  # a segunda carga nao pode duplicar
    assert resultado["fato_diaria_transacoes"] > 0
    assert resultado["dim_perfil_cliente"] > 0

    con = sqlite3.connect(settings.dw_sqlite_path)
    tabelas = {
        row[0]
        for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    linhas = con.execute("SELECT COUNT(*) FROM fato_diaria_transacoes").fetchone()[0]
    con.close()
    assert linhas == resultado["fato_diaria_transacoes"]
    assert {"fato_diaria_transacoes", "dim_perfil_cliente"}.issubset(tabelas)


# ---------------------------------------------------------------------------
# Configuracao
# ---------------------------------------------------------------------------
def test_config_rejeita_valor_invalido(tmp_path, monkeypatch):
    from finpulse.config import get_settings

    monkeypatch.setenv("FINPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BRONZE_WRITE_MODE", "apagar_tudo")
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="BRONZE_WRITE_MODE"):
        get_settings()
    get_settings.cache_clear()


def test_postgres_exige_database_url(tmp_path, monkeypatch):
    from finpulse.config import get_settings

    monkeypatch.setenv("FINPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BRONZE_WRITE_MODE", "overwrite_partition")
    monkeypatch.setenv("DW_TARGET", "postgres")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="DATABASE_URL"):
        get_settings()
    get_settings.cache_clear()
