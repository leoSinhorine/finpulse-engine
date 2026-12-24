"""Testes do modelo: vazamento de dados, metricas e fluxo completo."""

from __future__ import annotations

import json
from datetime import date, datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest

from finpulse.fraud_model import (
    FEATURE_COLUMNS,
    SQL_FEATURES,
    evaluate,
    rule_score,
    run_fraud_detection,
    split_date,
)
from finpulse.generator import generate_range
from finpulse.quality import DataQualityError, validate_fato_score
from finpulse.runtime import duckdb_connection


def _features(settings, rows: list[tuple[datetime, float]]) -> pd.DataFrame:
    """Calcula as features de um unico cliente."""
    transactions = pl.DataFrame(
        {
            "user_id": [1] * len(rows),
            "timestamp": [when for when, _ in rows],
            "amount": [amount for _, amount in rows],
            "is_fraud": [0] * len(rows),
            "cenario": ["NORMAL"] * len(rows),
        }
    ).to_arrow()
    with duckdb_connection(settings) as con:
        con.register("v_raw_transactions", transactions)
        return con.execute(f"SELECT * FROM ({SQL_FEATURES}) ORDER BY timestamp").df()


def test_features_nao_enxergam_o_futuro(settings):
    """Uma compra futura, por maior que seja, nao muda as features do passado."""
    passado = [(datetime(2026, 3, day, 14), 50.0 + day) for day in range(1, 9)]
    antes = _features(settings, passado)
    depois = _features(settings, [*passado, (datetime(2026, 3, 20, 3), 40_000.0)])
    pd.testing.assert_frame_equal(antes, depois.iloc[: len(antes)])


def test_features_medem_o_desvio_do_perfil(settings):
    rotina = [(datetime(2026, 3, day, 23, 30), 100.0) for day in range(1, 11)]
    estranha = (datetime(2026, 3, 12, 11, 30), 1_000.0)
    ultima = _features(settings, [*rotina, estranha]).iloc[-1]
    assert ultima["razao_valor"] == pytest.approx(10)
    assert ultima["distancia_hora"] == pytest.approx(12, abs=0.1)
    assert ultima["compras_1h"] == 1

    # A hora e circular: 0h30 esta a apenas uma hora de 23h30.
    perto = _features(settings, [*rotina, (datetime(2026, 3, 12, 0, 30), 100.0)]).iloc[-1]
    assert perto["distancia_hora"] == pytest.approx(1, abs=0.1)


def test_rotulo_e_cenario_nao_sao_features():
    assert not {"is_fraud", "cenario"} & set(FEATURE_COLUMNS)


def test_regra_soma_um_ponto_por_sinal():
    df = pd.DataFrame(
        {
            "razao_valor": [1.0, 6.0, 6.0],
            "compras_1h": [1, 1, 5],
            "distancia_hora": [0.0, 0.0, 10.0],
        }
    )
    assert np.floor(rule_score(df)).tolist() == [0, 1, 3]


def test_metricas_conferem_com_conta_manual():
    y = np.array([1, 0, 1, 0])
    resultado = evaluate(y, np.array([0.9, 0.8, 0.3, 0.1]), threshold=0.5)
    assert (resultado["tp"], resultado["fp"], resultado["fn"]) == (1, 1, 1)
    assert resultado["precision"] == resultado["recall"] == resultado["f1"] == 0.5
    # Acerta na 1a posicao (1/1) e na 3a (2/3): media = 0,8333.
    assert resultado["pr_auc"] == pytest.approx(0.8333, abs=1e-4)


def test_um_unico_dia_nao_tem_teste(settings):
    generate_range(date(2026, 3, 15), date(2026, 3, 15), settings=settings)
    metricas = run_fraud_detection(settings)
    assert metricas["linhas_teste"] == 0
    assert "isolation_forest" not in metricas


def test_ponta_a_ponta_separa_por_data_e_se_repete(settings):
    generate_range(date(2026, 3, 1), date(2026, 3, 10), settings=settings)
    primeira = run_fraud_detection(settings)
    segunda = run_fraud_detection(settings)
    primeira.pop("elapsed_seconds")
    segunda.pop("elapsed_seconds")
    assert primeira == segunda

    assert primeira["inicio_teste"] == "2026-03-09"
    assert primeira["linhas_teste"] == settings.gen_rows_per_day * 2
    assert json.loads(settings.metrics_path.read_text(encoding="utf-8"))["regra_simples"]

    score = pd.read_parquet(settings.fato_score_path)
    assert validate_fato_score(settings) == len(score) == settings.gen_rows_per_day * 10
    inicio_teste = pd.Timestamp("2026-03-09")
    assert (score["timestamp"] >= inicio_teste).eq(score["conjunto"] == "TESTE").all()

    alertas = pd.read_parquet(settings.fato_alertas_path)
    assert len(alertas) == score["predicted_fraud"].sum() == primeira["alertas_total"]

    # Fraude com padrao precisa ser mais detectavel que o acaso.
    assert primeira["isolation_forest"]["pr_auc"] > 3 * primeira["taxa_fraude_teste"]


def test_score_corrompido_e_bloqueado(settings):
    pd.DataFrame(
        {
            "user_id": [1],
            "timestamp": [pd.Timestamp("2026-03-01")],
            "amount": [10.0],
            "score_fraude": [0.5],
            "predicted_fraud": [7],
            "is_fraud": [0],
            "conjunto": ["TESTE"],
        }
    ).to_parquet(settings.fato_score_path)
    with pytest.raises(DataQualityError, match="fato_score_fraude"):
        validate_fato_score(settings)


def test_corte_por_data(settings):
    generate_range(date(2026, 3, 1), date(2026, 3, 2), settings=settings)
    from finpulse.runtime import register_transactions_view

    with duckdb_connection(settings) as con:
        register_transactions_view(con, settings)
        assert split_date(con, 0.8) == "2026-03-02"
