"""Configuracao isolada em pasta temporaria e dados pequenos para os testes."""

from __future__ import annotations

from datetime import date

import pytest


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    """Configuracao isolada em diretorio temporario, uma por teste."""
    monkeypatch.setenv("FINPULSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GEN_ROWS_PER_DAY", "5000")
    monkeypatch.setenv("GEN_BATCH_SIZE", "2000")
    monkeypatch.setenv("GEN_USERS", "300")
    monkeypatch.setenv("GEN_SEED", "42")
    monkeypatch.setenv("BRONZE_WRITE_MODE", "overwrite_partition")
    monkeypatch.setenv("DW_TARGET", "sqlite")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("DUCKDB_MEMORY_LIMIT", "512MB")
    monkeypatch.setenv("DUCKDB_THREADS", "2")
    monkeypatch.setenv("FRAUD_TRAIN_SAMPLE", "3000")
    monkeypatch.setenv("FRAUD_N_ESTIMATORS", "40")

    from finpulse.config import get_settings

    get_settings.cache_clear()
    config = get_settings()
    config.ensure_dirs()
    yield config
    get_settings.cache_clear()


@pytest.fixture()
def gold(settings):
    """Bronze de dois dias, ja transformada em Gold."""
    from finpulse.analytics import run_analytics
    from finpulse.generator import generate_day

    generate_day(date(2026, 3, 15), settings=settings)
    generate_day(date(2026, 3, 16), settings=settings)
    return run_analytics(settings)
