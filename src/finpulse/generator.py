"""
Camada Bronze: geracao das transacoes financeiras sinteticas.

Cada execucao gera UM dia, em year=/month=/day=, e sobrescreve so aquela
particao. Rodar o mesmo dia duas vezes produz exatamente os mesmos dados.

Como a fraude e criada
----------------------
Cada cliente tem um perfil fixo: valor tipico, variacao, horario habitual e
frequencia de uso. A fraude e um desvio em relacao a esse perfil:

  FRAUDE_RAJADA   varias compras em poucos minutos
  FRAUDE_HORARIO  compra longe do horario habitual do cliente
  FRAUDE_VALOR    valor muito acima do tipico do cliente
  FRAUDE_DISCRETA valor so um pouco maior, no horario normal (caso dificil)

Para nao ficar facil demais, clientes legitimos tambem fazem compras seguidas,
em horario incomum e de valor alto (cenarios LEGITIMO_*), e o rotulo tem erro:
parte das fraudes nao e reportada e algumas compras boas sao contestadas.

A coluna 'cenario' serve apenas para auditar os erros do modelo. Ela e o
perfil do cliente nunca sao usados como feature.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from finpulse.config import Settings, get_settings
from finpulse.runtime import get_logger

log = get_logger("generator")

TRANSACTION_TYPES = ("PIX", "CARTAO_CREDITO", "CARTAO_DEBITO", "TED", "BOLETO")
TRANSACTION_TYPE_WEIGHTS = (0.45, 0.30, 0.15, 0.05, 0.05)

CATEGORIES = (
    "MERCADO",
    "ALIMENTACAO",
    "SAUDE",
    "LAZER",
    "SERVICOS",
    "TRANSFERENCIA",
    "ELETRONICOS",
)
CATEGORY_WEIGHTS = (0.25, 0.20, 0.10, 0.15, 0.15, 0.10, 0.05)

USER_ID_MIN = 100_000
SECONDS_PER_DAY = 86_400

# Fatia das transacoes em cada cenario. O restante e NORMAL.
SCENARIO_RATES = {
    "FRAUDE_RAJADA": 0.0028,
    "FRAUDE_HORARIO": 0.0016,
    "FRAUDE_VALOR": 0.0020,
    "FRAUDE_DISCRETA": 0.0016,
    "LEGITIMO_RAJADA": 0.006,
    "LEGITIMO_HORARIO": 0.020,
    "LEGITIMO_VALOR": 0.010,
}

# Erro de rotulo: fraude nunca reportada e compra boa contestada.
MISSED_FRAUD_RATE = 0.05
FALSE_REPORT_RATE = 0.0005

BRONZE_SCHEMA = {
    "user_id": pl.Int32,
    "timestamp": pl.Datetime("us"),
    "amount": pl.Float64,
    "transaction_type": pl.Utf8,
    "category": pl.Utf8,
    "is_fraud": pl.Int8,
    "cenario": pl.Utf8,
}


@dataclass(frozen=True)
class CustomerProfiles:
    """Perfil fixo de cada cliente, um elemento de array por cliente."""

    log_amount: np.ndarray  # log do valor tipico
    spread: np.ndarray  # variacao do valor
    hour: np.ndarray  # horario habitual (0 a 24)
    activity: np.ndarray  # probabilidade acumulada de ser sorteado


@lru_cache(maxsize=4)
def build_profiles(num_users: int, seed: int) -> CustomerProfiles:
    """Mesma seed, mesmos perfis: o cliente se comporta igual em todos os dias."""
    rng = np.random.default_rng([seed, 1])
    hour = rng.normal(14.0, 3.5, num_users)
    # 8% dos clientes sao noturnos: compra de madrugada, para eles, e normal.
    night = rng.random(num_users) < 0.08
    hour[night] = rng.normal(1.0, 2.0, night.sum())
    weights = rng.gamma(2.0, 1.0, num_users)
    return CustomerProfiles(
        log_amount=rng.normal(3.8, 0.9, num_users),
        spread=rng.uniform(0.5, 1.0, num_users),
        hour=hour % 24,
        activity=np.cumsum(weights / weights.sum()),
    )


def _pick_users(count: int, profiles: CustomerProfiles, rng: np.random.Generator) -> np.ndarray:
    index = np.searchsorted(profiles.activity, rng.random(count), side="right")
    return np.minimum(index, len(profiles.activity) - 1)


def _scenario_rows(
    scenario: str, count: int, profiles: CustomerProfiles, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devolve (cliente, segundo do dia, valor) para um cenario."""
    burst = scenario.endswith("RAJADA")
    if burst:
        # Cada grupo e uma sequencia de compras do mesmo cliente.
        low, high, window = (4, 9, 900) if scenario == "FRAUDE_RAJADA" else (3, 7, 1800)
        sizes = rng.integers(low, high, size=count // low + 1)
        group = np.repeat(np.arange(len(sizes)), sizes)[:count]
        users = _pick_users(len(sizes), profiles, rng)[group]
        start = profiles.hour[users] * 3600 + rng.normal(0, 3 * 3600, len(sizes))[group]
        seconds = start + rng.uniform(0, window, count)
    else:
        users = _pick_users(count, profiles, rng)
        shift = {
            "FRAUDE_HORARIO": lambda: rng.uniform(9, 15, count),
            "LEGITIMO_HORARIO": lambda: rng.uniform(6, 18, count),
        }.get(scenario, lambda: rng.normal(0, 2.5, count))()
        seconds = (profiles.hour[users] + shift) * 3600

    multiplier = {
        "FRAUDE_RAJADA": (0.8, 3.0),
        "FRAUDE_HORARIO": (1.0, 4.0),
        "FRAUDE_VALOR": (5.0, 20.0),
        "FRAUDE_DISCRETA": (1.2, 3.0),
        "LEGITIMO_VALOR": (4.0, 15.0),
    }.get(scenario, (1.0, 1.0))
    noise = rng.normal(0, 1, count) * profiles.spread[users]
    if scenario.endswith("_VALOR"):
        noise *= 0.3
    amounts = np.exp(profiles.log_amount[users] + noise) * rng.uniform(*multiplier, count)
    return users, seconds % SECONDS_PER_DAY, amounts


def generate_transactions_batch(
    num_records: int,
    reference_day: date,
    rng: np.random.Generator,
    profiles: CustomerProfiles | None = None,
) -> pl.DataFrame:
    """Gera um lote de transacoes de um unico dia, aderente a BRONZE_SCHEMA."""
    if num_records <= 0:
        raise ValueError("num_records deve ser positivo")
    profiles = profiles or build_profiles(1_000, 42)

    rates = list(SCENARIO_RATES.values())
    counts = rng.multinomial(num_records, [*rates, 1 - sum(rates)])
    names = [*SCENARIO_RATES, "NORMAL"]
    parts = [
        _scenario_rows(name, count, profiles, rng)
        for name, count in zip(names, counts, strict=True)
        if count
    ]
    users, seconds, amounts = (np.concatenate(column) for column in zip(*parts, strict=True))
    scenario = np.repeat(names, counts)

    fraud = np.char.startswith(scenario, "FRAUDE")
    draw = rng.random(num_records)
    label = np.where(fraud, draw >= MISSED_FRAUD_RATE, draw < FALSE_REPORT_RATE)

    micros = np.minimum((seconds * 1_000_000).astype(np.int64), SECONDS_PER_DAY * 1_000_000 - 1)
    return pl.DataFrame(
        {
            "user_id": (USER_ID_MIN + users).astype(np.int32),
            "timestamp": np.datetime64(reference_day, "us") + micros.astype("timedelta64[us]"),
            "amount": np.clip(np.round(amounts, 2), 1.0, 50_000.0),
            "transaction_type": rng.choice(
                TRANSACTION_TYPES, size=num_records, p=TRANSACTION_TYPE_WEIGHTS
            ),
            "category": rng.choice(CATEGORIES, size=num_records, p=CATEGORY_WEIGHTS),
            "is_fraud": label.astype(np.int8),
            "cenario": scenario,
        },
        schema=BRONZE_SCHEMA,
    ).sort("timestamp", "user_id")


def partition_path(reference_day: date, settings: Settings | None = None) -> Path:
    """Caminho Hive da particao de um dia: year=YYYY/month=M/day=D."""
    settings = settings or get_settings()
    return (
        settings.transactions_dir
        / f"year={reference_day.year}"
        / f"month={reference_day.month}"
        / f"day={reference_day.day}"
    )


def _clear_partition(target: Path, dry_run: bool = False) -> int:
    """
    Remove os arquivos de UMA particao antes de reescreve-la.

    Escopo deliberadamente estreito: apaga somente arquivos .parquet dentro do
    diretorio daquele dia. Nunca toca em outra particao, nunca remove o
    diretorio raiz e nunca alcanca o historico do v1, que vive um nivel acima
    (year=/month=/ sem day=).
    """
    if not target.exists():
        return 0

    files = sorted(target.glob("*.parquet"))
    if dry_run:
        for file in files:
            log.warning("[dry-run] removeria %s", file)
        return len(files)

    for file in files:
        file.unlink()
    log.info("Particao limpa antes da reescrita: %s (%d arquivo(s))", target, len(files))
    return len(files)


def generate_day(
    reference_day: date,
    *,
    total_records: int | None = None,
    batch_size: int | None = None,
    settings: Settings | None = None,
    dry_run: bool = False,
) -> dict:
    """
    Gera e grava a camada Bronze de uma data logica.

    A gravacao e feita em lotes: cada lote vira um arquivo .parquet separado
    dentro da particao do dia e o DataFrame e descartado em seguida. Isso
    mantem o pico de memoria proporcional a batch_size, nao a total_records,
    que e a unica forma de gerar milhoes de linhas dentro de um container
    com teto de RAM.

    Returns:
        Dicionario com metadados da execucao (linhas, arquivos, duracao).
    """
    settings = settings or get_settings()
    settings.ensure_dirs()

    total_records = total_records or settings.gen_rows_per_day
    batch_size = batch_size or settings.gen_batch_size
    batch_size = min(batch_size, total_records)

    target = partition_path(reference_day, settings)
    target.mkdir(parents=True, exist_ok=True)

    log.info(
        "Gerando Bronze | dia=%s | linhas=%s | lote=%s | modo=%s",
        reference_day,
        f"{total_records:,}",
        f"{batch_size:,}",
        settings.bronze_write_mode,
    )

    if settings.bronze_write_mode == "overwrite_partition":
        _clear_partition(target, dry_run=dry_run)

    # Seed derivada da data: reprodutivel entre execucoes do mesmo dia e
    # diferente entre dias, sem precisar guardar estado em lugar nenhum.
    base_seed = settings.gen_seed
    seed = None if base_seed is None else base_seed + reference_day.toordinal()
    rng = np.random.default_rng(seed)
    profiles = build_profiles(settings.gen_users, base_seed or 0)

    started = time.perf_counter()
    written_rows = 0
    written_files = 0
    remaining = total_records
    index = 0

    while remaining > 0:
        chunk = min(batch_size, remaining)
        df = generate_transactions_batch(chunk, reference_day, rng, profiles)

        file_path = target / f"part-{index:05d}.parquet"
        if dry_run:
            log.warning("[dry-run] gravaria %s linhas em %s", f"{chunk:,}", file_path)
        else:
            df.write_parquet(file_path, compression="snappy", statistics=True)

        written_rows += chunk
        written_files += 1
        remaining -= chunk
        index += 1

        # Libera o lote antes de alocar o proximo.
        del df

    elapsed = time.perf_counter() - started
    throughput = written_rows / elapsed if elapsed > 0 else 0.0

    log.info(
        "Bronze gravado | dia=%s | %s linhas | %d arquivo(s) | %.2fs | %s linhas/s",
        reference_day,
        f"{written_rows:,}",
        written_files,
        elapsed,
        f"{throughput:,.0f}",
    )

    return {
        "reference_day": reference_day.isoformat(),
        "rows": written_rows,
        "files": written_files,
        "elapsed_seconds": round(elapsed, 3),
        "partition": str(target),
        "dry_run": dry_run,
    }


def generate_range(
    start: date,
    end: date,
    *,
    rows_per_day: int | None = None,
    settings: Settings | None = None,
    dry_run: bool = False,
) -> list[dict]:
    """
    Backfill: gera um intervalo fechado de datas, um dia por vez.

    Usado para reconstruir historico sem estourar memoria, ja que cada dia e
    processado e liberado antes do proximo comecar.
    """
    if end < start:
        raise ValueError("A data final nao pode ser anterior a inicial")

    results = []
    current = start
    while current <= end:
        results.append(
            generate_day(
                current,
                total_records=rows_per_day,
                settings=settings,
                dry_run=dry_run,
            )
        )
        current += timedelta(days=1)

    total = sum(item["rows"] for item in results)
    log.info("Backfill concluido | %d dia(s) | %s linhas", len(results), f"{total:,}")
    return results


def run_generator(logical_date: str | date | datetime | None = None, **kwargs) -> dict:
    """
    Ponto de entrada usado pela DAG.

    Aceita a data logica do Airflow em string ISO, date ou datetime, o que
    evita acoplar a assinatura ao formato de template do orquestrador.
    """
    if logical_date is None:
        reference_day = date.today()
    elif isinstance(logical_date, datetime):
        reference_day = logical_date.date()
    elif isinstance(logical_date, date):
        reference_day = logical_date
    else:
        reference_day = datetime.fromisoformat(str(logical_date)[:10]).date()

    return generate_day(reference_day, **kwargs)
