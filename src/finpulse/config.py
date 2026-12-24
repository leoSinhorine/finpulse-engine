"""
Configuracao central do FinPulse Engine v2.

Toda a configuracao do projeto vive aqui. Nenhum outro modulo le os.environ
diretamente nem monta caminho de arquivo com string concatenada.

Motivo: em um pipeline orquestrado o mesmo codigo roda em tres contextos
diferentes (notebook do dev, container do Airflow, CI) e cada um deles tem um
raiz de projeto e um teto de memoria distintos. Centralizar isso em um unico
objeto imutavel elimina a classe inteira de bug "funciona na minha maquina".
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Helpers de leitura de ambiente com coercao de tipo e default explicito
# ---------------------------------------------------------------------------
def _env_str(key: str, default: str) -> str:
    value = os.getenv(key)
    return value if value not in (None, "") else default


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Variavel {key} deve ser inteiro, recebeu '{raw}'") from exc


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw in (None, ""):
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Variavel {key} deve ser numerica, recebeu '{raw}'") from exc


def _default_project_root() -> Path:
    """
    Resolve a raiz do projeto.

    Ordem de precedencia:
      1. FINPULSE_HOME (usado no container, onde o codigo fica em /opt/airflow)
      2. Tres niveis acima deste arquivo (src/finpulse/config.py -> raiz)
    """
    from_env = os.getenv("FINPULSE_HOME")
    if from_env:
        return Path(from_env).resolve()
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class Settings:
    """Configuracao imutavel do pipeline. Instanciar via get_settings()."""

    # --- Caminhos -----------------------------------------------------------
    project_root: Path
    data_dir: Path
    raw_dir: Path
    processed_dir: Path
    artifacts_dir: Path
    temp_dir: Path

    # --- Limites de recurso (criticos em container) -------------------------
    duckdb_memory_limit: str
    duckdb_threads: int

    # --- Geracao de dados (camada Bronze) -----------------------------------
    gen_rows_per_day: int
    gen_batch_size: int
    gen_users: int
    gen_seed: int | None
    bronze_write_mode: str  # "overwrite_partition" | "append"

    # --- Modelo de deteccao de fraude ---------------------------------------
    fraud_contamination: float
    fraud_train_sample: int
    fraud_train_fraction: float  # primeiros dias para treino, resto para teste
    fraud_n_estimators: int
    fraud_score_chunk_vectors: int
    fraud_random_state: int

    # --- Data Warehouse -----------------------------------------------------
    dw_target: str  # "sqlite" | "postgres"
    dw_sqlite_path: Path
    dw_database_url: str | None
    dw_load_chunk_rows: int

    # ------------------------------------------------------------------ #
    # Caminhos derivados                                                   #
    # ------------------------------------------------------------------ #
    @property
    def transactions_dir(self) -> Path:
        """Raiz da tabela Bronze de transacoes."""
        return self.raw_dir / "transactions"

    @property
    def transactions_glob(self) -> str:
        """
        Glob recursivo do Bronze.

        Recursivo (**) de proposito: o layout historico do v1 era
        year=/month=/ e o layout novo e year=/month=/day=/. O mesmo glob
        precisa enxergar os dois enquanto o historico nao for reprocessado.
        """
        return str(self.transactions_dir / "**" / "*.parquet")

    @property
    def fato_diaria_path(self) -> Path:
        return self.processed_dir / "fato_diaria_transacoes.parquet"

    @property
    def dim_perfil_path(self) -> Path:
        return self.processed_dir / "dim_perfil_cliente.parquet"

    @property
    def fato_score_path(self) -> Path:
        return self.processed_dir / "fato_score_fraude.parquet"

    @property
    def fato_alertas_path(self) -> Path:
        return self.processed_dir / "fato_alertas_fraude.parquet"

    @property
    def metrics_path(self) -> Path:
        return self.artifacts_dir / "metricas_modelo.json"

    def ensure_dirs(self) -> None:
        """Cria os diretorios de escrita. Idempotente e seguro em paralelo."""
        for path in (
            self.raw_dir,
            self.transactions_dir,
            self.processed_dir,
            self.artifacts_dir,
            self.temp_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Constroi (uma unica vez por processo) a configuracao a partir do ambiente.

    O cache importa: com LocalExecutor o Airflow forka o processo por task, e
    reconstruir Path e reler .env a cada chamada seria desperdicio silencioso.
    """
    root = _default_project_root()
    data_dir = Path(_env_str("FINPULSE_DATA_DIR", str(root / "data"))).resolve()

    settings = Settings(
        project_root=root,
        data_dir=data_dir,
        raw_dir=data_dir / "raw",
        processed_dir=data_dir / "processed",
        artifacts_dir=data_dir / "artifacts",
        temp_dir=Path(_env_str("FINPULSE_TEMP_DIR", str(data_dir / "tmp"))).resolve(),
        # 2GB por padrao dentro de um container de 4GB: sobra folga para o
        # interpretador Python, o scikit-learn e o proprio worker do Airflow.
        duckdb_memory_limit=_env_str("DUCKDB_MEMORY_LIMIT", "2GB"),
        duckdb_threads=_env_int("DUCKDB_THREADS", 4),
        gen_rows_per_day=_env_int("GEN_ROWS_PER_DAY", 50_000),
        gen_batch_size=_env_int("GEN_BATCH_SIZE", 50_000),
        gen_users=_env_int("GEN_USERS", 100_000),
        gen_seed=(
            None if _env_str("GEN_SEED", "42").lower() == "none" else _env_int("GEN_SEED", 42)
        ),
        bronze_write_mode=_env_str("BRONZE_WRITE_MODE", "overwrite_partition"),
        fraud_contamination=_env_float("FRAUD_CONTAMINATION", 0.01),
        fraud_train_sample=_env_int("FRAUD_TRAIN_SAMPLE", 300_000),
        fraud_train_fraction=_env_float("FRAUD_TRAIN_FRACTION", 0.8),
        fraud_n_estimators=_env_int("FRAUD_N_ESTIMATORS", 150),
        # 1 vector = 2048 linhas. 200 vectors ~ 410k linhas por chunk.
        fraud_score_chunk_vectors=_env_int("FRAUD_SCORE_CHUNK_VECTORS", 200),
        fraud_random_state=_env_int("FRAUD_RANDOM_STATE", 42),
        dw_target=_env_str("DW_TARGET", "sqlite").lower(),
        dw_sqlite_path=data_dir / "finpulse_dw.db",
        dw_database_url=os.getenv("DATABASE_URL") or None,
        dw_load_chunk_rows=_env_int("DW_LOAD_CHUNK_ROWS", 100_000),
    )

    _validate(settings)
    return settings


def _validate(settings: Settings) -> None:
    """Falha cedo e com mensagem util, em vez de estourar no meio da DAG."""
    if settings.bronze_write_mode not in {"overwrite_partition", "append"}:
        raise ValueError(
            "BRONZE_WRITE_MODE deve ser 'overwrite_partition' ou 'append', "
            f"recebeu '{settings.bronze_write_mode}'"
        )
    if settings.dw_target not in {"sqlite", "postgres"}:
        raise ValueError(
            f"DW_TARGET deve ser 'sqlite' ou 'postgres', recebeu '{settings.dw_target}'"
        )
    if settings.dw_target == "postgres" and not settings.dw_database_url:
        raise ValueError("DW_TARGET=postgres exige DATABASE_URL definida no ambiente")
    if settings.gen_batch_size > settings.gen_rows_per_day:
        raise ValueError("GEN_BATCH_SIZE nao pode ser maior que GEN_ROWS_PER_DAY")
    if not 0 < settings.fraud_train_fraction < 1:
        raise ValueError("FRAUD_TRAIN_FRACTION deve estar entre 0 e 1")
    if not 0 < settings.fraud_contamination < 0.5:
        raise ValueError("FRAUD_CONTAMINATION deve estar entre 0 e 0.5")
