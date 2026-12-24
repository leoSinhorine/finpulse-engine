"""
DAG do FinPulse Engine v2.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

# Adiciona a pasta src ao path para que o pacote finpulse seja encontrado corretamente
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

DEFAULT_ARGS = {
    "owner": "leonardo",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=3),
    "execution_timeout": timedelta(hours=1),
}

DOC_MD = """
### FinPulse Engine v2

Fluxo diario Bronze -> Gold -> Score de fraude -> Data Warehouse.

* **gerar_transacoes_bronze**: gera a particao do dia da execucao e sobrescreve
  apenas ela. Reexecutar o mesmo dia nao duplica dados.
* **processar_gold**: reconstroi `fato_diaria_transacoes` e `dim_perfil_cliente`
  no DuckDB, com teto de memoria e spill em disco.
* **validar_qualidade**: contratos Pandera. Se falhar, a pipeline para aqui e
  nada chega no Power BI.
* **calcular_score_fraude**: Isolation Forest treinado nos primeiros dias e
  medido nos ultimos, ao lado de uma regra simples.
* **validar_score_fraude**: contrato do score, linha a linha.
* **carregar_data_warehouse**: recarrega fato, dimensao e alertas no banco.
"""


def task_gerar_bronze(**context) -> dict:
    from finpulse.generator import run_generator

    return run_generator(context["ds"])


def task_processar_gold(**context) -> dict:
    from finpulse.analytics import run_analytics

    return run_analytics()


def task_validar_qualidade(**context) -> dict:
    from finpulse.quality import run_quality_checks

    return run_quality_checks()


def task_score_fraude(**context) -> dict:
    from finpulse.fraud_model import run_fraud_detection

    return run_fraud_detection()


def task_validar_score(**context) -> int:
    from finpulse.quality import validate_fato_score

    return validate_fato_score()


def task_carregar_dw(**context) -> dict:
    from finpulse.database import load_to_warehouse

    return load_to_warehouse()


with DAG(
    dag_id="finpulse_pipeline",
    default_args=DEFAULT_ARGS,
    description="FinPulse v2: Bronze -> Gold -> Fraude -> Data Warehouse",
    schedule_interval="@daily",
    start_date=datetime(2026, 8, 1),
    catchup=False,
    max_active_runs=1,
    doc_md=DOC_MD,
    tags=["finpulse", "fraude", "etl", "duckdb"],
) as dag:

    gerar_bronze = PythonOperator(
        task_id="gerar_transacoes_bronze",
        python_callable=task_gerar_bronze,
    )

    processar_gold = PythonOperator(
        task_id="processar_gold",
        python_callable=task_processar_gold,
    )

    validar_qualidade = PythonOperator(
        task_id="validar_qualidade",
        python_callable=task_validar_qualidade,
        retries=0,
    )

    score_fraude = PythonOperator(
        task_id="calcular_score_fraude",
        python_callable=task_score_fraude,
        retries=1,
        execution_timeout=timedelta(hours=2),
    )

    validar_score = PythonOperator(
        task_id="validar_score_fraude",
        python_callable=task_validar_score,
        retries=0,
    )

    carregar_dw = PythonOperator(
        task_id="carregar_data_warehouse",
        python_callable=task_carregar_dw,
    )

    (
        gerar_bronze
        >> processar_gold
        >> validar_qualidade
        >> score_fraude
        >> validar_score
        >> carregar_dw
    )
