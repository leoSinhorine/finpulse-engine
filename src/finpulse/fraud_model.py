"""
Deteccao de fraude com Isolation Forest, comparada a uma regra simples.

Como a avaliacao foi montada
----------------------------
* Features so olham para o passado: a media, o desvio e o horario habitual do
  cliente usam apenas compras anteriores a que esta sendo avaliada.
* Treino e teste sao separados por data. O modelo aprende nos primeiros dias e
  e medido nos ultimos, que nunca viu.
* O rotulo is_fraud e a coluna 'cenario' do gerador nao entram no treino. So
  aparecem na hora de medir.
* Modelo e regra recebem o mesmo orcamento de alertas. O corte de cada um e
  definido no treino para sinalizar FRAUD_CONTAMINATION das compras.

O historico completo nao passa pelo pandas: o DuckDB calcula as features em
disco, o treino usa uma amostra e a pontuacao e feita em lotes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from finpulse.config import Settings, get_settings
from finpulse.runtime import duckdb_connection, get_logger, register_transactions_view

log = get_logger("fraud_model")

FEATURE_COLUMNS = [
    "log_valor",
    "desvio_valor",  # quantos desvios acima da media passada do cliente
    "distancia_hora",  # horas de distancia do horario habitual
    "log_compras_1h",  # compras do cliente na ultima hora
    "log_min_desde_ultima",  # minutos desde a compra anterior
]

# Regra simples: um ponto por sinal. Limites escolhidos antes de ver o resultado.
RULE_AMOUNT_RATIO = 5.0
RULE_TX_LAST_HOUR = 4
RULE_HOUR_DISTANCE = 8.0
RULE_DESCRIPTION = (
    "1 ponto por sinal: valor >= 5x a media do cliente, >= 4 compras em 1 hora, "
    ">= 8 horas do horario habitual. Desempate pelo valor relativo."
)

# Com menos compras que isso ainda nao existe perfil: desvios ficam em zero.
MIN_HISTORY = 3
# O treino ignora clientes recem-chegados, que distorceriam o que e "normal".
MIN_HISTORY_TRAIN = 10

SQL_FEATURES = f"""
WITH historico AS (
    SELECT
        user_id, timestamp, amount, is_fraud, cenario,
        LN(amount)                                          AS log_valor,
        EXTRACT(HOUR FROM timestamp)
            + EXTRACT(MINUTE FROM timestamp) / 60.0         AS hora,
        COUNT(*)                                 OVER passado AS compras_antes,
        AVG(amount)                              OVER passado AS media_valor,
        AVG(LN(amount))                          OVER passado AS media_log,
        STDDEV_POP(LN(amount))                   OVER passado AS desvio_log,
        -- Hora e circular (23h fica perto de 1h), por isso seno e cosseno.
        AVG(SIN(EPOCH(timestamp) * 2 * PI() / 86400)) OVER passado AS hora_sen,
        AVG(COS(EPOCH(timestamp) * 2 * PI() / 86400)) OVER passado AS hora_cos,
        LAG(timestamp) OVER (PARTITION BY user_id ORDER BY timestamp) AS anterior,
        COUNT(*) OVER (
            PARTITION BY user_id ORDER BY timestamp
            RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND CURRENT ROW
        )                                                   AS compras_1h
    FROM v_raw_transactions
    WINDOW passado AS (
        PARTITION BY user_id ORDER BY timestamp
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    )
), perfil AS (
    SELECT *, (ATAN2(hora_sen, hora_cos) * 12 / PI() + 24) % 24 AS hora_habitual
    FROM historico
)
SELECT
    user_id, timestamp, amount, is_fraud, cenario, compras_antes, compras_1h,
    log_valor::FLOAT                                        AS log_valor,
    CASE WHEN compras_antes < {MIN_HISTORY} THEN 0
         ELSE (log_valor - media_log) / GREATEST(desvio_log, 0.3)
    END::FLOAT                                              AS desvio_valor,
    CASE WHEN compras_antes < {MIN_HISTORY} THEN 1
         ELSE amount / media_valor
    END::FLOAT                                              AS razao_valor,
    CASE WHEN compras_antes < {MIN_HISTORY} THEN 0
         ELSE 12 - ABS(ABS(hora - hora_habitual) - 12)
    END::FLOAT                                              AS distancia_hora,
    LN(compras_1h)::FLOAT                                   AS log_compras_1h,
    -- Primeira compra do cliente: assume 30 dias desde a anterior.
    LN(1 + COALESCE(EPOCH(timestamp - anterior) / 60, 43200))::FLOAT
                                                            AS log_min_desde_ultima
FROM perfil
"""


def split_date(con: duckdb.DuckDBPyConnection, fraction: float) -> str | None:
    """Primeiro dia do teste. None quando so existe um dia (nao ha como separar)."""
    days = [
        row[0]
        for row in con.execute(
            "SELECT DISTINCT CAST(timestamp AS DATE) FROM v_raw_transactions ORDER BY 1"
        ).fetchall()
    ]
    if len(days) < 2:
        return None
    index = min(max(int(len(days) * fraction), 1), len(days) - 1)
    return days[index].isoformat()


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """Pontuacao da regra: numero de sinais (0 a 3) + desempate entre 0 e 1."""
    points = (
        (df["razao_valor"] >= RULE_AMOUNT_RATIO).astype("float64")
        + (df["compras_1h"] >= RULE_TX_LAST_HOUR)
        + (df["distancia_hora"] >= RULE_HOUR_DISTANCE)
    )
    ratio = df["razao_valor"].astype("float64")
    return (points + ratio / (1 + ratio)).to_numpy()


def model_score(model: IsolationForest, df: pd.DataFrame) -> np.ndarray:
    """Quanto maior, mais suspeito (o scikit-learn devolve o contrario)."""
    return -model.score_samples(df[FEATURE_COLUMNS])


def evaluate(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """Precisao, recall, F1 e PR-AUC de uma pontuacao."""
    alert = score > threshold
    tp = int((alert & (y_true == 1)).sum())
    fp = int((alert & (y_true == 0)).sum())
    fn = int((~alert & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    pr_auc = float(average_precision_score(y_true, score)) if tp + fn else 0.0
    return {
        "alertas": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "pr_auc": round(pr_auc, 4),
    }


def train_model(
    con: duckdb.DuckDBPyConnection, features: str, cut: str | None, settings: Settings
) -> tuple[IsolationForest, dict[str, float], int]:
    """Treina na amostra do periodo de treino e define o corte de cada metodo."""
    period = f"timestamp < TIMESTAMP '{cut}'" if cut else "TRUE"
    eligible = f"{period} AND compras_antes >= {MIN_HISTORY_TRAIN}"
    total = con.execute(f"SELECT COUNT(*) FROM {features} WHERE {eligible}").fetchone()[0]
    if total < 256:  # base minuscula ou primeiro dia: usa tudo o que houver
        eligible = period
        total = con.execute(f"SELECT COUNT(*) FROM {features} WHERE {eligible}").fetchone()[0]

    # Amostra por hash e ordenada: a mesma base sempre gera o mesmo modelo.
    keep = min(settings.fraud_train_sample / total, 1.0)
    sample = con.execute(
        f"SELECT * FROM {features} WHERE {eligible} "
        f"AND HASH(user_id, timestamp, amount) % 1000000 < {int(keep * 1_000_000)} "
        "ORDER BY user_id, timestamp, amount"
    ).df()

    model = IsolationForest(
        n_estimators=settings.fraud_n_estimators,
        random_state=settings.fraud_random_state,
        n_jobs=settings.duckdb_threads,
    )
    model.fit(sample[FEATURE_COLUMNS])

    quantile = 1 - settings.fraud_contamination
    thresholds = {
        "modelo": float(np.quantile(model_score(model, sample), quantile)),
        "regra": float(np.quantile(rule_score(sample), quantile)),
    }
    return model, thresholds, len(sample)


def score_all(
    con: duckdb.DuckDBPyConnection,
    features: str,
    model: IsolationForest,
    thresholds: dict[str, float],
    cut: str | None,
    settings: Settings,
) -> tuple[pd.DataFrame, int]:
    """Pontua tudo em lotes, grava fato_score_fraude e devolve so o teste."""
    destination = settings.fato_score_path
    tmp_path = destination.with_suffix(".parquet.tmp")
    cut_time = pd.Timestamp(cut) if cut else None
    writer: pq.ParquetWriter | None = None
    test_parts: list[pd.DataFrame] = []
    processed = 0

    con.execute(f"SELECT * FROM {features}")
    try:
        while True:
            chunk = con.fetch_df_chunk(settings.fraud_score_chunk_vectors)
            if chunk.empty:
                break
            score = model_score(model, chunk)
            is_test = (
                (chunk["timestamp"] >= cut_time).to_numpy()
                if cut_time is not None
                else np.zeros(len(chunk), dtype=bool)
            )
            out = pd.DataFrame(
                {
                    "user_id": chunk["user_id"].astype("int32"),
                    "timestamp": chunk["timestamp"],
                    "amount": chunk["amount"],
                    "score_fraude": score.astype("float32"),
                    "predicted_fraud": (score > thresholds["modelo"]).astype("int8"),
                    "is_fraud": chunk["is_fraud"].astype("int8"),
                    "conjunto": np.where(is_test, "TESTE", "TREINO"),
                }
            )
            table = pa.Table.from_pandas(out, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, table.schema, compression="zstd")
            writer.write_table(table)

            test_parts.append(
                pd.DataFrame(
                    {
                        "y": chunk["is_fraud"].astype("int8"),
                        "cenario": chunk["cenario"].astype("category"),
                        "modelo": score,
                        "regra": rule_score(chunk),
                    }
                )[is_test]
            )
            processed += len(out)
    finally:
        if writer is not None:
            writer.close()

    tmp_path.replace(destination)
    return pd.concat(test_parts, ignore_index=True), processed


def _recall_by_scenario(test: pd.DataFrame, thresholds: dict[str, float]) -> dict:
    """Quanto de cada tipo de compra foi sinalizado. Mostra onde cada um erra."""
    scenario = test["cenario"].astype(str)
    return {
        name: {
            "transacoes": len(group),
            **{
                method: round(float((group[method] > thresholds[method]).mean()), 4)
                for method in ("modelo", "regra")
            },
        }
        for name, group in test.groupby(scenario)
    }


def _export_alerts(con: duckdb.DuckDBPyConnection, settings: Settings) -> int:
    """Separa so os alertas, que e o que vai para o Data Warehouse."""
    source = settings.fato_score_path.as_posix()
    target = settings.fato_alertas_path
    tmp_path = target.with_suffix(".parquet.tmp")
    con.execute(
        f"COPY (SELECT * EXCLUDE (predicted_fraud) FROM '{source}' WHERE predicted_fraud = 1 "
        f"ORDER BY timestamp, user_id) TO '{tmp_path.as_posix()}' (FORMAT PARQUET)"
    )
    tmp_path.replace(target)
    return con.execute(f"SELECT COUNT(*) FROM '{target.as_posix()}'").fetchone()[0]


def run_fraud_detection(settings: Settings | None = None) -> dict:
    """Ponto de entrada da task: features, treino, pontuacao e metricas."""
    settings = settings or get_settings()
    settings.ensure_dirs()
    started = time.perf_counter()
    features_path = Path(settings.temp_dir) / "features.parquet"
    features = f"'{features_path.as_posix()}'"

    try:
        with duckdb_connection(settings, read_only_pragmas=True) as con:
            register_transactions_view(con, settings)
            cut = split_date(con, settings.fraud_train_fraction)
            con.execute(f"COPY ({SQL_FEATURES}) TO {features} (FORMAT PARQUET)")
            elapsed = time.perf_counter() - started
            log.info("Features prontas em %.1fs | teste a partir de %s", elapsed, cut)

            model, thresholds, train_rows = train_model(con, features, cut, settings)
            log.info("Modelo treinado com %s linhas", f"{train_rows:,}")
            test, processed = score_all(con, features, model, thresholds, cut, settings)
            alerts = _export_alerts(con, settings)
    finally:
        features_path.unlink(missing_ok=True)

    metrics: dict = {
        "linhas_pontuadas": processed,
        "linhas_treino": train_rows,
        "alertas_total": int(alerts),
        "inicio_teste": cut,
        "linhas_teste": len(test),
        "parametros": {
            "features": FEATURE_COLUMNS,
            "n_estimators": settings.fraud_n_estimators,
            "orcamento_alertas": settings.fraud_contamination,
            "regra": RULE_DESCRIPTION,
        },
    }
    if len(test):
        y = test["y"].to_numpy()
        metrics["taxa_fraude_teste"] = round(float(y.mean()), 4)
        for name, key in (("isolation_forest", "modelo"), ("regra_simples", "regra")):
            metrics[name] = evaluate(y, test[key].to_numpy(), thresholds[key])
            log.info("%s | %s", name, metrics[name])
        # Regra pura: alerta com 1 sinal ou mais, sem limite de alertas.
        metrics["regra_sem_limite"] = evaluate(y, test["regra"].to_numpy(), 1.0)
        metrics["sinalizados_por_cenario"] = _recall_by_scenario(test, thresholds)
        if metrics["isolation_forest"]["pr_auc"] <= metrics["regra_simples"]["pr_auc"]:
            log.warning("O modelo NAO superou a regra simples em PR-AUC.")
    else:
        log.warning("So existe um dia de dados: sem periodo de teste, sem metricas.")

    metrics["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    settings.metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    run_fraud_detection()
