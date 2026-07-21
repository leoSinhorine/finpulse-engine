import os
import time
import numpy as np
import polars as pl
from datetime import datetime, timedelta

def generate_transactions_batch(
    num_records: int, 
    start_user_id: int, 
    start_date: datetime
) -> pl.DataFrame:
    """
    Gera um lote de transações financeiras simuladas de alta performance 
    utilizando vetores nativos em NumPy e estruturas do Polars.
    """
    np.random.seed()

    # 1. Gerar IDs únicos e IDs de Usuários (assumindo uma base de 500k clientes ativos)
    user_ids = np.random.randint(100000, 600000, size=num_records)
    
    # 2. Gerar Timestamps espalhados ao longo de 180 dias
    random_seconds = np.random.randint(0, 180 * 86400, size=num_records)
    timestamps = [start_date + timedelta(seconds=int(s)) for s in random_seconds]

    # 3. Valores das Transações (Distribuição Log-Normal para simular compras reais)
    # A maioria das transações é pequena (R$ 10 - R$ 200), poucas são muito altas
    amounts = np.round(np.random.lognormal(mean=3.8, sigma=1.2, size=num_records), 2)
    amounts = np.clip(amounts, 1.0, 50000.0)  # Limitar entre R$ 1,00 e R$ 50.000,00

    # 4. Tipos de Transação e Categorias
    tx_types = np.random.choice(
        ['PIX', 'CARTAO_CREDITO', 'CARTAO_DEBITO', 'TED', 'BOLETO'], 
        size=num_records, 
        p=[0.45, 0.30, 0.15, 0.05, 0.05]  # PIX domina o mercado brasileiro
    )
    
    categories = np.random.choice(
        ['MERCADO', 'ALIMENTACAO', 'SAUDE', 'LAZER', 'SERVICOS', 'TRANSFERENCIA', 'ELETRONICOS'], 
        size=num_records, 
        p=[0.25, 0.20, 0.10, 0.15, 0.15, 0.10, 0.05]
    )

    # 5. Regra Sintética de Fraude (Aproximadamente 1.5% de transações suspeitas)
    # Valores acima de R$ 5.000 ou sorteio aleatório de anomalia
    is_fraud_condition = (amounts > 8000) & (np.random.rand(num_records) < 0.25)
    random_frauds = np.random.rand(num_records) < 0.008
    is_fraud = np.where(is_fraud_condition | random_frauds, 1, 0)

    # 6. Montagem do Polars DataFrame
    df = pl.DataFrame({
        "user_id": user_ids.astype(np.int32),
        "timestamp": timestamps,
        "amount": amounts.astype(np.float64),
        "transaction_type": tx_types,
        "category": categories,
        "is_fraud": is_fraud.astype(np.int8)
    })

    # Adicionar colunas derivadas para particionamento
    df = df.with_columns([
        pl.col("timestamp").dt.year().alias("year"),
        pl.col("timestamp").dt.month().alias("month")
    ])

    return df


def main(total_records: int = 10_000_000, batch_size: int = 2_000_000):
    """
    Orquestrador que gera e salva N milhões de linhas em lotes para economizar RAM.
    """
    output_dir = os.path.join("data", "raw", "transactions")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print(f"🚀 INICIANDO FINPULSE GENERATOR | ALVO: {total_records:,} REGISTROS")
    print(f"📦 Tamanho do Lote: {batch_size:,} linhas por vez")
    print("=" * 60)

    start_global_time = time.time()
    num_batches = total_records // batch_size
    base_date = datetime(2025, 10, 1, 0, 0, 0)

    for i in range(num_batches):
        batch_start = time.time()
        print(f"🔄 Gerando Lote {i + 1}/{num_batches}...")

        # Gerar o batch
        df_batch = generate_transactions_batch(
            num_records=batch_size, 
            start_user_id=100000, 
            start_date=base_date
        )

        # Salvar em Parquet com Particionamento Hive (year=YYYY/month=MM)
        # O Polars faz isso nativamente de forma ultrarrápida
        df_batch.write_parquet(
            output_dir,
            use_pyarrow=True,
            pyarrow_options={
                "partition_cols": ["year", "month"],
                "compression": "snappy"
            }
        )

        batch_elapsed = time.time() - batch_start
        print(f"✅ Lote {i + 1} gravado com sucesso em {batch_elapsed:.2f}s!")

    total_elapsed = time.time() - start_global_time
    print("=" * 60)
    print(f"🎉 SUCESSO! {total_records:,} registros gerados e salvos em Parquet.")
    print(f"⏱️ Tempo total de execução: {total_elapsed:.2f} segundos.")
    print(f"📂 Diretório de Saída: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    # Altere para 20_000_000 se quiser testar um volume ainda maior
    main(total_records=10_000_000, batch_size=2_000_000)