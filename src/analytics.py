import os
import time
import duckdb

def run_analytics():
    """
    Processa 10M+ de registros em Parquet usando DuckDB em altíssima performance.
    Gera visões agregadas e tabelas modeladas para consumo no Power BI.
    """
    raw_data_path = os.path.join("data", "raw", "transactions", "*", "*", "*.parquet")
    output_dir = os.path.join("data", "processed")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("🦆 INICIANDO ENGINE ANALYTICS COM DUCKDB")
    print("=" * 60)

    start_time = time.time()

    # Criar conexão em memória do DuckDB
    con = duckdb.connect(database=':memory:')

    # 1. Leitura Direta dos Arquivos Parquet (Visão Global)
    print("🔍 Criando visão temporária sobre 10M+ registros Parquet...")
    con.execute(f"""
        CREATE VIEW v_raw_transactions AS 
        SELECT * FROM read_parquet('{raw_data_path}')
    """)

    # Checar contagem total
    total_rows = con.execute("SELECT COUNT(*) FROM v_raw_transactions").fetchone()[0]
    print(f"📊 Registros identificados no Data Lake: {total_rows:,} linhas.")

    # 2. Agregação Diária para o Power BI (Fato Resumida de Vendas/Volume)
    print("\n⚙️ Processando Tabela Fato Agregada Diária...")
    con.execute("""
        CREATE TABLE fato_diaria_transacoes AS
        SELECT 
            CAST(timestamp AS DATE) AS data_transacao,
            transaction_type,
            category,
            COUNT(*) AS qtd_transacoes,
            SUM(amount) AS volume_total,
            AVG(amount) AS ticket_medio,
            SUM(is_fraud) AS qtd_fraudes,
            SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END) AS volume_fraude
        FROM v_raw_transactions
        GROUP BY ALL
    """)

    # Exportar Fato Diária para Parquet Processado
    fato_diaria_path = os.path.join(output_dir, "fato_diaria_transacoes.parquet")
    con.execute(f"COPY fato_diaria_transacoes TO '{fato_diaria_path}' (FORMAT PARQUET)")
    print(f"✅ Tabela fato diária exportada com sucesso -> {fato_diaria_path}")

    # 3. Regra Avançada de Risco / Análise de Perfil do Usuário
    print("\n⚙️ Processando Análise de Perfil de Risco do Cliente...")
    con.execute("""
        CREATE TABLE dim_perfil_cliente AS
        SELECT 
            user_id,
            COUNT(*) AS total_transacoes,
            SUM(amount) AS volume_total_gastos,
            AVG(amount) AS ticket_medio_cliente,
            MAX(amount) AS maior_transacao,
            SUM(is_fraud) AS total_fraudes_sofridas,
            CASE 
                WHEN SUM(is_fraud) > 0 THEN 'ALTO RISCO'
                WHEN SUM(amount) > 50000 THEN 'ALTO VALOR'
                ELSE 'PADRAO'
            END AS perfil_risco
        FROM v_raw_transactions
        GROUP BY user_id
    """)

    # Exportar Dimensão Cliente para Parquet
    perfil_cliente_path = os.path.join(output_dir, "dim_perfil_cliente.parquet")
    con.execute(f"COPY dim_perfil_cliente TO '{perfil_cliente_path}' (FORMAT PARQUET)")
    print(f"✅ Tabela dimensão perfil cliente exportada -> {perfil_cliente_path}")

    elapsed = time.time() - start_time
    print("=" * 60)
    print(f"🎉 PROCESSAMENTO OLAP CONCLUÍDO EM {elapsed:.2f} SEGUNDOS!")
    print("=" * 60)


if __name__ == "__main__":
    run_analytics()