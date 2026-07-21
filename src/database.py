import os
import time
import duckdb
import sqlite3

def load_to_database():
    """
    Pega as tabelas agregadas em Parquet (data/processed) 
    e faz a carga no Banco de Dados Relacional (SQLite/Data Warehouse).
    """
    processed_dir = os.path.join("data", "processed")
    db_path = os.path.join("data", "finpulse_dw.db")

    fato_path = os.path.join(processed_dir, "fato_diaria_transacoes.parquet")
    dim_path = os.path.join(processed_dir, "dim_perfil_cliente.parquet")

    print("=" * 60)
    print("🛢️ INICIANDO CARGA NO BANCO RELACIONAL (DW)")
    print("=" * 60)

    start_time = time.time()

    # 1. Conectar ao DuckDB em memória para converter Parquet em DataFrames Pandas/Polars
    con_duck = duckdb.connect()

    print(f"📥 Lendo {fato_path}...")
    df_fato = con_duck.execute(f"SELECT * FROM read_parquet('{fato_path}')").df()

    print(f"📥 Lendo {dim_path}...")
    df_dim = con_duck.execute(f"SELECT * FROM read_parquet('{dim_path}')").df()

    # 2. Conectar ao SQLite usando a biblioteca nativa do Python
    print(f"💾 Gravando tabelas no banco de dados SQLite ({db_path})...")
    conn_sqlite = sqlite3.connect(db_path)

    # Inserir Fato Diária
    df_fato.to_sql("fato_diaria_transacoes", conn_sqlite, if_exists="replace", index=False)
    print("   ✅ Tabela 'fato_diaria_transacoes' criada/atualizada com sucesso!")

    # Inserir Dimensão Cliente
    df_dim.to_sql("dim_perfil_cliente", conn_sqlite, if_exists="replace", index=False)
    print("   ✅ Tabela 'dim_perfil_cliente' criada/atualizada com sucesso!")

    conn_sqlite.close()

    elapsed = time.time() - start_time
    print("=" * 60)
    print(f"🎉 CARGA NO BANCO DE DADOS CONCLUÍDA EM {elapsed:.2f} SEGUNDOS!")
    print(f"📂 Arquivo do Banco criado: {db_path}")
    print("=" * 60)


if __name__ == "__main__":
    load_to_database()