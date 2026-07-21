# 🚀 FinPulse Engine — Transaction Analytics & Fraud Overview

![FinPulse Dashboard](img/FinPulse_Dashboard.gif)

## 📌 Sobre o Projeto
O **FinPulse Engine** é uma solução *End-to-End* de engenharia e visualização de dados desenvolvida para monitoramento de transações financeiras e detecção de padrões de fraude em cenários de alto volume (*10+ milhões de linhas*).

A solução engloba desde o pipeline de ETL automatizado em Python/PySpark até a modelagem dimensional (*Star Schema*) e construção de um painel interativo executivo focado em **Análise de Risco (Fraud Rate)** e **Monitoramento Operacional (TPV)**.

---

## 📊 Highlights do Dashboard
* **Volume Processado (TPV):** R$ 917,92 Mi em mais de 10 milhões de transações.
* **Métricas Globais de Risco:** Monitoramento contínuo da taxa global de fraude (**0,81%**), identificando desvios e picos em séries temporais diárias.
* **Análise por Canal de Pagamento:** Mapeamento da preferência de transações (**PIX representando 45,08%** do volume total).
* **Análise Categorizada de Fraude:** Identificação detalhada das categorias mais críticas, com destaque para a área de **Transferência (0,83%)**.

---

## 🏗️ Arquitetura da Solução

```text
[ Dados Brutos / Parquet ] 
           │
           ▼
[ Pipeline ETL em Python ] ──► Limpeza, Validação e Agregação
           │
           ▼
[ Modelagem Star Schema ]  ──► fato_diaria_transacoes & Dimensões
           │
           ▼
[ Dashboard Power BI ]      ──► Métricas DAX & UX/UI Executiva
```

---

## 🛠️ Tecnologias Utilizadas

* **Linguagem & Processamento:** Python, PySpark, Pandas.
* **Modelagem & Armazenamento:** SQL, Parquet, Star Schema.
* **Data Visualization & Analytics:** Power BI, DAX (Data Analysis Expressions).
* **Versionamento & Git:** Git, GitHub.

---

## 📁 Estrutura do Repositório

```text
├── data/              # Instruções sobre os dados (não versionados via gitignore)
├── src/               # Scripts Python de ETL e tratamento de dados
│   └── etl_pipeline.py
├── pbix/              # Arquivo de relatório do Power BI (.pbix)
├── docs/              # Capturas de tela e assets do projeto
│   └── dashboard.png
├── .gitignore         # Arquivos ignorados pelo Git
├── requirements.txt   # Dependências do projeto Python
└── README.md          # Documentação principal
```

---

## 🔧 Como Executar o Projeto

1. **Clonar o repositório:**
   ```bash
   git clone [https://github.com/leoSinhorine/finpulse-engine.git](https://github.com/leoSinhorine/finpulse-engine.git)
   cd finpulse-engine
   ```

2. **Criar e ativar ambiente virtual:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   # ou
   .venv\Scripts\activate     # Windows
   ```

3. **Instalar dependências:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Executar o Pipeline de Dados:**
   ```bash
   python src/etl_pipeline.py
   ```

---

## 👤 Autor
Desenvolvido por **Leonardo Freitas Sinhorine**.  
[![LinkedIn](img/FinPulse_Dashboard.gif)](https://www.linkedin.com/in/leonardo-sinhorine-b42b9b302/)