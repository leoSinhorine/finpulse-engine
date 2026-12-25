# FinPulse Engine v2

[![CI](https://github.com/leoSinhorine/finpulse-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/leoSinhorine/finpulse-engine/actions/workflows/ci.yml)

Pipeline de dados que gera transações financeiras **sintéticas**, organiza, valida e procura
fraudes, com orquestração no Airflow e saída pronta para o Power BI.

## Problema

Fraude é rara: aqui, cerca de 0,8% das compras. Uma equipe de análise só consegue revisar uma parte
pequena do total. A pergunta do projeto é: **se só 1% das compras pode ser revisado, um modelo
escolhe melhor do que uma regra simples?**

## Resultado

Modelo e regra foram calibrados para sinalizar cerca de 1% das compras e medidos em 2 milhões de
transações dos últimos 40 dias, que não entraram no treino.

| Método | Alertas | Precisão | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | 18.797 | 23,8% | 27,7% | 0,256 | 0,177 |
| Regra simples, mesmo limite de alertas | 19.448 | 16,8% | 20,2% | 0,183 | 0,152 |
| Regra simples, sem limite de alertas | 69.269 | 13,2% | 56,8% | 0,214 | 0,152 |
| Sorteio (referência) | - | 0,8% | - | - | 0,008 |

O modelo foi melhor com o mesmo esforço de revisão, mas o ganho é modesto: de cada 4 alertas, cerca
de 3 são falsos. Sem limite de alertas, a regra encontra mais fraudes, ao custo de 3,7 vezes mais
revisões.

A regra dá um ponto por sinal: valor de pelo menos 5 vezes a média do cliente, 4 ou mais compras em
1 hora, ou pelo menos 8 horas de distância do horário habitual. O valor relativo desempata.

**Onde cada um acerta** (percentual sinalizado no teste):

| Tipo de compra | Modelo | Regra (mesmo limite) |
|---|---:|---:|
| Fraude: várias compras seguidas | 71,9% | 4,0% |
| Fraude: valor muito alto | 5,6% | 71,1% |
| Fraude: horário incomum | 15,0% | 9,4% |
| Fraude: discreta | 0,8% | 3,2% |
| Legítima: várias compras seguidas | 53,8% | 0,8% |
| Legítima: valor muito alto | 4,5% | 51,8% |

Os dois se complementam: o modelo acha sequências de compras e a regra acha valores altos. Nenhum
deles pega bem a fraude discreta.

## Arquitetura

```mermaid
flowchart TD
    A[Gerador<br/>NumPy + Polars] --> B[Bronze<br/>Parquet por dia]
    B --> C[Gold<br/>DuckDB]
    C --> D{Qualidade<br/>Pandera}
    D --> E[Score de fraude<br/>Isolation Forest]
    E --> F{Validação<br/>do score}
    F --> G[(Data Warehouse<br/>SQLite)]
    G -.-> H[Power BI]
```

O Airflow executa essas seis tarefas em sequência, uma vez por dia. Se uma validação falha, nada é
carregado no banco.

| Tabela | Uma linha por | Destino |
|---|---|---|
| `fato_diaria_transacoes` | dia, canal e categoria | Parquet e banco |
| `dim_perfil_cliente` | cliente | Parquet e banco |
| `fato_alertas_fraude` | compra sinalizada pelo modelo | Parquet e banco |
| `fato_score_fraude` | compra | só Parquet |

### Decisões principais

- **Rodar de novo não duplica.** Cada dia tem sua partição e sua semente. Reprocessar o dia
  sobrescreve a partição com os mesmos dados.
- **Sem olhar o futuro.** Média, desvio e horário habitual usam só as compras anteriores do cliente.
- **Sem cola.** O rótulo, o cenário e o perfil usado pelo gerador não são features.
- **Memória limitada.** O DuckDB calcula as features e grava em disco; a pontuação é feita em lotes.

## Painel no Power BI

O arquivo está em [`pbix/finpulse_dashboard.pbix`](pbix/finpulse_dashboard.pbix) e já traz os dados
carregados. Ele tem duas páginas.

**Visão geral:** volume, ticket e fraude, com filtros de período, meio de pagamento e categoria.

![Página Visão geral do painel](img/dashboard.png)

A **taxa de fraude por valor (2,83%)** divide os reais em fraude pelo volume total. A **taxa por
quantidade (0,81%)** divide o número de fraudes pelo número de transações. A primeira é maior porque
as fraudes simuladas têm, em média, valor mais alto.

**Detecção de fraude:** resultado do modelo no período de teste, comparado com a regra simples.

![Página Detecção de fraude do painel](img/dashboard-fraude.png)

O modelo encontra melhor as compras em sequência, e a regra encontra melhor os valores muito altos.
Os dois também erram mais com clientes legítimos que se comportam desse mesmo jeito.

Para atualizar os dados no seu computador, mude o parâmetro `PastaProjeto` em **Transformar dados >
Editar parâmetros** para a pasta do projeto e clique em **Atualizar**. As datas de teste citadas no
texto da segunda página são fixas.

O código da primeira versão está na tag
[`v1.0`](https://github.com/leoSinhorine/finpulse-engine/tree/v1.0).

## Como a fraude é simulada

Cada cliente tem valor típico, variação, horário habitual e frequência próprios. A fraude é um desvio
desse perfil: compras seguidas, horário incomum ou valor alto. Para não ficar fácil demais:

- 20% das fraudes são discretas, com valor só um pouco maior e no horário normal;
- clientes legítimos também fazem compras seguidas, de valor alto ou em horário estranho;
- o rótulo tem erro: 5% das fraudes não são reportadas e 0,05% das compras boas são contestadas.

## Números medidos

Base de 07/06/2026 a 23/12/2026, com 200 dias e 50 mil transações por dia:

| Medida | Valor |
|---|---:|
| Transações sintéticas | 10.000.000 |
| Clientes | 99.966 |
| Volume simulado (TPV) | R$ 973,83 milhões |
| Taxa de fraude por quantidade (rótulo) | 0,81% |
| Taxa de fraude por valor (rótulo) | 2,83% |
| Alertas do modelo | 96.111 |

Tempo por etapa em um i5-12400F, com DuckDB limitado a 700 MB e 4 threads:

| Etapa | Tempo |
|---|---:|
| Geração dos 10 milhões | 12 s |
| Tabelas Gold | 1,8 s |
| Qualidade da Gold | 0,2 s |
| Features, treino e pontuação | 107 s |
| Validação do score | 0,8 s |
| Carga no banco | 0,5 s |

No Airflow em Docker, a DAG completa levou cerca de 2 minutos sobre os 10 milhões de linhas. Rodei a
mesma data duas vezes e comparei: as três tabelas do banco e as métricas ficaram idênticas.

O pico de memória das etapas depois da geração foi de 903 MB. Os resultados do modelo estão em
[`data/artifacts/metricas_modelo.json`](data/artifacts/metricas_modelo.json).

## Como rodar

Requisitos: Python 3.11 ou 3.12. Para o Airflow, Docker com pelo menos 4 GB de memória.

### Sem Airflow

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
export PYTHONPATH=src            # PowerShell: $env:PYTHONPATH = "src"

# Base pequena: 30 dias com 5 mil transações
python -m finpulse.cli generate --start 2026-06-01 --end 2026-06-30 --rows 5000
python -m finpulse.cli analytics
python -m finpulse.cli quality
python -m finpulse.cli fraud
python -m finpulse.cli load
```

Para o volume final, use `--start 2026-06-07 --end 2026-12-23` sem `--rows`.

### Com Airflow

```bash
cp .env.example .env
docker compose build
docker compose up -d
```

Abra `http://localhost:8080` (usuário e senha locais no `.env`) e ative a DAG `finpulse_pipeline`.
Gere alguns dias pela linha de comando antes: com um único dia não há como separar treino e teste.

### Testes

```bash
ruff check .
pytest
```

São 23 testes, com dados pequenos em pasta temporária. O GitHub Actions roda lint e testes a cada
push na `main` e em pull requests.

## Limitações

- **Os dados são sintéticos.** Os resultados não indicam desempenho com fraudes reais.
- Os padrões de fraude foram definidos por mim, e as features medem comportamentos parecidos. Em
  dados reais, o desempenho pode ser bem diferente.
- Canal e categoria são sorteados sem relação com fraude. Diferenças entre eles no dashboard são
  acaso.
- O modelo é treinado de novo a cada execução, sobre todo o histórico. Em produção, treino e
  pontuação seriam separados.
- A carga recria as tabelas do banco a cada execução, em vez de ser incremental.
- O código aceita Postgres como destino (`DW_TARGET=postgres`), mas só a carga em SQLite é testada.

## Autor

Leonardo Freitas Sinhorine · [LinkedIn](https://www.linkedin.com/in/leonardo-sinhorine)
