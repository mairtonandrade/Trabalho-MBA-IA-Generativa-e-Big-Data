# Trabalho MBA - IA Generativa e Big Data

Projeto final de MBA com pipeline completo de dados em ambiente Big Data usando PySpark, cobrindo ingestao, tratamento, EDA, performance e modelagem preditiva.

## Visao Geral

Este repositório implementa um fluxo de dados ponta a ponta, com separacao entre scripts de engenharia e notebook de apresentacao.

Objetivos atendidos:

- Ingestao de base com mais de 1 milhao de linhas.
- Tratamento e padronizacao de dados com Spark DataFrame API.
- EDA com indicadores de negocio e visualizacoes.
- Medicao de performance de operacoes Spark.
- Modelo preditivo com PySpark MLlib.
- Estrutura pronta para avaliacao academica e publicacao no GitHub.

## Dataset

- **Nome:** NYC Yellow Taxi Trip Records (January/2023)
- **Fonte oficial:** [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- **Arquivo:** `yellow_tripdata_2023-01.parquet`
- **URL publica:** `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet`
- **Volume:** 3.066.766 registros brutos
- **Formato:** Parquet

### O que a base representa

Esta base registra corridas de taxi amarelo em Nova York, com informacoes operacionais e financeiras de cada viagem. Cada linha representa uma corrida, incluindo horario de inicio/fim, distancia, origem/destino, forma de pagamento e valores cobrados.

Em termos de negocio, a base permite analisar:

- demanda por horario e periodo;
- receita e ticket medio;
- comportamento operacional das corridas;
- padroes para problemas de classificacao/predicao.

### Motivo da escolha da base

A base foi escolhida por quatro motivos principais:

1. **Escala real de Big Data:** mais de 3 milhoes de registros em um unico mes.
2. **Qualidade para engenharia de dados:** formato colunar Parquet, adequado para Spark.
3. **Riqueza analitica:** combina variaveis temporais, geograficas e monetarias.
4. **Adequacao ao objetivo do MBA:** viabiliza EDA robusta e modelo preditivo com PySpark MLlib.

### Dicionario de dados (colunas principais)

- `vendorid`: identificador do provedor da corrida.
- `tpep_pickup_datetime`: data/hora de inicio.
- `tpep_dropoff_datetime`: data/hora de fim.
- `passenger_count`: quantidade de passageiros.
- `trip_distance`: distancia da corrida.
- `pulocationid`: zona de embarque.
- `dolocationid`: zona de desembarque.
- `payment_type`: tipo de pagamento.
- `fare_amount`: tarifa base.
- `tip_amount`: gorjeta.
- `total_amount`: valor total pago.

## Arquitetura do Projeto

```text
Trabalho-MBA-IA-BigData/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── analytics/
│   ├── model/
│   └── plots/
├── docs/
│   ├── EXECUCAO_WINDOWS.md
│   └── RESULTADOS_EXECUCAO.md
├── notebooks/
│   └── analise_bigdata.ipynb
├── src/
│   ├── ingestion.py
│   ├── processing.py
│   ├── eda.py
│   └── model.py
├── run_all.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Stack Tecnologica

- Python 3.11+
- PySpark 3.5.1
- SparkSession + DataFrame API
- PySpark MLlib
- Pandas
- Matplotlib + Seaborn
- Jupyter Notebook

## Pipeline Implementado

### 1) Ingestao (`src/ingestion.py`)

- Cria SparkSession com configuracoes de desempenho.
- Le o dataset Parquet.
- Exibe schema.
- Registra tempo de leitura e contagem.
- Na execucao local, a leitura foi realizada a partir de arquivo Parquet local em `data/raw` (download da URL publica), mantendo o mesmo conteudo da fonte oficial.

### 2) Processamento (`src/processing.py`)

- Padroniza nomes de colunas.
- Corrige tipagem.
- Remove nulos em campos criticos.
- Remove duplicidades.
- Cria `trip_duration_minutes`.

#### Tratamento realizado (o que foi feito e como)

1. **Padronizacao de nomes de colunas**
   - Conversao para minusculo e nomes consistentes (ex.: `VendorID` -> `vendorid`).

2. **Tratamento de tipagem**
   - Conversao explicita de colunas numericas para tipos adequados (`IntegerType`, `DoubleType`).
   - Conversao de colunas de data/hora para `TimestampType` para permitir calculos temporais.

3. **Tratamento de valores nulos**
   - Remocao de registros com nulos em campos essenciais para analise:
     - `tpep_pickup_datetime`
     - `tpep_dropoff_datetime`
     - `trip_distance`
     - `total_amount`

4. **Regras de qualidade de dados**
   - Filtro de valores invalidos:
     - `trip_distance > 0`
     - `total_amount > 0`
   - Filtro de duracao positiva de corrida (`trip_duration_minutes > 0`).

5. **Remocao de duplicados**
   - Deduplicacao por chave composta de negocio (fornecedor + timestamps + atributos da viagem/valor).

6. **Criacao de atributo derivado**
   - `trip_duration_minutes` calculado pela diferenca entre horario de fim e inicio da corrida, em minutos.

Esses passos garantem consistencia minima para EDA e modelagem, reduzindo ruido e vies causado por registros invalidos.

### 3) EDA (`src/eda.py`)

- Estatisticas descritivas.
- Vendas por periodo.
- Ticket medio.
- Corridas por hora.
- Zonas mais ativas.
- Exporta figuras para `data/plots`.

### 4) Modelagem (`src/model.py`)

- Problema de classificacao: corrida de alto valor (`is_high_value_trip`).
- Engenharia de atributos com `StringIndexer` e `VectorAssembler`.
- Modelo de classificacao com MLlib.
- Avaliacao com `Accuracy`, `Precision` e `Recall`.

### 5) Execucao integrada (`run_all.py`)

- Script de execucao completa para ambiente Windows local.
- Roda todas as etapas em memoria quando houver restricoes de IO Hadoop nativo.

## Resultados obtidos (execucao real)

Resumo da execucao local:

- Registros brutos: `3.066.766`
- Registros apos limpeza: `2.998.568`
- Tempo leitura: `3.23s`
- Tempo operacao simples (`count`): `1.32s`
- Tempo agregacao (`groupBy`): `5.32s`
- Accuracy: `0.9803`
- Precision: `0.9803`
- Recall: `0.9803`

Detalhes completos em `docs/RESULTADOS_EXECUCAO.md`.

## Como Executar

### Ambiente

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Execucao recomendada (Windows)

```bash
python run_all.py
```

### Execucao modular (scripts separados)

```bash
python src/ingestion.py
python src/processing.py
python src/eda.py
python src/model.py
```

> Observacao: em Windows, a escrita Parquet pode exigir configuracao extra de Hadoop nativo. O guia esta em `docs/EXECUCAO_WINDOWS.md`.

### Notebook

```bash
jupyter notebook notebooks/analise_bigdata.ipynb
```

## Evidencias para Apresentacao

Inclua no GitHub:

- prints do schema e da contagem total;
- prints dos tempos de execucao;
- prints dos graficos gerados;
- print das metricas do modelo;
- breve analise critica dos resultados.

## Publicacao no GitHub

Repositório de destino:

- `mairtonandrade/Trabalho-MBA-IA-Generativa-e-Big-Data`

Comandos sugeridos:

```bash
git init
git add .
git commit -m "Projeto final MBA: pipeline Big Data com PySpark"
git branch -M main
git remote add origin https://github.com/mairtonandrade/Trabalho-MBA-IA-Generativa-e-Big-Data.git
git push -u origin main
```
