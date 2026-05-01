# Dados Escolhidos e Tratamento

## 1) Base escolhida

- **Dataset:** NYC Yellow Taxi Trip Records (January/2023)
- **Fonte:** NYC TLC
- **Formato:** Parquet
- **Escala:** 3.066.766 linhas (volume de Big Data para o contexto do projeto)

## 2) O que essa base descreve

A base contem eventos de corridas de taxi amarelo em Nova York. Cada registro representa uma corrida e inclui:

- horario de embarque e desembarque;
- distancia da corrida;
- local de origem e destino (IDs de zona);
- tipo de pagamento;
- valores monetarios (tarifa, gorjeta, total).

Isso permite combinar analise operacional (demanda, horarios de pico) e analise financeira (ticket medio, receita).

## 3) Por que essa base foi escolhida

1. **Volume:** atende ao requisito de milhoes de registros.
2. **Formato analitico:** Parquet e eficiente para leitura em Spark.
3. **Aplicabilidade:** adequada para EDA e classificacao preditiva.
4. **Qualidade didatica:** possui atributos temporais, categoricos e numericos.

## 4) Leitura da base (ingestao)

A leitura e feita com PySpark DataFrame API:

- Inicializacao de `SparkSession`.
- Leitura via `spark.read.parquet(...)`.
- Inspecao de schema para confirmar estrutura e tipos.
- Contagem de registros para validar volume processado.

No ambiente local Windows, a estrategia adotada foi:

- baixar o Parquet da URL publica para `data/raw`;
- ler o arquivo local com Spark.

Isso garante estabilidade de execucao mantendo os mesmos dados da fonte original.

## 5) Tratamento realizado (o que e como)

### 5.1 Padronizacao de colunas

- Nomes normalizados para minusculo.
- Renomeacao para padrao consistente entre scripts.

### 5.2 Tipagem de dados

- Conversao de campos numericos para tipos adequados.
- Conversao de campos temporais para timestamp.

### 5.3 Nulos

Remocao de linhas com nulos em variaveis criticas para analise/modelo:

- `tpep_pickup_datetime`
- `tpep_dropoff_datetime`
- `trip_distance`
- `total_amount`

### 5.4 Regras de qualidade

- Mantidas apenas corridas com `trip_distance > 0`.
- Mantidas apenas corridas com `total_amount > 0`.
- Mantidas apenas corridas com duracao positiva.

### 5.5 Duplicidade

- Remocao de duplicados com base em chave composta de negocio.

### 5.6 Feature derivada

- Criacao de `trip_duration_minutes` pela diferenca entre dropoff e pickup.

## 6) Impacto do tratamento

O tratamento reduz inconsistencias e melhora a confiabilidade das etapas seguintes:

- EDA mais fiel a operacao real;
- metricas de performance mais representativas;
- melhor base para treinamento do modelo preditivo.
