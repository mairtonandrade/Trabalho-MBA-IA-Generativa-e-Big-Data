# Resultados de Execucao (Evidencia)

Execucao realizada localmente no ambiente Windows com `python run_all.py`.

## 1) Ingestao

- Tempo de leitura: `3.23s`
- Registros brutos: `3,066,766`

## 2) Tratamento

- Tempo de limpeza: `0.44s`
- Registros apos limpeza: `2,998,568`

## 3) Performance

- Operacao simples (`count`): `1.32s`
- Operacao agregada (`groupBy`): `5.32s`

## 4) EDA (amostras)

- Estatisticas descritivas geradas para:
  - `trip_distance`
  - `fare_amount`
  - `tip_amount`
  - `total_amount`
  - `trip_duration_minutes`
- Vendas por periodo calculadas.
- Horas de maior atividade identificadas (picos em 17h-19h).

## 5) Modelagem Preditiva

- Tempo de treino: `58.43s`
- Tempo de inferencia: `0.12s`
- Accuracy: `0.9803`
- Precision: `0.9803`
- Recall: `0.9803`

## 6) Conclusao tecnica

O pipeline processou milhoes de registros e demonstrou:

- escalabilidade no processamento distribuido com Spark;
- diferenca de custo entre operacoes simples e agregadas;
- desempenho preditivo alto para o alvo de classificacao definido.
