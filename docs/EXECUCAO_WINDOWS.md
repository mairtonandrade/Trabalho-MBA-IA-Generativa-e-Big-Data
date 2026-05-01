# Guia de Execucao no Windows

Este documento descreve o caminho mais estavel para executar o projeto em Windows.

## 1. Requisitos recomendados

- Python 3.11+ (Anaconda ou instalacao padrao)
- Java 17 (Temurin recomendado)
- Pip atualizado

## 2. Instalacao

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 3. Configuracao Java na sessao atual

Se necessario, defina Java 17 na sessao:

```powershell
$env:JAVA_HOME="C:\Program Files\Eclipse Adoptium\jdk-17.0.18.8-hotspot"
```

## 4. Execucao recomendada

```powershell
python run_all.py
```

Esse script executa o pipeline completo com foco em compatibilidade local no Windows.

## 5. Sobre os scripts modulares (`src/*.py`)

Os scripts separados sao mantidos para organizacao da arquitetura e podem ser executados individualmente.
Em algumas configuracoes Windows, a escrita Parquet via Hadoop local pode exigir binarios nativos adicionais.

Se houver erro relacionado a Hadoop nativo (`winutils`/`NativeIO`), use a execucao integrada com `run_all.py` para gerar evidencias da entrega.
