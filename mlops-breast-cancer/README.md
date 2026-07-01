# MLOps Breast Cancer

Projeto completo de **Machine Learning + MLOps** para classificação de tumores (benigno/maligno) com o dataset Breast Cancer do Scikit-Learn, simulando uma arquitetura real de produção.

## Equipe: João Colombo, Lucas Henrique e Vitor Maiochi

## Objetivo

Implementar um pipeline ponta a ponta com:

- Importação e persistência da base
- EDA automatizada com geração de relatórios
- Pré-processamento com split e escalonamento
- Treinamento de 3 modelos (Random Forest, SVM e TensorFlow/Keras)
- Avaliação com múltiplas métricas
- Seleção automática do melhor modelo (F1, com desempate por Accuracy)
- Persistência do artefato vencedor + metadata
- Exposição do modelo via API REST (FastAPI)
- Consumo da API por interface web (Streamlit)
- Re-treinamento com promoção condicional de modelo (MLOps)
- Testes automatizados com Pytest



## Arquitetura

```text
mlops-breast-cancer/
├── app/
│   ├── api/
│   │   ├── main.py
│   │   ├── routes.py
│   │   ├── schemas.py
│   │   └── predictor.py
│   └── web/
│       └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── metadata.json
├── notebooks/
│   └── exploratory_analysis.ipynb
├── reports/
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── trainer.py
│   ├── evaluator.py
│   ├── model_selector.py
│   ├── save_model.py
│   ├── retrain.py
│   └── utils.py
├── tests/
│   ├── test_api.py
│   ├── test_training.py
│   └── test_predict.py
├── .gitignore
├── README.md
├── requirements.txt
└── pyproject.toml
```



## Fluxograma do Pipeline

```text
Importação da base
      ↓
EDA automatizada
      ↓
Pré-processamento (split + scaler)
      ↓
Treinamento (RF, SVM, TF)
      ↓
Avaliação completa
      ↓
Seleção do melhor modelo (F1/Accuracy)
      ↓
Persistência do artefato e metadata
      ↓
API FastAPI (/predict)
      ↓
App Streamlit
      ↓
Re-treino com promoção condicional
```



## Tecnologias

- Python 3.12
- Scikit-Learn
- TensorFlow / Keras
- Pandas / NumPy
- Matplotlib / Seaborn
- Joblib
- FastAPI / Uvicorn
- Streamlit
- Pytest
- Pydantic
- Git



## Métricas calculadas

Todos os modelos são avaliados automaticamente com:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Confusion Matrix
- Classification Report

A tabela comparativa é salva em `reports/metrics.csv`.

## Regras de seleção automática

1. Maior **F1 Score**
2. Em caso de empate, maior **Accuracy**



## Instalação

No diretório `mlops-breast-cancer`:

```bash
python -m venv .venv
```

Ativar ambiente virtual:

- Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

- Linux/macOS:

```bash
source .venv/bin/activate
```

Instalar dependências:

```bash
pip install -r requirements.txt
```



## Como treinar

```bash
python -m src.trainer
```

Saídas esperadas:

- `data/raw/breast_cancer.csv`
- `data/processed/train.csv`
- `data/processed/test.csv`
- `reports/metrics.csv`
- `reports/confusion_matrix.png`
- `reports/correlation_heatmap.png`
- `reports/pairplot.png`
- `reports/histograms.png`
- `reports/boxplots.png`
- `reports/descriptive_stats.csv`
- `reports/missing_values.csv`
- `reports/outliers_summary.csv`
- `models/best_model.pkl` **ou** `models/best_model.keras`
- `models/metadata.json`
- `models/best_scaler.pkl` (somente quando o vencedor é Keras)



## Como re-treinar (MLOps)

```bash
python -m src.retrain
```

Comportamento:

- Carrega score do modelo atual
- Treina novos candidatos
- Compara novo vencedor com modelo atual
- Promove apenas se o novo for melhor
- Restaura modelo anterior se não houver melhoria
- Registra decisão em `reports/retrain.log`



## Como subir a API

```bash
uvicorn app.api.main:app --reload
```

API disponível em:

- `http://127.0.0.1:8000`
- Swagger: `http://127.0.0.1:8000/docs`



### Endpoints

- `GET /` → mensagem da API
- `GET /health` → status, modelo carregado e versão
- `POST /predict` → predição com 30 features



## Como subir o Streamlit

Com a API já em execução:

```bash
streamlit run app/web/streamlit_app.py
```

Opcionalmente configurar URL da API:

- Windows PowerShell:

```bash
$env:API_URL="http://127.0.0.1:8000"
streamlit run app/web/streamlit_app.py
```



## Exemplos de requisições e respostas



### `GET /`

Resposta:

```json
{
  "message": "MLOps Breast Cancer API"
}
```



### `GET /health`

Resposta:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "Random Forest",
  "version": "1.0.0"
}
```



### `POST /predict`

Request:

```json
{
  "features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]
}
```

Resposta:

```json
{
  "predicted_class": "maligno",
  "probability": 0.9651,
  "model_used": "SVM",
  "model_version": "1.0.0"
}
```



## Testes automatizados

Executar:

```bash
pytest
```

Cobertura atual de testes:

- Treinamento e geração de artefatos (`tests/test_training.py`)
- Predição e formato de payload (`tests/test_predict.py`)
- Endpoints da API (`tests/test_api.py`)



## Logging

Eventos registrados via módulo `logging`:

- Treinamento iniciado
- Modelo treinado
- Métricas
- Modelo escolhido
- Modelo salvo
- API iniciada
- Predições realizadas
- Decisão de re-treino e promoção



## Boas práticas aplicadas

- Tipagem com Type Hints em todos os módulos
- Docstrings para classes e funções
- Separação por responsabilidade (SRP)
- Baixo acoplamento entre camadas
- Pipeline de treino desacoplado da camada de serving
- Persistência de metadata para rastreabilidade
- Código preparado para evolução de versão/modelo

