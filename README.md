# 🤖 JhonesIA — pipeline automatizado de Data Science e Machine Learning, do CSV bruto ao modelo explicado

### Python · pandas · scikit-learn · XGBoost · LightGBM · SHAP · Streamlit · Plotly · Jupyter

![versão](https://img.shields.io/badge/vers%C3%A3o-v1.0-4a5563) ![license](https://img.shields.io/badge/license-n%C3%A3o%20definida-4a5563)

## Status

🟢 **Concluído — Versão 1.0**

Plataforma automatizada para **diagnóstico, limpeza, preparação, modelagem e interpretação de dados**, estruturada em cinco camadas independentes e integradas.

O JhonesIA transforma dados tabulares em um fluxo completo de Machine Learning, combinando **Data Quality, Feature Engineering, Model Selection, Explainable AI e geração de insights** em uma interface interativa desenvolvida com Streamlit.

---

## Descrição / Contexto

O JhonesIA foi desenvolvido para automatizar etapas recorrentes de projetos de **Data Science e Machine Learning**, reduzindo o trabalho manual envolvido na preparação dos dados e na comparação inicial de modelos.

A arquitetura organiza o pipeline em cinco camadas:

```text
Dados Brutos
     ↓
1. Diagnóstico
     ↓
2. Limpeza
     ↓
3. Preparação
     ↓
4. Modelagem
     ↓
5. Insights
     ↓
Modelo + Explicações + Recomendações
```

Cada camada possui responsabilidades próprias e pode ser executada ou evoluída de forma independente.

---

## ⚙️ Funcionamento — Pipeline em 5 Camadas

### 1. Diagnóstico

Analisa os dados de entrada e identifica problemas de qualidade.

#### Funcionalidades

* Detecção de valores ausentes;
* Identificação de outliers;
* Detecção de duplicatas;
* Análise de tipos de dados;
* Identificação de inconsistências;
* Estatísticas descritivas;
* Geração de relatório visual por coluna.

---

### 2. Limpeza

Aplica transformações para preparar os dados para modelagem.

#### Tratamento de valores ausentes

* Média;
* Mediana;
* KNN.

#### Normalização

* StandardScaler;
* MinMaxScaler;
* RobustScaler.

#### Codificação categórica

* OneHot Encoding;
* Label Encoding.

---

### 3. Preparação

Camada de **Feature Engineering** e preparação para treinamento.

#### Funcionalidades

* Detecção automática de domínio;
* Identificação de cenários como Crédito, Vendas e RH;
* Criação de features específicas do domínio;
* Seleção das features mais relevantes;
* Seleção de até 20 features para modelagem;
* Preparação do dataset final para treinamento.

---

### 4. Modelagem

Executa múltiplos algoritmos e compara seus resultados.

#### Modelos disponíveis

* Regressão Linear;
* Regressão Logística;
* Random Forest;
* Gradient Boosting;
* XGBoost;
* LightGBM.

O pipeline avalia os modelos e seleciona automaticamente aquele que apresenta o melhor desempenho segundo o critério utilizado.

#### Saídas

* Métricas de performance;
* Ranking de modelos;
* Feature importance;
* Modelo selecionado;
* Resultados detalhados da execução.

---

### 5. Insights

Transforma os resultados do modelo em informações interpretáveis.

#### Funcionalidades

* Explicabilidade utilizando **SHAP**;
* Importância global das features;
* Interpretação das decisões;
* Recomendações baseadas nos resultados;
* Simulação de thresholds;
* Relatório executivo.

---

## Interface

O JhonesIA possui uma interface interativa em **Streamlit**, organizada em seis abas:

| Aba             | Objetivo                                      |
| --------------- | --------------------------------------------- |
| **Diagnóstico** | Qualidade, tipos, valores ausentes e outliers |
| **Limpeza**     | Transformações e comparação antes/depois      |
| **Preparação**  | Features criadas e seleção final              |
| **Modelagem**   | Performance e comparação dos modelos          |
| **Insights**    | SHAP, interpretações e recomendações          |
| **Resumo**      | Consolidação executiva dos resultados         |

#### Recursos da interface

* Interface em português;
* Upload dinâmico de arquivos CSV;
* Seleção flexível da variável alvo;
* Dados sintéticos para demonstração;
* Detecção automática de domínio;
* Execução automatizada do pipeline;
* Visualizações interativas;
* Relatório consolidado.

---

## 🏗️ Arquitetura Técnica

A implementação segue um padrão **Service + Functions**.

```text
Service
  ↓
Orquestração da camada
  ↓
Functions
  ↓
Processamento / Transformações
  ↓
Resultado estruturado
  ↓
Logs + Dados processados
```

#### Service

Responsável por:

* Orquestrar a camada;
* Controlar o fluxo de execução;
* Coordenar as funções;
* Consolidar resultados.

#### Functions

Responsáveis pela implementação das operações:

* Funções reutilizáveis;
* Funções testáveis;
* Processamento independente;
* Tratamento de erros.

#### Princípios utilizados

* Separação de responsabilidades;
* Modularidade;
* Reutilização;
* Testabilidade;
* Tratamento estruturado de erros;
* Independência entre camadas.

---

## Arquitetura do Pipeline

```text
                   ┌──────────────────────┐
                   │      CSV / Data      │
                   └──────────┬───────────┘
                              ↓
                   ┌──────────────────────┐
                   │  1. Diagnosis Layer  │
                   │ Quality / Outliers   │
                   └──────────┬───────────┘
                              ↓
                   ┌──────────────────────┐
                   │  2. Cleaning Layer   │
                   │ Imputation / Scaling │
                   └──────────┬───────────┘
                              ↓
                   ┌──────────────────────┐
                   │ 3. Preparation Layer │
                   │ Feature Engineering  │
                   └──────────┬───────────┘
                              ↓
                   ┌──────────────────────┐
                   │  4. Modeling Layer   │
                   │ Model Comparison     │
                   └──────────┬───────────┘
                              ↓
                   ┌──────────────────────┐
                   │   5. Insights Layer  │
                   │ SHAP / Recommendations│
                   └──────────┬───────────┘
                              ↓
                   ┌──────────────────────┐
                   │   Dashboard / Report │
                   └──────────────────────┘
```

---

## 📊 Resultados — Performance

Resultados observados no cenário de teste descrito pelo projeto:

| Etapa                            | Tempo aproximado |
| -------------------------------- | ---------------: |
| Pipeline completo — 1.000 linhas |         **20 s** |
| Treinamento paralelo dos modelos |          **7 s** |
| Computação SHAP                  |          **3 s** |
| Carregamento do Streamlit        |        **< 2 s** |

Os tempos dependem do tamanho e das características do dataset e do ambiente de execução.

---

## 🚀 Aplicações — Exemplos de Uso

### Análise de Risco de Crédito

Exemplo de entrada:

```text
age
income
credit_score
loan_amount
approval
```

Definição:

```text
Target → approval
Domain → CREDIT
```

O pipeline pode gerar features como:

```text
debt_to_income
loan_to_income
credit_utilization
```

---

### Previsão de Vendas

Exemplo:

```text
product_price
category
month
quantity_sold
```

Possíveis transformações:

```text
price_bins
revenue_per_product
seasonal_indicators
```

---

### Análise de Churn

Exemplo:

```text
salary
department
tenure
churn
```

O pipeline pode detectar o domínio e analisar variáveis relevantes para a classificação.

---

## ▶️ Como rodar localmente

### Requisitos

* Python 3.10+
* CPU compatível;
* Aproximadamente 300 MB de RAM como referência mínima para o cenário descrito;
* GPU não é necessária.

---

### Instalação

```bash
pip install -r requirements.txt
```

O `requirements.txt` versionado inclui também FastAPI, uvicorn, pydantic, CatBoost, matplotlib, seaborn, ydata-profiling, missingno, anthropic e python-dotenv. Dependências principais:

```text
pandas
scikit-learn
xgboost
lightgbm
shap
streamlit
plotly
```

---

## Dashboard

Executar:

```bash
streamlit run streamlit_app.py
```

Acesse:

```text
http://localhost:8501
```

Fluxo:

```text
Upload CSV
   ↓
Selecionar Target
   ↓
Executar Pipeline
   ↓
Diagnóstico
   ↓
Limpeza
   ↓
Preparação
   ↓
Modelagem
   ↓
Insights
   ↓
Resumo
```

---

## Teste Automatizado

Para executar o fluxo completo com dados de exemplo:

```bash
python test_jhonesia.py
```

O cenário de teste informado pelo projeto executa o pipeline completo em aproximadamente **10 segundos**, dependendo do ambiente.

---

## Jupyter Notebooks

O projeto também disponibiliza notebooks para explorar individualmente cada etapa:

```bash
jupyter notebook notebooks/00_quick_start.ipynb
```

#### Notebooks

```text
notebooks/
├── 00_quick_start.ipynb
├── 01_diagnosis_layer.ipynb
├── 02_cleaning.ipynb
├── 03_preparation.ipynb
├── 04_modeling.ipynb
└── 05_insights.ipynb
```

---

## 📁 Estrutura do repositório

```text
jhonesia/
│
├── streamlit_app.py
├── test_jhonesia.py
├── README.md
├── requirements.txt
│
├── notebooks/
│   ├── 00_quick_start.ipynb
│   ├── 01_diagnosis_layer.ipynb
│   ├── 02_cleaning.ipynb
│   ├── 03_preparation.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_insights.ipynb
│
└── app/
    ├── layers/
    │   ├── diagnosis/
    │   ├── cleaning/
    │   ├── preparation/
    │   ├── modeling/
    │   └── insights/
    │
    └── utils/
```

Detalhe real do pacote `app/` (cada camada segue o padrão `service.py` + `functions/`):

```text
app/
├── main.py · config.py
├── api/                 # pacote reservado para a API (vazio além de __init__.py)
├── core/data_processor.py
├── llm/explainers.py
├── layers/
│   ├── diagnosis/functions/     # missing.py, outliers.py, profiling.py, schema_check.py
│   ├── cleaning/functions/      # encoding.py, imputation.py, scaling.py
│   ├── preparation/functions/   # detect_domain.py, feature_engineering.py, feature_selection.py
│   ├── modeling/functions/      # train_models.py, evaluate.py
│   └── insights/functions/      # shap_values.py, recommendations.py, threshold_simulation.py
├── storage/datasets/credit_risk_dataset.csv
└── utils/               # constants.py, helpers.py, logger.py
```

Também versionado na raiz: `Gravando 2026-04-27 181908.mp4` (gravação de demonstração, ver Evidências).

---

## 🛠️ Tecnologias

| Categoria            | Tecnologias        |
| -------------------- | ------------------ |
| Linguagem            | Python 3.10+       |
| Manipulação de dados | Pandas             |
| Machine Learning     | scikit-learn       |
| Gradient Boosting    | XGBoost · LightGBM |
| Explainable AI       | SHAP               |
| Visualização         | Plotly             |
| Dashboard            | Streamlit          |
| Experimentação       | Jupyter            |
| Testes               | Python Test Script |

---

## O que este projeto demonstra

* Construção de pipelines end-to-end de Data Science;
* Data Quality e diagnóstico automatizado;
* Tratamento e preparação de dados;
* Feature Engineering;
* Seleção automática de modelos;
* Comparação de algoritmos;
* Machine Learning supervisionado;
* Explainable AI com SHAP;
* Geração automatizada de insights;
* Desenvolvimento de aplicações analíticas com Streamlit;
* Arquitetura modular;
* Separação de responsabilidades;
* Automação de workflows de Machine Learning.

---

## ⚠️ Limitações da Versão 1.0

* A detecção automática de domínio depende das regras implementadas;
* Estratégias de Feature Engineering ainda são baseadas em regras pré-definidas;
* A seleção automática de modelos utiliza o critério definido pelo pipeline;
* A versão atual não implementa tuning avançado automatizado;
* Monitoramento contínuo de modelos ainda não faz parte da versão atual;
* APIs e deployment automatizado permanecem como extensões.

---

## 🖼️ Evidências

🎥 [Gravação de demonstração da interface (`Gravando 2026-04-27 181908.mp4`)](Gravando%202026-04-27%20181908.mp4)

---

## 🗺️ Roadmap

**v1.0 — Pipeline em 5 camadas + Streamlit** ✅ Concluída — diagnóstico, limpeza, preparação, modelagem e insights, com `test_jhonesia.py` e notebooks.

**v1.x — Próxima evolução** ⏳ Planejada — thresholds interativos, feature engineering configurável, validação cruzada, tuning, exportação/deployment, MLflow e séries temporais (detalhe abaixo).

### 🔮 Melhorias Futuras

### Thresholds Interativos

* Sliders para ajuste em tempo real;
* Comparação Precision / Recall / F1;
* Download das novas predições.

### Feature Engineering Customizável

* Criação e remoção de features;
* Heatmaps de correlação;
* Seleção de estratégias de feature selection.

### Comparação de Modelos

* Matrizes de confusão;
* Curvas ROC e PR;
* Comparação lado a lado;
* Exportação dos resultados.

### Tratamento Avançado

* Visualização dos outliers;
* Escolha da estratégia de tratamento;
* Comparação de métodos de imputação;
* Preview antes/depois.

### Validação Cruzada

* K-Fold;
* Stratified K-Fold;
* Time Series Split;
* Análise de estabilidade.

### Explainable AI

* SHAP Summary;
* Partial Dependence;
* Interações entre features;
* Exportação das visualizações.

### Export e Deployment

* Salvamento de modelos;
* ONNX;
* Script de inferência;
* API FastAPI;
* Docker.

### AutoML

* Optuna;
* Ray Tune;
* Ensemble;
* RFE;
* SelectKBest;
* Class imbalance handling.

### Monitoramento

* MLflow;
* Versionamento de experimentos;
* Histórico de execuções;
* Comparação entre runs;
* Alertas de degradação.

### Séries Temporais

* Detecção automática de dados temporais;
* Lag features;
* Rolling windows;
* Split temporal.

---

## Troubleshooting

#### Porta 8501 em uso

```bash
streamlit run streamlit_app.py --server.port 8502
```

#### CSV não carrega

Verifique:

* encoding;
* separador;
* formato do arquivo.

Exemplos comuns:

```text
UTF-8
,
;
```

#### `ModuleNotFoundError`

Execute a aplicação a partir da raiz:

```bash
cd jhonesia
```

E reinstale as dependências:

```bash
pip install -r requirements.txt
```

#### Streamlit lenta

* Reduza o tamanho do dataset;
* Evite datasets desnecessariamente grandes;
* Verifique memória disponível.

#### Gráficos não aparecem

Atualize o Plotly:

```bash
pip install --upgrade plotly
```

---

## Status

🟢 **Concluído — Versão 1.0**

A versão atual possui:

* ✅ Pipeline completo em 5 camadas;
* ✅ Dashboard interativo em Streamlit;
* ✅ Upload dinâmico de CSV;
* ✅ Seleção flexível da variável alvo;
* ✅ Diagnóstico automatizado;
* ✅ Limpeza e preparação;
* ✅ Feature Engineering;
* ✅ Treinamento e comparação de modelos;
* ✅ SHAP Explainability;
* ✅ Auto-detecção de domínio;
* ✅ Geração de insights;
* ✅ Relatório executivo;
* ✅ Teste automatizado;
* ✅ Notebooks de exploração.

#### Próxima evolução

A evolução planejada está concentrada em:

* Ajuste interativo de thresholds;
* Feature Engineering configurável;
* Validação cruzada;
* Tuning automatizado;
* Exportação e deployment;
* Monitoramento com MLflow;
* Suporte a séries temporais.

---

## 🤖 Autor

**Yuri Fernando Dubbern**

Engenharia Elétrica · Ciência da Computação · Inteligência Artificial ·
Sistemas Embarcados · Projeto de Hardware · Pesquisa e Desenvolvimento

[LinkedIn](https://www.linkedin.com/in/yuridubbern) · [GitHub](https://github.com/Yuri-Fernando) · [Lattes](http://lattes.cnpq.br/7151392692642166) · [Linktree](https://linktr.ee/yuri.f.dubbern)

---

## Licença

Sem licença definida no repositório; todos os direitos reservados ao autor.
