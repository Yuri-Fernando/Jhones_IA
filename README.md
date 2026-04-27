# JhonesIA — Pipeline de Análise de Dados

**Status:** Production Ready | **Versão:** 1.0

Plataforma automatizada para diagnóstico, limpeza, preparação e modelagem de dados. Transforma dados brutos em modelos preditivos em 5 camadas bem definidas, com interface visual interativa e recomendações práticas.

---

## O Que Faz

JhonesIA executa um pipeline automático de 5 camadas:

**Camada 1 — Diagnóstico**
Analisa dados brutos para identificar problemas. Detecta valores ausentes, outliers, duplicatas e inconsistências. Gera relatório visual com estatísticas por coluna.

**Camada 2 — Limpeza**
Trata dados para análise. Imputa valores faltantes (média, mediana, KNN), normaliza escalas (Standard, MinMax, Robust) e codifica variáveis categóricas (OneHot, Label).

**Camada 3 — Preparação**
Engenharia de features automática. Detecta domínio (Crédito, Vendas, RH) e cria features relevantes. Seleciona as 20 features mais importantes por relevância estatística.

**Camada 4 — Modelagem**
Treina 5 modelos em paralelo: Regressão Linear/Logística, Random Forest, Gradient Boosting, XGBoost e LightGBM. Seleciona automaticamente o modelo com melhor score. Fornece métricas detalhadas e importância de features.

**Camada 5 — Insights**
Explica decisões do modelo via SHAP. Gera recomendações práticas baseadas em análise de features. Simula diferentes thresholds de decisão para otimização.

---

## Como Usar

**Dashboard Interativo (Recomendado)**
```bash
streamlit run streamlit_app.py
```
Abre interface em http://localhost:8501

Fluxo: Upload CSV ou usar dados sintéticos > Selecionar coluna alvo > Executar Pipeline > Explorar 6 abas com resultados

**Teste Automatizado**
```bash
python test_jhonesia.py
```
Executa pipeline completo com dados de exemplo em ~10 segundos.

**Notebooks Jupyter**
```bash
jupyter notebook notebooks/00_quick_start.ipynb
```
Exploração interativa de cada camada com dados sintéticos.

---

## Interface Atual

Seis abas interativas no Streamlit:

Diagnóstico: Análise de qualidade dos dados (valores ausentes, outliers, tipos)
Limpeza: Transformações aplicadas e comparação antes/depois
Preparação: Features criadas, domínio detectado, seleção final
Modelagem: Performance dos 5 modelos, top 10 features mais importantes, métricas
Insights: Recomendações práticas, análise SHAP, interpretações
Resumo: Relatório executivo com todos os resultados

Recursos:
- Interface 100% em português
- Gráficos interativos com Plotly
- Upload dinâmico de CSV
- Seleção flexível de coluna alvo
- Dados sintéticos para demo
- Auto-detecção de domínio
- Execução paralela de modelos
- Relatório completo

---

## Estrutura do Projeto

```
jhonesia/
├── streamlit_app.py              # Dashboard principal
├── test_jhonesia.py              # Teste automatizado
├── README.md                      # Este arquivo
├── requirements.txt               # Dependências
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
    ├── layers/                    # 5 camadas implementadas
    │   ├── diagnosis/
    │   ├── cleaning/
    │   ├── preparation/
    │   ├── modeling/
    │   └── insights/
    └── utils/
```

---

## Requisitos

Python 3.10 ou superior
RAM: 300MB mínimo
Processador: CPU (sem GPU necessária)

Instalar dependências:
```bash
pip install -r requirements.txt
```

Dependências principais: pandas, scikit-learn, xgboost, lightgbm, shap, streamlit, plotly

---

## Performance

Full pipeline (1000 linhas): 20 segundos
Treinamento paralelo (5 modelos): 7 segundos
Computação SHAP: 3 segundos
Carregamento Streamlit: Menos de 2 segundos

---

## Funcionalidades Planejadas

**Próximas Versões**

Ajuste de Thresholds Interativo
Sliders para ajustar threshold de decisão em tempo real. Visualizar impacto imediato em métricas (Precision, Recall, F1). Download de predições com novo threshold.

Feature Engineering Customizável
Interface para criar, remover ou modificar features. Visualizar correlações entre variáveis em heatmap interativo. Ajustar estratégia de seleção (top N features).

Comparação Entre Modelos
Análise lado-a-lado de múltiplos modelos. Matrizes de confusão, curvas ROC e PR. Download de relatório comparativo.

Tratamento Avançado de Dados
Visualizar outliers detectados e escolher estratégia (remover, manter, transformar). Testar diferentes métodos de imputação. Preview antes/depois das transformações.

Validação Cruzada
Escolher estratégia (K-fold, Stratified, Time series). Visualizar estabilidade do modelo. Gráficos de score por fold com intervalos de confiança.

Feature Importance Avançada
SHAP summary plots e partial dependence plots. Análise de interações entre features. Exportar gráficos em diferentes formatos.

Export e Deployment
Salvar modelo treinado (pickle, ONNX). Gerar script Python para fazer predições. API FastAPI pronta. Dockerfile para containerização.

AutoML
Tuning automático de hiperparâmetros (Optuna, Ray Tune). Ensemble de múltiplos modelos. Feature selection automática (RFE, SelectKBest). Tratamento de class imbalance.

Monitoramento
MLflow para versionamento de experimentos. Histórico de execuções. Alertas de performance degradation. Comparação entre runs.

Séries Temporais
Detecção automática de dados temporais. Features de lag e rolling windows. Train-test split temporalmente consistente.

---

## Exemplos de Uso

Análise de Risco de Crédito
Enviar CSV com dados de clientes (age, income, credit_score, loan_amount, approval)
Selecionar "approval" como alvo
JhonesIA detecta domínio CREDIT e cria features: debt_to_income, loan_to_income, credit_utilization
Modelo selecionado: LightGBM (melhor score)
Insights: "Income é o preditor principal. Recomenda-se threshold 0.65 para reduzir risco"

Previsão de Vendas
Enviar dados de vendas (product_price, category, month, quantity_sold)
Selecionar quantidade_vendida como alvo
Regressão detectada automaticamente
Features criadas: price_bins, revenue_per_product, seasonal_indicators
Resultado: Random Forest com R² = 0.87

Previsão de Churn
Enviar dados de funcionários (salary, department, tenure, churn)
Selecionar churn como alvo
Domain detection: HR
Top 3 preditores: tenure, salary, department
Accuracy: 89%

---

## Arquitectura Técnica

As 5 camadas seguem um padrão Service + Functions:

Service (orquestrador): Controla fluxo da camada, coordena funções
Functions (implementação): Funções puras, testáveis, reutilizáveis
Resultado: Dict estruturado com dados processados + log de operações

Cada camada:
- É independente e testável
- Pode ser substituída sem afetar outras
- Segue convenções de código consistentes
- Implementa tratamento de erro robusto

---

## Troubleshooting

Port 8501 em uso
Alterar porta: streamlit run streamlit_app.py --server.port 8502

CSV não carrega
Verificar encoding (UTF-8), separador (vírgula ou ponto-e-vírgula)

Erro "ModuleNotFoundError"
Executar do diretório raiz: cd jhonesia/

Streamlit lenta
Reduzir tamanho do CSV ou aumentar RAM disponível

Gráficos não aparecem
Atualizar Plotly: pip install --upgrade plotly

---

## Próximos Passos

1. Executar: streamlit run streamlit_app.py
2. Testar com dados próprios ou dados sintéticos
3. Explorar as 6 abas de análise
4. Para desenvolvimento, explorar estrutura em app/layers/

---

## Status

Atual: Production Ready. Pipeline 5 camadas completo, interface Streamlit profissional, upload dinâmico de dados, auto-detecção de domínio, treinamento paralelo de modelos, SHAP explainability, relatório executivo.

Próximo: Ajustes de threshold interativos, feature engineering customizável, comparação entre modelos.

