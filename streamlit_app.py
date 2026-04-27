"""JhonesIA - Interface Streamlit com Análise Completa em Português"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime

st.set_page_config(page_title="JhonesIA", layout="wide", initial_sidebar_state="expanded")

# Estilos
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .header-title {
        color: #667eea;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Header
col1, col2 = st.columns([4, 1])
with col1:
    st.markdown("# JhonesIA — Pipeline de Ciência de Dados")
    st.markdown("**5 Camadas:** Diagnóstico → Limpeza → Preparação → Modelagem → Insights")
with col2:
    st.markdown(f"📅 {datetime.now().strftime('%d/%m/%Y %H:%M')}")

st.markdown("---")

# Sidebar
st.sidebar.header("⚙️ Configuração")
use_synthetic = st.sidebar.checkbox("Usar dados sintéticos (demo)", value=True)
uploaded_file = st.sidebar.file_uploader("Ou enviar CSV", type=["csv"])

# Load data
df = None
target_col = None

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    target_col = st.sidebar.selectbox("Coluna alvo:", df.columns.tolist())
    st.sidebar.success(f"✓ CSV carregado: {df.shape[0]} linhas × {df.shape[1]} colunas")
elif use_synthetic:
    st.sidebar.info("Gerando dados sintéticos de exemplo...")
    np.random.seed(42)
    df = pd.DataFrame({
        'age': np.random.randint(18, 80, 500),
        'income': np.random.randint(20000, 150000, 500),
        'credit_score': np.random.randint(300, 850, 500),
        'loan_amount': np.random.randint(1000, 500000, 500),
        'employment_years': np.random.randint(0, 40, 500),
        'existing_loans': np.random.randint(0, 5, 500),
        'payment_history': np.random.choice(['excellent', 'good', 'fair', 'poor'], 500),
        'debt_to_income': np.random.uniform(0.1, 1.0, 500),
        'loan_status': np.random.choice([0, 1], 500, p=[0.8, 0.2]),
    })
    # Permitir escolher target mesmo com dados sintéticos
    target_col = st.sidebar.selectbox(
        "Coluna alvo:",
        df.columns.tolist(),
        index=df.columns.tolist().index('loan_status')
    )
    st.sidebar.success(f"✓ Dados gerados: {df.shape[0]} linhas × {df.shape[1]} colunas")

# Run pipeline
if df is not None:
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Dataset:** {df.shape[0]} linhas × {df.shape[1]} colunas")
    st.sidebar.markdown(f"**Alvo:** {target_col}")

    if st.sidebar.button("▶️ Executar Pipeline Completo", use_container_width=True):
        st.markdown("---")

        # Progress container
        progress_placeholder = st.empty()
        results = {}

        # 1. DIAGNOSIS
        with st.spinner("1/5 Diagnosticando dados..."):
            from app.layers.diagnosis.service import DiagnosisService
            diag = DiagnosisService().run(df)
            results['diagnosis'] = diag
            progress_placeholder.success("✓ Diagnóstico Completo")

        # 2. CLEANING
        with st.spinner("2/5 Limpando dados..."):
            from app.layers.cleaning.service import CleaningService
            df_clean, clean_log = CleaningService().run(df)
            results['cleaning'] = (df_clean, clean_log)
            progress_placeholder.success("✓ Limpeza Completa")

        # 3. PREPARATION
        with st.spinner("3/5 Preparando features..."):
            from app.layers.preparation.service import PreparationService
            df_prep, prep_log = PreparationService().run(df_clean, target_col)
            results['preparation'] = (df_prep, prep_log)
            progress_placeholder.success("✓ Preparação Completa")

        # 4. MODELING
        with st.spinner("4/5 Treinando modelos..."):
            from app.layers.modeling.service import ModelingService
            model_result = ModelingService().run(df_prep, target_col)
            results['modeling'] = model_result
            progress_placeholder.success("✓ Modelagem Completa")

        # 5. INSIGHTS
        with st.spinner("5/5 Gerando insights..."):
            from app.layers.insights.service import InsightsService
            insights = InsightsService().run(
                model_result['best_model_object'],
                model_result['X_test'],
                model_result['y_test'],
                domain=prep_log.get('domain', 'generic'),
                model_type=model_result['best_model_name']
            )
            results['insights'] = insights
            progress_placeholder.success("✓ Insights Completos")

        progress_placeholder.empty()
        st.success("🎉 Pipeline executado com sucesso!")
        st.markdown("---")

        # TABS
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "📊 Diagnóstico",
            "🧹 Limpeza",
            "🔧 Preparação",
            "🤖 Modelagem",
            "💡 Insights",
            "📋 Resumo"
        ])

        # TAB 1: DIAGNOSIS
        with tab1:
            st.header("Diagnóstico dos Dados")

            diag = results['diagnosis']
            missing = diag['missing']
            outliers = diag['outliers']
            schema = diag['schema']

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Linhas", df.shape[0])
            with col2:
                st.metric("Colunas", df.shape[1])
            with col3:
                st.metric("Valores Ausentes", missing.get('total_missing_cells', 0))
            with col4:
                st.metric("Outliers", outliers.get('total_outlier_rows', 0))

            st.markdown("### Detalhes por Coluna")

            # Missing data
            missing_cols = missing.get('missing_by_column', {})
            if missing_cols:
                fig_missing = px.bar(
                    x=list(missing_cols.keys()),
                    y=list(missing_cols.values()),
                    title="Valores Ausentes por Coluna",
                    labels={"x": "Coluna", "y": "Quantidade"}
                )
                st.plotly_chart(fig_missing, use_container_width=True)

            # Data types
            st.markdown("### Tipos de Dados Detectados")
            data_types = df.dtypes.astype(str)
            col1, col2 = st.columns(2)
            with col1:
                st.dataframe(pd.DataFrame({
                    "Coluna": data_types.index,
                    "Tipo": data_types.values
                }))

        # TAB 2: CLEANING
        with tab2:
            st.header("Limpeza e Tratamento de Dados")

            df_clean, clean_log = results['cleaning']

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Linhas Antes", clean_log['rows_before'])
            with col2:
                st.metric("Linhas Depois", clean_log['rows_after'])
            with col3:
                st.metric("Passos Aplicados", len(clean_log.get('steps', [])))

            st.markdown("### Transformações Realizadas")
            steps = clean_log.get('steps', [])
            for i, step in enumerate(steps, 1):
                st.write(f"{i}. {step}")

            st.markdown("### Comparação de Dados")
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Antes da Limpeza")
                st.write(df.head(3))
            with col2:
                st.subheader("Depois da Limpeza")
                st.write(df_clean.head(3))

        # TAB 3: PREPARATION
        with tab3:
            st.header("Preparação e Engenharia de Features")

            df_prep, prep_log = results['preparation']

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Domínio Detectado", prep_log['domain'].upper())
            with col2:
                st.metric("Features Criadas", len(prep_log.get('features_created', [])))
            with col3:
                st.metric("Features Selecionadas", prep_log['feature_selection']['selected_features'])

            st.markdown("### Features Criadas")
            features_created = prep_log.get('features_created', [])
            if features_created:
                for feat in features_created:
                    st.write(f"• {feat}")

            st.markdown("### Shape Final")
            st.write(f"**{df_prep.shape[0]} linhas × {df_prep.shape[1]} colunas**")

            st.markdown("### Amostra dos Dados Preparados")
            st.dataframe(df_prep.head(5))

        # TAB 4: MODELING
        with tab4:
            st.header("Treinamento de Modelos")

            model_result = results['modeling']

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Melhor Modelo", model_result['best_model_name'])
            with col2:
                st.metric("Score", f"{model_result['best_model_score']:.4f}")
            with col3:
                st.metric("Modelos Testados", len(model_result.get('model_scores', {})))

            st.markdown("### Performance dos Modelos")

            model_scores = model_result.get('model_scores', {})
            if model_scores:
                fig_models = px.bar(
                    x=list(model_scores.keys()),
                    y=list(model_scores.values()),
                    title="Score de Cada Modelo",
                    labels={"x": "Modelo", "y": "Score"},
                    color=list(model_scores.values()),
                    color_continuous_scale="Viridis"
                )
                st.plotly_chart(fig_models, use_container_width=True)

            st.markdown("### Importância das Features")
            feature_importance = model_result.get('feature_importance', {})
            if feature_importance:
                fig_importance = px.bar(
                    x=list(feature_importance.values())[:10],
                    y=list(feature_importance.keys())[:10],
                    orientation='h',
                    title="Top 10 Features Mais Importantes",
                    labels={"x": "Importância", "y": "Feature"}
                )
                st.plotly_chart(fig_importance, use_container_width=True)

            st.markdown("### Métricas Detalhadas")
            metrics = model_result.get('metrics', {})
            if metrics:
                # Converter métricas em DataFrame simples
                metrics_df = pd.DataFrame([metrics]).T
                st.dataframe(metrics_df, use_container_width=True)

        # TAB 5: INSIGHTS
        with tab5:
            st.header("Insights e Recomendações")

            insights = results['insights']
            recs = insights.get('recommendations', {}).get('recommendations', [])

            st.metric("Recomendações Geradas", len(recs))

            st.markdown("### Recomendações Práticas")
            for i, rec in enumerate(recs[:5], 1):
                st.info(f"**{i}.** {rec}")

            st.markdown("### Análise SHAP")
            if 'feature_importance_shap' in insights:
                st.write("✓ Explainability baseada em SHAP calculada")
                st.write("Valores SHAP mostram o impacto de cada feature nas predições individuais")

        # TAB 6: RESUMO EXECUTIVO
        with tab6:
            st.header("Relatório Executivo")

            st.markdown(f"""
            ### Sumário da Execução

            **Data:** {datetime.now().strftime('%d de %B de %Y às %H:%M')}

            **Dataset:** {df.shape[0]} linhas × {df.shape[1]} colunas

            **Coluna Alvo:** {target_col}

            ### Resultados por Etapa

            **1. Diagnóstico**
            - Valores ausentes: {missing.get('total_missing_cells', 0)}
            - Outliers detectados: {outliers.get('total_outlier_rows', 0)}
            - Duplicatas: {schema.get('duplicate_rows', 0)}

            **2. Limpeza**
            - Linhas preservadas: {clean_log['rows_after']}/{clean_log['rows_before']}
            - Transformações: {len(clean_log.get('steps', []))}

            **3. Preparação**
            - Domínio identificado: {prep_log['domain'].upper()}
            - Features selecionadas: {prep_log['feature_selection']['selected_features']}

            **4. Modelagem**
            - Melhor modelo: {model_result['best_model_name']}
            - Score atingido: {model_result['best_model_score']:.4f}

            **5. Insights**
            - Recomendações geradas: {len(recs)}

            ### Próximos Passos

            1. Validar recomendações com especialistas de domínio
            2. Testar modelo em dados de produção
            3. Monitorar performance ao longo do tempo
            4. Ajustar thresholds conforme necessário
            """)

            st.markdown("---")
            st.markdown("*JhonesIA v1.0 — Pipeline Completo de Ciência de Dados*")

else:
    st.warning("⚠️ Envie um CSV ou habilite dados sintéticos para começar")
