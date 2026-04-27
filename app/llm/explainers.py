"""LLM-based explainers for data analysis results."""

from anthropic import Anthropic
from app.config import get_settings
from typing import Dict, Any
from app.utils.logger import get_logger

logger = get_logger(__name__)

client = Anthropic()


class DataExplainer:
    """Explains data analysis results using Claude API."""

    def __init__(self):
        """Initialize with API key from settings."""
        settings = get_settings()
        self.api_key = settings.anthropic_api_key
        self.model = settings.llm_model

    def _call_claude(self, prompt: str) -> str:
        """Call Claude API with prompt."""
        try:
            message = client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            return message.content[0].text
        except Exception as e:
            logger.warning(f"Claude API error: {e}")
            return f"Explanation unavailable: {e}"

    def explain_diagnosis(self, diagnosis_result: Dict[str, Any]) -> str:
        """Explain diagnosis results in natural language."""
        missing = diagnosis_result["missing"]
        outliers = diagnosis_result["outliers"]
        schema = diagnosis_result["schema"]

        prompt = f"""
        Analise os problemas encontrados em um dataset e explique em linguagem clara e prática:

        Dados ausentes:
        - Colunas com missing: {len(missing['columns_with_missing'])}
        - Total de células vazias: {missing['total_missing_cells']}
        - Percentual total: {missing['total_missing_percentage']}%
        - Severidade: {missing['severity']}

        Outliers:
        - Total de linhas com outliers: {outliers['total_outlier_rows']}
        - Percentual: {outliers['outlier_percentage']}%
        - Severidade: {outliers['severity']}

        Schema:
        - Total de linhas: {schema['shape']['rows']}
        - Total de colunas: {schema['shape']['columns']}
        - Linhas duplicadas: {schema['duplicate_rows']}
        - Colunas numéricas: {len(schema['numeric_columns'])}
        - Colunas categóricas: {len(schema['categorical_columns'])}

        Resuma em 1-2 frases práticas o que foi encontrado e o impacto esperado.
        """
        return self._call_claude(prompt)

    def explain_cleaning(self, clean_log: Dict[str, Any]) -> str:
        """Explain cleaning operations."""
        prompt = f"""
        Explique em linguagem simples os passos de limpeza aplicados a um dataset:

        Passos aplicados:
        {', '.join(clean_log.get('steps_applied', []))}

        Resultado:
        - Linhas: {clean_log['rows_before']} → {clean_log['rows_after']}
        - Colunas: {clean_log['columns_before']} → {clean_log['columns_after']}

        Resuma em 1-2 frases o que foi feito e por quê.
        """
        return self._call_claude(prompt)

    def explain_preparation(self, prep_log: Dict[str, Any]) -> str:
        """Explain feature engineering decisions."""
        prompt = f"""
        Explique em linguagem simples o que foi feito na preparação dos dados:

        Domínio detectado: {prep_log.get('domain', 'genérico')}
        Features criadas: {len(prep_log.get('features_created', []))}
        Features selecionadas: {prep_log.get('feature_selection', {}).get('selected_features', 0)}

        Top 3 features mais importantes:
        {list(prep_log.get('feature_importance_preview', {}).keys())[:3]}

        Resuma em 1-2 frases o contexto do domain, quantas features foram criadas e qual é a importância relativa delas.
        """
        return self._call_claude(prompt)

    def explain_modeling(self, model_result: Dict[str, Any]) -> str:
        """Explain model selection and performance."""
        prompt = f"""
        Explique a seleção de modelo de forma clara:

        Melhor modelo: {model_result['best_model_name']}
        Score: {model_result['best_model_score']:.4f}
        Modelos testados: {', '.join(model_result.get('models_trained', []))}

        Tipo de problema: {model_result.get('target_type', 'desconhecido')}

        Resuma em 1-2 frases por que este modelo foi selecionado e qual é sua performance esperada.
        """
        return self._call_claude(prompt)

    def explain_insights(self, insights_result: Dict[str, Any]) -> str:
        """Explain key insights and recommendations."""
        recommendations = insights_result.get("recommendations", {})
        rec_list = recommendations.get("recommendations", [])[:3]

        prompt = f"""
        Resuma os insights principais de uma análise de modelo ML:

        Domínio: {insights_result.get('domain', 'genérico')}
        Modelo: {insights_result.get('model_type', 'desconhecido')}

        Top 3 recomendações:
        {chr(10).join([f'- {r}' for r in rec_list])}

        Crie um parágrafo de 2-3 frases comunicando o insight principal e a ação recomendada para negócio.
        """
        return self._call_claude(prompt)
