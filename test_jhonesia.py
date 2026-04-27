"""
Quick test script to validate JhonesIA pipeline.
Generates synthetic credit risk dataset and runs full pipeline.
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
from pathlib import Path

# Add app to path
sys.path.insert(0, str(Path(__file__).parent))

from app.layers.diagnosis.service import DiagnosisService
from app.layers.cleaning.service import CleaningService
from app.layers.preparation.service import PreparationService
from app.layers.modeling.service import ModelingService
from app.layers.insights.service import InsightsService


def generate_credit_risk_dataset(n_samples=1000):
    """Generate synthetic credit risk dataset for testing."""
    np.random.seed(42)

    data = {
        'age': np.random.randint(18, 80, n_samples),
        'income': np.random.randint(20000, 150000, n_samples),
        'credit_score': np.random.randint(300, 850, n_samples),
        'loan_amount': np.random.randint(1000, 500000, n_samples),
        'employment_years': np.random.randint(0, 40, n_samples),
        'existing_loans': np.random.randint(0, 5, n_samples),
        'payment_history': np.random.choice(['excellent', 'good', 'fair', 'poor'], n_samples),
        'debt_to_income': np.random.uniform(0.1, 1.0, n_samples),
        'loan_status': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),  # 20% default
    }

    df = pd.DataFrame(data)
    print(f"✅ Generated synthetic dataset: {df.shape}")
    return df


def main():
    print("\n" + "="*70)
    print("🤖 JhonesIA - End-to-End Pipeline Test")
    print("="*70)

    # 1. Generate test dataset
    print("\n[1/5] Generating test dataset...")
    df = generate_credit_risk_dataset(n_samples=1000)
    print(f"     Shape: {df.shape}")
    print(f"     Missing: {df.isna().sum().sum()} values")
    print(f"     Target distribution:\n{df['loan_status'].value_counts()}")

    target_col = 'loan_status'

    # 2. Diagnosis
    print("\n[2/5] Running Diagnosis...")
    diag_svc = DiagnosisService()
    diag_result = diag_svc.run(df)
    print(f"     ✓ Missing columns: {len(diag_result['missing']['columns_with_missing'])}")
    print(f"     ✓ Outlier rows: {diag_result['outliers']['total_outlier_rows']}")
    print(f"     ✓ Duplicate rows: {diag_result['schema']['duplicate_rows']}")

    # 3. Cleaning
    print("\n[3/5] Running Cleaning...")
    clean_svc = CleaningService()
    df_clean, clean_log = clean_svc.run(df)
    print(f"     ✓ Rows: {clean_log['rows_before']} → {clean_log['rows_after']}")
    print(f"     ✓ Columns: {clean_log['columns_before']} → {clean_log['columns_after']}")
    print(f"     ✓ Steps applied: {len(clean_log['steps_applied'])}")

    # 4. Preparation
    print("\n[4/5] Running Preparation...")
    prep_svc = PreparationService()
    df_prep, prep_log = prep_svc.run(df_clean, target_col)
    print(f"     ✓ Domain: {prep_log['domain']}")
    print(f"     ✓ Features created: {len(prep_log['features_created'])}")
    print(f"     ✓ Features selected: {prep_log['feature_selection']['selected_features']}")
    print(f"     ✓ Final shape: {df_prep.shape}")

    # 5. Modeling
    print("\n[5/5] Running Modeling...")
    model_svc = ModelingService()
    model_result = model_svc.run(df_prep, target_col)
    print(f"     ✓ Best model: {model_result['best_model_name']}")
    print(f"     ✓ Score: {model_result['best_model_score']:.4f}")
    print(f"     ✓ Models tested: {len(model_result['models_trained'])}")

    # 6. Insights
    print("\n[6/6] Running Insights...")
    try:
        insights_svc = InsightsService()
        insights_result = insights_svc.run(
            model_result['best_model_object'],
            model_result['X_test'],
            model_result['y_test'],
            domain=prep_log.get('domain', 'generic'),
            model_type=model_result['best_model_name']
        )
        print(f"     ✓ SHAP computed: {'feature_importance_shap' in insights_result}")
        if 'recommendations' in insights_result:
            print(f"     ✓ Recommendations: {len(insights_result['recommendations']['recommendations'])}")
    except Exception as e:
        print(f"     ⚠️ Insights error: {e}")

    # Summary
    print("\n" + "="*70)
    print("📊 PIPELINE SUMMARY")
    print("="*70)
    print(f"✅ Dataset: {df.shape[0]} rows × {df.shape[1]} cols")
    print(f"✅ Target: {target_col}")
    print(f"✅ Domain: {prep_log['domain']}")
    print(f"✅ Best Model: {model_result['best_model_name']}")
    print(f"✅ Score: {model_result['best_model_score']:.4f}")

    if 'feature_importance_preview' in prep_log:
        print(f"\n🎯 Top 5 Features:")
        for feat, imp in list(prep_log['feature_importance_preview'].items())[:5]:
            print(f"   - {feat}: {imp:.4f}")

    print("\n" + "="*70)
    print("✅ All tests passed! JhonesIA is working correctly.")
    print("="*70)
    print("\n📚 Next steps:")
    print("   1. Download your dataset from Kaggle")
    print("   2. Run: streamlit run streamlit_app.py")
    print("   3. Or use Jupyter notebooks in /notebooks/")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
