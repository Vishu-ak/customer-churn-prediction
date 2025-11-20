# Customer Churn Prediction

![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange?logo=xgboost)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-009688?logo=fastapi&logoColor=white)

A production-quality machine learning pipeline for predicting SaaS customer churn. Built with XGBoost (Optuna-tuned), Random Forest, and a stacking ensemble — serving real-time predictions through a FastAPI REST API.

---

## Problem Statement

Customer churn is one of the most costly problems in SaaS businesses. Identifying at-risk customers **before** they cancel allows customer success teams to intervene proactively, reducing churn rate and improving net revenue retention (NRR).

This project builds a full ML pipeline — from raw customer data through feature engineering, model training, and production serving — that predicts each customer's probability of churning within the next billing cycle.

### Approach

1. **40+ engineered features** covering RFM scoring, engagement patterns, support burden, tenure bucketing, and financial risk signals
2. **XGBoost** with Bayesian hyperparameter tuning (50 Optuna trials) as the primary model
3. **Stacking ensemble** combining XGBoost + Random Forest + Logistic Regression via out-of-fold predictions
4. **SHAP explainability** for model transparency and trust
5. **FastAPI serving** with model versioning, batch predictions, and risk tier classification
6. **PSI-based drift detection** for production monitoring

---

## Model Performance

Results on a held-out test set (15% of 200K synthetic SaaS customer records):

| Model                  | AUC-ROC | PR-AUC | F1    | Precision | Recall |
|------------------------|---------|--------|-------|-----------|--------|
| XGBoost (Optuna)       | 0.9412  | 0.8934 | 0.871 | 0.883     | 0.860  |
| Random Forest          | 0.8921  | 0.8347 | 0.824 | 0.841     | 0.808  |
| Logistic Regression    | 0.8402  | 0.7813 | 0.779 | 0.795     | 0.763  |
| **Stacking Ensemble**  | **0.9503** | **0.9087** | **0.886** | **0.898** | **0.875** |

> _Results are on synthetic data with ~22% churn rate. Real-world performance will vary._

---

## Top Features by SHAP Value

Based on SHAP (SHapley Additive exPlanations) analysis of the ensemble model:

| Rank | Feature                        | Impact                         |
|------|--------------------------------|--------------------------------|
| 1    | `feature_adoption_rate`        | Low adoption → strong churn signal |
| 2    | `rfm_recency_score`            | Days since last login          |
| 3    | `contract_type`                | Month-to-month → 3× higher churn |
| 4    | `engagement_score`             | Composite engagement score     |
| 5    | `days_since_last_login`        | Direct recency signal          |
| 6    | `support_tickets_last_3m`      | Support burden                 |
| 7    | `tenure_months`                | Newer customers churn more     |
| 8    | `nps_score`                    | Sentiment predictor            |
| 9    | `monthly_charges`              | High-value customers retained  |
| 10   | `failed_payments_3m`           | Financial friction signal      |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Training Pipeline                        │
│                                                             │
│  Raw CSV ──▶ DataLoader ──▶ FeatureEngineer ──▶ Preprocessor│
│                                    │                        │
│                     ┌──────────────┼──────────────┐         │
│                     ▼             ▼               ▼         │
│                  XGBoost    RandomForest    LogisticReg      │
│                  (Optuna)                                    │
│                     └──────────────┼──────────────┘         │
│                                    ▼                        │
│                            Stacking Ensemble                │
│                                    │                        │
│                             ModelRegistry                   │
└────────────────────────────────────┼────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    Serving Layer                            │
│                                                             │
│  POST /predict ──▶ FeatureEngineer ──▶ Preprocessor        │
│                           │                                 │
│                    Ensemble Model                           │
│                           │                                 │
│               PredictionResponse + RiskTier                │
└─────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/vishnukumarak2002/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt
```

### 2. Generate synthetic data

```bash
make data
# or:
python scripts/generate_synthetic_data.py --n-samples 200000
```

### 3. Train models

```bash
# Full training pipeline with Optuna (recommended):
make train

# Fast training without Optuna (for development):
make train-fast
```

### 4. Evaluate

```bash
make evaluate
# Reports saved to reports/evaluation_report.html
```

### 5. Start the prediction API

```bash
make serve
# API running at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

---

## API Usage

### Single prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST_001234",
    "features": {
      "tenure_months": 6,
      "monthly_charges": 299.00,
      "total_charges": 1794.00,
      "contract_type": "Month-to-Month",
      "payment_method": "Electronic Check",
      "plan_tier": "Growth",
      "login_frequency_30d": 2,
      "login_frequency_90d": 5,
      "feature_adoption_rate": 0.12,
      "avg_session_duration_min": 4.5,
      "days_since_last_login": 22,
      "support_tickets_last_3m": 4,
      "support_tickets_total": 6,
      "days_since_last_support": 8.0,
      "num_products_used": 1,
      "active_users_count": 2,
      "seats_used": 3,
      "seats_total": 10,
      "overage_charges_3m": 0.0,
      "failed_payments_3m": 1,
      "contract_renewal_days_remaining": 12.0,
      "nps_score": 4.0
    }
  }'
```

**Response:**

```json
{
  "customer_id": "CUST_001234",
  "churn_probability": 0.8341,
  "churn_prediction": true,
  "risk_tier": "critical",
  "model_version": "v1.0.0"
}
```

### Batch prediction

```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"customers": [...]}'
```

### Health check

```bash
curl http://localhost:8000/health
```

### Risk Tiers

| Tier       | Probability Range | Action                              |
|------------|-------------------|-------------------------------------|
| `low`      | < 25%             | No action needed                    |
| `medium`   | 25–50%            | Proactive check-in                  |
| `high`     | 50–75%            | Assign CSM, offer incentive         |
| `critical` | > 75%             | Immediate executive outreach        |

---

## Project Structure

```
customer-churn-prediction/
├── config/
│   └── config.yaml              # All model hyperparams, feature lists, paths
├── data/
│   ├── raw/                     # Input CSV (not committed)
│   └── processed/               # Feature Parquet (not committed)
├── src/
│   ├── data/
│   │   ├── loader.py            # Data loading, schema validation
│   │   ├── preprocessor.py      # Imputation, encoding, scaling
│   │   └── feature_engineering.py  # 40+ RFM, engagement, risk features
│   ├── models/
│   │   ├── trainer.py           # Orchestrates full training pipeline
│   │   ├── xgboost_model.py     # XGBoost + Optuna (50 trials)
│   │   ├── random_forest.py     # Random Forest with CV
│   │   ├── ensemble.py          # Stacking ensemble (OOF meta-features)
│   │   └── explainability.py    # SHAP values and plots
│   ├── evaluation/
│   │   ├── metrics.py           # AUC-ROC, PR-AUC, F1, calibration
│   │   ├── drift_detector.py    # PSI + KS drift detection
│   │   └── reporter.py          # HTML + JSON evaluation reports
│   └── serving/
│       ├── api.py               # FastAPI endpoints
│       ├── schemas.py           # Pydantic request/response models
│       └── model_registry.py    # Versioned model loading
├── scripts/
│   ├── train.py                 # CLI training script
│   ├── evaluate.py              # CLI evaluation script
│   └── generate_synthetic_data.py  # 200K SaaS customer data generator
├── notebooks/
│   └── 01_eda_analysis.py       # EDA plots generator
├── tests/
│   ├── test_features.py         # Feature engineering unit tests
│   ├── test_models.py           # Model training + metrics tests
│   └── test_api.py              # API schema tests
├── docker/
│   ├── Dockerfile               # Multi-stage production image
│   └── docker-compose.yml       # Full stack compose file
├── Makefile                     # Common commands
├── requirements.txt
└── setup.cfg
```

---

## Tech Stack

| Component              | Technology                                              |
|------------------------|---------------------------------------------------------|
| Gradient Boosting      | XGBoost 2.0 with GPU support                           |
| Hyperparameter Tuning  | Optuna 3.5 (Bayesian, TPE sampler, median pruning)     |
| Ensemble               | Scikit-learn stacking with OOF predictions             |
| Explainability         | SHAP TreeExplainer                                     |
| Feature Engineering    | Pandas + NumPy (40+ features)                          |
| Drift Detection        | PSI + Kolmogorov-Smirnov test                          |
| API Framework          | FastAPI + Uvicorn                                      |
| Validation             | Pydantic v2                                            |
| Testing                | Pytest + pytest-cov                                    |
| Containerisation       | Docker (multi-stage) + Docker Compose                  |
| Code Quality           | Ruff, Black, isort, mypy                               |

---

## Docker

### Build and run

```bash
# Build image
make docker-build

# Start API
make docker-serve

# Full stack (API + training)
make docker-compose-up
```

### Run training in Docker

```bash
docker compose -f docker/docker-compose.yml run --rm trainer
```

---

## Development

### Run tests

```bash
make test                  # Full suite
make test-fast             # Exclude slow tests
make test-coverage         # With HTML coverage report
```

### Code quality

```bash
make lint                  # ruff linter
make format                # black + isort
```

### All Makefile targets

```bash
make help
```

---

## Configuration

All model hyperparameters, feature lists, and file paths are centralised in `config/config.yaml`. Key sections:

```yaml
xgboost:
  optuna_trials: 50         # Increase for better tuning
  cv_folds: 5

drift:
  psi_threshold_warning: 0.1
  psi_threshold_critical: 0.2
  features_to_monitor: [monthly_charges, tenure_months, ...]

serving:
  port: 8000
  workers: 4
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## Author

**Vishnu Kumar A.K.** — [vishnukumarak2002@gmail.com](mailto:vishnukumarak2002@gmail.com)
