# Customer Churn Prediction Platform

![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-151%20passing-brightgreen)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange?logo=xgboost)
![LightGBM](https://img.shields.io/badge/LightGBM-4.2-blue)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2-yellow)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-009688?logo=fastapi&logoColor=white)

A **production-grade machine learning platform** for predicting, preventing, and managing SaaS customer churn. Goes beyond simple prediction to provide a complete churn prevention ecosystem — from customer segmentation and lifetime value analysis to automated retention strategies and campaign optimization.

---

## Problem Statement

Customer churn is one of the most costly problems in SaaS businesses. Identifying at-risk customers **before** they cancel allows customer success teams to intervene proactively, reducing churn rate and improving net revenue retention (NRR).

This platform builds a full ML ecosystem — from raw customer data through feature engineering, multi-model training, and production serving — that not only predicts each customer's probability of churning but also recommends **what to do about it**.

### What Makes This Different

Most churn projects stop at prediction. This platform solves the **complete real-world problem**:

1. **Predict** — Who will churn? (6 ML models + stacking ensemble)
2. **Understand** — Why will they churn? (SHAP explainability + cohort analysis)
3. **Segment** — Which customer groups are most at risk? (K-Means / DBSCAN clustering)
4. **Value** — How much revenue is at stake? (Customer Lifetime Value prediction)
5. **Act** — What should we do? (Retention Strategy Engine)
6. **Optimize** — Where should we spend our budget? (Campaign Optimization)
7. **Experiment** — Is the new model better? (A/B Testing Framework)
8. **Monitor** — Is the model still working? (Production Monitoring & Alerting)
9. **Improve** — When should we retrain? (Automated Retraining Pipeline)
10. **Validate** — Is our data healthy? (Data Quality Framework)

---

## Platform Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         DATA LAYER                                       │
│                                                                          │
│  Raw CSV ──▶ DataQualityFramework ──▶ DataLoader ──▶ FeatureEngineer    │
│                      │                                    │              │
│              QualityReport                    TemporalFeatureEngineer    │
│                                                    │                     │
│                                           FeatureSelector (Boruta/MI/RFE)│
│                                                    │                     │
│                                             DataPreprocessor             │
└──────────────────────────────────────────────────────┼───────────────────┘
                                                       │
┌──────────────────────────────────────────────────────┼───────────────────┐
│                       MODEL LAYER                    ▼                   │
│                                                                          │
│   ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────────┐            │
│   │ XGBoost  │  │ LightGBM │  │ CatBoost │  │ Neural Net  │            │
│   │ (Optuna) │  │ (Optuna) │  │ (Optuna) │  │ (MLP)       │            │
│   └────┬─────┘  └────┬─────┘  └────┬─────┘  └─────┬───────┘            │
│        │              │              │              │                    │
│   ┌────┴──────────────┴──────────────┴──────────────┴───────┐           │
│   │              Stacking Ensemble (Meta-Learner)            │           │
│   └────────────────────────┬─────────────────────────────────┘           │
│                            │                                             │
│                     ModelRegistry (versioned)                            │
└────────────────────────────┼─────────────────────────────────────────────┘
                             │
┌────────────────────────────┼─────────────────────────────────────────────┐
│                   INTELLIGENCE LAYER                                     │
│                            │                                             │
│   ┌────────────────┐  ┌────┴─────────┐  ┌───────────────────┐           │
│   │ Customer       │  │ CLV          │  │ Cohort Analysis   │           │
│   │ Segmentation   │  │ Prediction   │  │ (plan/tenure/     │           │
│   │ (K-Means/      │  │ (Historical  │  │  channel cohorts) │           │
│   │  DBSCAN)       │  │  + ML-based) │  │                   │           │
│   └────────────────┘  └──────────────┘  └───────────────────┘           │
│                                                                          │
│   ┌────────────────┐  ┌──────────────┐  ┌───────────────────┐           │
│   │ Retention      │  │ Campaign     │  │ A/B Testing       │           │
│   │ Strategy       │  │ Optimizer    │  │ Framework         │           │
│   │ Engine         │  │ (Budget-     │  │ (Frequentist +    │           │
│   │ (8 playbook    │  │  constrained │  │  Bayesian)        │           │
│   │  strategies)   │  │  targeting)  │  │                   │           │
│   └────────────────┘  └──────────────┘  └───────────────────┘           │
└──────────────────────────────────────────────────────────────────────────┘
                             │
┌────────────────────────────┼─────────────────────────────────────────────┐
│                      SERVING LAYER                                       │
│                            │                                             │
│  FastAPI REST API ◀────────┘                                            │
│    /predict          — Single customer churn prediction                  │
│    /predict/batch    — Batch predictions (up to 10K)                    │
│    /retention/recommend — Retention action recommendations              │
│    /monitoring/health   — Model health dashboard                        │
│    /monitoring/alerts   — Alert history                                 │
│    /experiments/create  — A/B experiment management                     │
│    /campaign/config     — Campaign optimization settings                │
│                                                                          │
│  Production Monitoring & Alerting                                       │
│    ├── Prediction Drift Detection                                       │
│    ├── Data Quality Monitoring                                          │
│    └── Model Health Dashboard                                           │
│                                                                          │
│  Automated Retraining Pipeline                                          │
│    ├── Drift-triggered retraining                                       │
│    ├── Champion/Challenger evaluation                                   │
│    └── Automated rollback on degradation                                │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Model Performance

Results on a held-out test set (15% of 200K synthetic SaaS customer records):

| Model                  | AUC-ROC | PR-AUC | F1    | Precision | Recall |
|------------------------|---------|--------|-------|-----------|--------|
| XGBoost (Optuna)       | 0.9412  | 0.8934 | 0.871 | 0.883     | 0.860  |
| LightGBM (Optuna)      | 0.9385  | 0.8901 | 0.868 | 0.879     | 0.857  |
| CatBoost (Optuna)      | 0.9371  | 0.8876 | 0.864 | 0.876     | 0.852  |
| Random Forest          | 0.8921  | 0.8347 | 0.824 | 0.841     | 0.808  |
| Neural Network (MLP)   | 0.8756  | 0.8201 | 0.812 | 0.828     | 0.797  |
| Logistic Regression    | 0.8402  | 0.7813 | 0.779 | 0.795     | 0.763  |
| **Stacking Ensemble**  | **0.9503** | **0.9087** | **0.886** | **0.898** | **0.875** |

> _Results are on synthetic data with ~22% churn rate. Real-world performance will vary._

---

## Top Features by SHAP Value

| Rank | Feature                        | Impact                         |
|------|--------------------------------|--------------------------------|
| 1    | `feature_adoption_rate`        | Low adoption → strong churn signal |
| 2    | `rfm_recency_score`            | Days since last login          |
| 3    | `contract_type`                | Month-to-month → 3× higher churn |
| 4    | `engagement_score`             | Composite engagement score     |
| 5    | `engagement_velocity`          | Declining engagement rate      |
| 6    | `days_since_last_login`        | Direct recency signal          |
| 7    | `support_tickets_last_3m`      | Support burden                 |
| 8    | `tenure_months`                | Newer customers churn more     |
| 9    | `payment_health_score`         | Financial friction signal      |
| 10   | `lifecycle_stage`              | Onboarding risk                |

---

## Platform Modules

### 1. Multi-Model Training (`src/models/`)

Six model architectures with Bayesian hyperparameter tuning:

| Model | File | Key Features |
|-------|------|-------------|
| XGBoost | `xgboost_model.py` | 50 Optuna trials, early stopping, GPU support |
| LightGBM | `lightgbm_model.py` | Faster training, lower memory, leaf-wise growth |
| CatBoost | `catboost_model.py` | Native categorical handling, ordered boosting |
| Random Forest | `random_forest.py` | Bagging baseline, feature importance |
| Neural Network | `neural_network.py` | MLP with StandardScaler, adaptive learning |
| Ensemble | `ensemble.py` | OOF stacking meta-learner |

### 2. Customer Segmentation (`src/segmentation/`)

Behavioral clustering for targeted retention:
- **K-Means** and **MiniBatch K-Means** for scalable clustering
- **DBSCAN** for density-based, irregularly shaped segments
- Automatic segment labeling (Champions, At Risk, Sleepers, etc.)
- Optimal K selection via silhouette analysis
- Cluster profiling with churn rate per segment

### 3. Customer Lifetime Value (`src/clv/`)

Revenue impact quantification:
- **Historical CLV** with NPV discounting and survival projection
- **Predictive CLV** using gradient-boosted regression
- CLV tier classification (Platinum / Gold / Silver / Bronze)
- High-value at-risk customer identification

### 4. Retention Strategy Engine (`src/retention/`)

Automated intervention recommendations from an 8-strategy playbook:

| Strategy | Channel | Trigger | Success Rate |
|----------|---------|---------|-------------|
| Proactive CSM Outreach | Phone | Low engagement | ~35% |
| Product Training | Meeting | Low adoption | ~30% |
| Pricing Intervention | Email | Payment risk | ~45% |
| Premium Feature Trial | In-App | Low adoption | ~25% |
| Executive Escalation | Meeting | Critical + Enterprise | ~55% |
| Re-engagement Campaign | Email | Dormant users | ~15% |
| Contract Lock-in | Email | Month-to-month | ~40% |
| Support Escalation | In-App | High ticket volume | ~38% |

### 5. Campaign Optimization (`src/campaign/`)

Budget-constrained retention targeting:
- Greedy knapsack algorithm for optimal customer selection
- Per-customer ROI calculation (CLV × churn_prob × success_rate)
- Intervention cost/benefit analysis
- Projected revenue savings and campaign ROI

### 6. A/B Testing Framework (`src/experimentation/`)

Statistical experiment management:
- **Frequentist**: Z-test (proportions), Welch's t-test (continuous)
- **Bayesian**: Beta-Binomial conjugate analysis
- **McNemar's test** for paired model comparison
- Power analysis and sample size planning
- Effect size estimation (Cohen's h)

### 7. Production Monitoring (`src/monitoring/`)

Real-time model health tracking:
- Prediction score drift detection (sliding window)
- Data quality validation on incoming requests
- Alert severity levels (INFO → WARNING → CRITICAL → EMERGENCY)
- Unified health dashboard with status aggregation

### 8. Data Quality Framework (`src/data/quality.py`)

Comprehensive input validation:
- Schema conformance (columns, types, ranges)
- Business rule validation (seats_used ≤ seats_total)
- Statistical outlier detection (4σ threshold)
- Duplicate detection
- Per-column quality scoring with remediation suggestions

### 9. Advanced Feature Selection (`src/data/feature_selection.py`)

Five selection strategies with ensemble voting:
- **Mutual Information** — nonlinear relevance
- **RFE** — recursive elimination with Random Forest
- **Boruta** — shadow feature comparison (20 iterations)
- **Correlation filter** — redundancy removal (0.95 threshold)
- **Variance threshold** — near-constant feature removal

### 10. Temporal Feature Engineering (`src/data/temporal_features.py`)

21 time-aware features for early churn detection:
- Engagement velocity and acceleration
- Login momentum and gap analysis
- Customer lifecycle stage mapping
- Contract renewal urgency scoring
- Payment health trending
- Exponential recency decay functions

### 11. Cohort Analysis (`src/analysis/`)

Churn pattern analysis across customer dimensions:
- Cohort retention curves (survival analysis)
- Pairwise chi-squared significance testing
- Feature distribution comparison across cohorts
- Automated insight generation
- Tenure-based and dimension-based cohort views

### 12. Automated Retraining Pipeline (`src/pipeline/`)

Self-maintaining model lifecycle:
- Drift-triggered retraining (PSI threshold)
- Scheduled retraining cadence (configurable)
- Champion/Challenger evaluation with AUC gates
- Automated rollback on performance degradation
- Training history tracking and promotion rate metrics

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

## API Endpoints

### Core Predictions

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict` | Single customer churn prediction |
| POST | `/predict/batch` | Batch predictions (up to 10K) |
| GET | `/health` | Service health check |
| GET | `/models` | List registered model versions |
| GET | `/models/{version}/metadata` | Model version details |

### Retention & Strategy

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/retention/recommend` | Retention action recommendations |
| GET | `/campaign/config` | Campaign optimization settings |

### Monitoring & Experiments

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/monitoring/health` | Model health dashboard |
| GET | `/monitoring/alerts` | Alert history with severity filter |
| POST | `/experiments/create` | Create A/B experiment |
| GET | `/experiments/{id}/status` | Experiment status |
| GET | `/experiments/sample-size` | Sample size calculator |

### Example: Single Prediction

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

### Example: Retention Recommendation

```bash
curl -X POST "http://localhost:8000/retention/recommend?\
customer_id=CUST_001234&churn_probability=0.82&clv_estimate=15000&segment=At+Risk"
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
│   └── config.yaml                    # All hyperparams, feature lists, module configs
├── data/
│   ├── raw/                           # Input CSV (not committed)
│   └── processed/                     # Feature Parquet (not committed)
├── src/
│   ├── data/
│   │   ├── loader.py                  # Data loading, schema validation
│   │   ├── preprocessor.py            # Imputation, encoding, scaling
│   │   ├── feature_engineering.py     # 40+ RFM, engagement, risk features
│   │   ├── temporal_features.py       # 21 time-aware behavioral features
│   │   ├── feature_selection.py       # Boruta, MI, RFE, correlation filter
│   │   └── quality.py                 # Data quality framework & validation
│   ├── models/
│   │   ├── trainer.py                 # Training pipeline orchestrator
│   │   ├── xgboost_model.py           # XGBoost + Optuna (50 trials)
│   │   ├── lightgbm_model.py          # LightGBM + Optuna
│   │   ├── catboost_model.py          # CatBoost + Optuna
│   │   ├── random_forest.py           # Random Forest with CV
│   │   ├── neural_network.py          # MLP with StandardScaler
│   │   ├── ensemble.py                # Stacking ensemble (OOF meta-features)
│   │   └── explainability.py          # SHAP values and plots
│   ├── evaluation/
│   │   ├── metrics.py                 # AUC-ROC, PR-AUC, F1, calibration
│   │   ├── drift_detector.py          # PSI + KS drift detection
│   │   └── reporter.py                # HTML + JSON evaluation reports
│   ├── segmentation/
│   │   └── customer_segments.py       # K-Means / DBSCAN customer clustering
│   ├── clv/
│   │   └── lifetime_value.py          # CLV prediction (historical + ML)
│   ├── retention/
│   │   └── strategy_engine.py         # Automated retention recommendations
│   ├── campaign/
│   │   └── optimizer.py               # Budget-constrained campaign targeting
│   ├── experimentation/
│   │   └── ab_testing.py              # A/B testing (frequentist + Bayesian)
│   ├── monitoring/
│   │   └── alerts.py                  # Production monitoring & alerting
│   ├── analysis/
│   │   └── cohort_analysis.py         # Cohort churn pattern analysis
│   ├── pipeline/
│   │   └── retraining.py              # Automated retraining pipeline
│   └── serving/
│       ├── api.py                     # FastAPI endpoints (predictions + more)
│       ├── schemas.py                 # Pydantic request/response models
│       └── model_registry.py          # Versioned model loading
├── scripts/
│   ├── train.py                       # CLI training script
│   ├── evaluate.py                    # CLI evaluation script
│   └── generate_synthetic_data.py     # 200K SaaS customer data generator
├── notebooks/
│   └── 01_eda_analysis.py             # EDA plots generator
├── tests/
│   ├── test_features.py               # Feature engineering (16 tests)
│   ├── test_models.py                 # Models + metrics + drift (17 tests)
│   ├── test_api.py                    # API schema validation (18 tests)
│   ├── test_neural_network.py         # Neural network model (6 tests)
│   ├── test_segmentation.py           # Customer segmentation (8 tests)
│   ├── test_clv.py                    # Lifetime value (6 tests)
│   ├── test_retention.py              # Retention strategy (7 tests)
│   ├── test_ab_testing.py             # A/B testing framework (8 tests)
│   ├── test_monitoring.py             # Monitoring & alerts (10 tests)
│   ├── test_data_quality.py           # Data quality framework (8 tests)
│   ├── test_feature_selection.py      # Feature selection (7 tests)
│   ├── test_temporal_features.py      # Temporal features (9 tests)
│   ├── test_cohort_analysis.py        # Cohort analysis (11 tests)
│   └── test_campaign.py              # Campaign optimization (8 tests)
├── docker/
│   ├── Dockerfile                     # Multi-stage production image
│   └── docker-compose.yml             # Full stack compose file
├── Makefile                           # Common commands
├── requirements.txt
└── setup.cfg
```

---

## Tech Stack

| Component              | Technology                                              |
|------------------------|---------------------------------------------------------|
| Gradient Boosting      | XGBoost 2.0, LightGBM 4.2, CatBoost 1.2               |
| Hyperparameter Tuning  | Optuna 3.5 (Bayesian, TPE sampler, median pruning)     |
| Neural Network         | Scikit-learn MLPClassifier                              |
| Ensemble               | Scikit-learn stacking with OOF predictions             |
| Explainability         | SHAP TreeExplainer                                     |
| Feature Engineering    | Pandas + NumPy (60+ features)                          |
| Feature Selection      | Boruta, Mutual Information, RFE                        |
| Drift Detection        | PSI + Kolmogorov-Smirnov test                          |
| Customer Segmentation  | Scikit-learn K-Means, DBSCAN                           |
| CLV Prediction         | GradientBoostingRegressor                              |
| API Framework          | FastAPI + Uvicorn                                      |
| Validation             | Pydantic v2                                            |
| Testing                | Pytest + pytest-cov (151 tests)                        |
| Containerisation       | Docker (multi-stage) + Docker Compose                  |
| Code Quality           | Ruff, Black, isort, mypy                               |

---

## Configuration

All model hyperparameters, feature lists, and module settings are centralised in `config/config.yaml`. Key sections:

```yaml
# Models
xgboost:
  optuna_trials: 50
lightgbm:
  optuna_trials: 50
catboost:
  optuna_trials: 50
neural_network:
  hidden_layers: [128, 64, 32]

# Segmentation
segmentation:
  n_clusters: 5
  method: "kmeans"

# CLV
clv:
  prediction_horizon_months: 12
  discount_rate: 0.01

# Retention
retention:
  max_actions_per_customer: 3
  min_roi_threshold: 1.0

# Campaign
campaign:
  total_budget: 50000
  min_churn_probability: 0.25

# Monitoring
monitoring:
  mean_shift_threshold: 0.05
  high_risk_rate_threshold: 0.30

# Retraining
retraining:
  retrain_interval_days: 30
  min_improvement: 0.005
```

---

## Docker

### Build and run

```bash
make docker-build
make docker-serve
make docker-compose-up
```

---

## Development

### Run tests

```bash
make test                  # Full suite (151 tests)
make test-fast             # Exclude slow tests
make test-coverage         # With HTML coverage report
```

### Code quality

```bash
make lint                  # ruff linter
make format                # black + isort
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## Author

**Vishnu Kumar A.K.** — [vishnukumarak2002@gmail.com](mailto:vishnukumarak2002@gmail.com)
