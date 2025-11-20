# ============================================================
# Customer Churn Prediction — Makefile
# ============================================================
# Common development and production commands.
#
# Usage:
#   make help           Show this help message
#   make setup          Install dependencies
#   make data           Generate synthetic training data
#   make train          Train all models (with Optuna tuning)
#   make train-fast     Train without Optuna (for quick tests)
#   make evaluate       Evaluate latest model on test set
#   make test           Run full test suite
#   make serve          Start FastAPI prediction server
#   make lint           Run code quality checks (ruff + black)
#   make format         Auto-format code (black + isort)
#   make clean          Remove generated artifacts
#   make docker-build   Build Docker image
#   make docker-serve   Run prediction API in Docker
# ============================================================

PYTHON     := python
PIP        := pip
PYTEST     := pytest
UVICORN    := uvicorn
CONFIG     := config/config.yaml
DATA_DIR   := data/raw
MODEL_DIR  := models/registry
REPORT_DIR := reports
VERSION    := v1.0.0

.PHONY: help setup data train train-fast evaluate test test-verbose \
        serve lint format clean docker-build docker-serve eda

# ------------------------------------------------------------
# Default target: show help
# ------------------------------------------------------------
help:
	@echo ""
	@echo "Customer Churn Prediction — Available Commands"
	@echo "================================================"
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""

# ------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------
setup: ## Install all Python dependencies
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "✓ Dependencies installed"

# ------------------------------------------------------------
# Data generation
# ------------------------------------------------------------
data: ## Generate 200K synthetic SaaS customer records
	@mkdir -p $(DATA_DIR)
	$(PYTHON) scripts/generate_synthetic_data.py \
		--n-samples 200000 \
		--output $(DATA_DIR)/customers.csv \
		--seed 42
	@echo "✓ Synthetic data generated at $(DATA_DIR)/customers.csv"

data-small: ## Generate 10K sample dataset (for quick testing)
	@mkdir -p $(DATA_DIR)
	$(PYTHON) scripts/generate_synthetic_data.py \
		--n-samples 10000 \
		--output $(DATA_DIR)/customers_small.csv \
		--seed 42

# ------------------------------------------------------------
# Training
# ------------------------------------------------------------
train: ## Train all models with Optuna hyperparameter tuning
	@mkdir -p logs $(MODEL_DIR)
	$(PYTHON) scripts/train.py \
		--config $(CONFIG) \
		--output-dir $(MODEL_DIR) \
		--version $(VERSION) \
		--generate-data
	@echo "✓ Training complete — model saved as $(VERSION)"

train-fast: ## Train without Optuna (default params, faster)
	@mkdir -p logs $(MODEL_DIR)
	$(PYTHON) scripts/train.py \
		--config $(CONFIG) \
		--output-dir $(MODEL_DIR) \
		--version $(VERSION) \
		--no-tune \
		--generate-data
	@echo "✓ Fast training complete"

train-no-ensemble: ## Train XGBoost + RF only (skip stacking ensemble)
	@mkdir -p logs $(MODEL_DIR)
	$(PYTHON) scripts/train.py \
		--config $(CONFIG) \
		--output-dir $(MODEL_DIR) \
		--version $(VERSION) \
		--no-ensemble \
		--generate-data

# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------
evaluate: ## Evaluate latest model and generate reports
	@mkdir -p $(REPORT_DIR)/plots
	$(PYTHON) scripts/evaluate.py \
		--config $(CONFIG) \
		--model-version latest \
		--output-dir $(REPORT_DIR)
	@echo "✓ Reports saved to $(REPORT_DIR)"

evaluate-shap: ## Evaluate with SHAP explanations (slower)
	@mkdir -p $(REPORT_DIR)/plots
	$(PYTHON) scripts/evaluate.py \
		--config $(CONFIG) \
		--model-version latest \
		--output-dir $(REPORT_DIR) \
		--compute-shap

# ------------------------------------------------------------
# EDA
# ------------------------------------------------------------
eda: ## Run exploratory data analysis and save plots
	@mkdir -p $(REPORT_DIR)/plots/eda
	$(PYTHON) notebooks/01_eda_analysis.py
	@echo "✓ EDA plots saved to $(REPORT_DIR)/plots/eda"

# ------------------------------------------------------------
# Testing
# ------------------------------------------------------------
test: ## Run full test suite
	$(PYTEST) tests/ -v --tb=short --color=yes

test-fast: ## Run tests excluding slow ones
	$(PYTEST) tests/ -v --tb=short -m "not slow"

test-coverage: ## Run tests with coverage report
	$(PYTEST) tests/ --cov=src --cov-report=term-missing --cov-report=html:reports/coverage

test-features: ## Run feature engineering tests only
	$(PYTEST) tests/test_features.py -v

test-models: ## Run model tests only
	$(PYTEST) tests/test_models.py -v

test-api: ## Run API schema tests only
	$(PYTEST) tests/test_api.py -v

# ------------------------------------------------------------
# Serving
# ------------------------------------------------------------
serve: ## Start FastAPI prediction server (localhost:8000)
	@echo "Starting Churn Prediction API on http://localhost:8000"
	@echo "Docs available at http://localhost:8000/docs"
	$(UVICORN) src.serving.api:app \
		--host 0.0.0.0 \
		--port 8000 \
		--reload \
		--log-level info

serve-prod: ## Start production server (no reload, 4 workers)
	$(UVICORN) src.serving.api:app \
		--host 0.0.0.0 \
		--port 8000 \
		--workers 4 \
		--log-level info

# ------------------------------------------------------------
# Code quality
# ------------------------------------------------------------
lint: ## Run linters (ruff)
	ruff check src/ scripts/ tests/ notebooks/
	@echo "✓ Lint checks passed"

format: ## Auto-format code (black + isort)
	black src/ scripts/ tests/ notebooks/ --line-length 100
	isort src/ scripts/ tests/ notebooks/
	@echo "✓ Code formatted"

typecheck: ## Run mypy static type checking
	mypy src/ --ignore-missing-imports

# ------------------------------------------------------------
# Docker
# ------------------------------------------------------------
docker-build: ## Build Docker image
	docker build -f docker/Dockerfile -t churn-prediction:latest .
	@echo "✓ Docker image built: churn-prediction:latest"

docker-serve: ## Run prediction API in Docker
	docker run --rm -p 8000:8000 \
		-v $(PWD)/models:/app/models \
		churn-prediction:latest

docker-compose-up: ## Start full stack with docker-compose
	docker compose -f docker/docker-compose.yml up api

docker-compose-train: ## Run training in Docker
	docker compose -f docker/docker-compose.yml run --rm trainer

# ------------------------------------------------------------
# Cleanup
# ------------------------------------------------------------
clean: ## Remove generated artifacts (models, reports, logs, cache)
	rm -rf models/registry reports/plots reports/*.json reports/*.html
	rm -rf logs/*.log
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "✓ Cleaned generated artifacts"

clean-all: clean ## Remove everything including data
	rm -f data/raw/customers*.csv data/processed/*.parquet
	@echo "✓ All artifacts and data removed"

# ------------------------------------------------------------
# CI/CD shortcut
# ------------------------------------------------------------
ci: lint test ## Run linting and full test suite (for CI pipelines)
	@echo "✓ CI checks passed"
