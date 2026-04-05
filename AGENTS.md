# AGENTS.md

## Cursor Cloud specific instructions

### Overview
Customer Churn Prediction — a single Python ML project (not a monorepo). It includes synthetic data generation, feature engineering, model training (XGBoost/RF/ensemble), evaluation, and a FastAPI REST API for real-time predictions. No external services (databases, caches, queues) are required.

### Key commands
All common commands are in the `Makefile`. Run `make help` for the full list. Key ones:

| Task | Command |
|---|---|
| Install deps | `pip install -r requirements.txt` |
| Generate data | `make data` (200K rows) or `make data-small` (10K) |
| Train (fast) | `make train-fast` (no Optuna, ~10 min) |
| Train (full) | `make train` (with Optuna, much slower) |
| Run tests | `make test` (61 tests, ~6s) |
| Lint | `make lint` (ruff) |
| Format | `make format` (black + isort) |
| Serve API | `make serve` (uvicorn on port 8000 with reload) |

### Non-obvious caveats
- The system may only have `python3` on PATH, not `python`. The Makefile uses `python`. If `python` is missing, create a symlink: `ln -sf /usr/bin/python3 ~/.local/bin/python` and ensure `~/.local/bin` is on PATH.
- Pip-installed scripts (uvicorn, ruff, black, pytest, etc.) install to `~/.local/bin`. Ensure `export PATH="$HOME/.local/bin:$PATH"` is set.
- Data and model artifacts are gitignored. You must generate data (`make data`) and train (`make train-fast`) before the API can serve predictions. The `--generate-data` flag in the training script will auto-generate data if missing.
- `make train-fast` takes ~10 minutes on a standard VM due to Random Forest cross-validation and ensemble stacking.
- Lint (`make lint`) reports 54 pre-existing warnings in the repo (mostly in `notebooks/` and `scripts/`). These are not blocking.
- The API starts on port 8000. Health check: `curl http://localhost:8000/health`. Docs: `http://localhost:8000/docs`.
