<div align="center">

<img src="packaging/icon.png" width="96" alt="BestFit ML Platform icon">

# BestFit ML Platform

### Let your models compete. Keep the one that truly fits your data.

An open-source AutoML platform for tabular data: upload a dataset, benchmark every suitable
algorithm on **quality, speed, memory and size**, understand **why** one model wins, and deploy it
for predictions — from a web interface or a REST API.

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-orange.svg)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)
[![Tests](https://github.com/WalidDataLab/Bestfit-ML-Platform/actions/workflows/tests.yml/badge.svg)](https://github.com/WalidDataLab/Bestfit-ML-Platform/actions/workflows/tests.yml)

[**Download for Windows**](https://github.com/WalidDataLab/Bestfit-ML-Platform/releases/latest) ·
[Features](#features) · [Screenshots](#screenshots) · [Install](#installation) ·
[How it works](#how-it-works) · [API](#rest-api)

<img src="docs/screenshots/home.png" alt="BestFit ML Platform home page" width="900">

<br>

**Developed by [Walid Najjar](https://www.linkedin.com/in/walidnajjarr/)**<br>
Master 2 HSIM · IAE Lyon — Université Jean Moulin Lyon 3 · Academic year 2026–2027

**Professors:**
[Ons Chirine Ghedira Guegan](https://iae.univ-lyon3.fr/ghedira-guegan-ons-chirine) ·
[Béatrice Fuchs](https://www.linkedin.com/in/b%C3%A9atrice-fuchs-08965722/) ·
[Nihel Kaboubi](https://www.linkedin.com/in/nihel-kaboubi-phd-4247aa142/)

</div>

---

## Why BestFit?

Choosing a machine-learning model usually means writing the same boilerplate again and again:
preprocessing, splitting, cross-validation, a dozen algorithms, metrics, charts, and then a guess
about which model is "best". BestFit does that work for you, **the same careful way every time**:

- **No leakage by design.** Preprocessing is fitted on training rows only, inside every
  cross-validation fold. The test set stays untouched until one final evaluation.
- **More than accuracy.** Models are compared on predictive quality *and* on what they cost to run:
  training time, prediction latency, memory and model size, all measured, never estimated.
- **A choice you can explain.** The selected model comes with a written explanation generated from
  the measured numbers: why it won, what it trades off, and whether the gap to the runner-up is real.
- **Ready to use.** The winning pipeline is saved, versioned and served for single or batch predictions.

> Built for students, analysts and teams who want a reliable baseline in minutes, and who need to
> justify their model choice.

## Features

| | |
|---|---|
| 📂 **Any tabular dataset** | CSV or Excel, automatic separator and encoding detection, no fixed schema or target name |
| 🔍 **Automatic profiling** | Types, missing values, duplicated rows and columns, constant and ID columns, high cardinality, dates, outliers, sensitive attributes |
| 🎯 **Task detection** | Classification (binary / multiclass) or regression, detected from the data and overridable |
| 🧹 **Safe preprocessing** | scikit-learn `Pipeline` + `ColumnTransformer`, imputation, scaling only where needed, one-hot encoding that tolerates unseen categories |
| 🏁 **19 algorithms** | 9 classifiers and 10 regressors, from linear models to gradient boosting, each one switchable |
| 📊 **Rich evaluation** | F1, precision, recall, ROC-AUC, PR-AUC, specificity, calibration, confusion matrix · MAE, RMSE, R² and more |
| ⏱️ **Real benchmarking** | Training time, CV time, single and batch latency, throughput, process memory, serialised size, hardware info |
| ⚖️ **Transparent selection** | Primary metric or weighted multi-criteria score, quality gate, exact formula and normalised scores shown |
| 🎛️ **Optional tuning** | Grid or randomised search on the training split, baseline vs tuned comparison |
| 💡 **Explainability** | Permutation importance, tree importances, coefficients, optional SHAP, limitation and fairness warnings |
| 💰 **Cost-sensitive mode** | Cost of false negatives vs false positives, cost-optimal decision threshold |
| 🗂️ **Model registry** | Versioned models with metadata, metrics and checksum; activate, compare, delete |
| ⚡ **Predictions** | Auto-generated input form, CSV batch scoring and export, REST API with Swagger docs |
| 🖥️ **Windows installer** | One-click setup, no Python required |

## Screenshots

| Model benchmark | ROC and precision-recall curves |
|---|---|
| ![Benchmark](docs/screenshots/benchmark.png) | ![Curves](docs/screenshots/benchmark_curves.png) |
| **Explainability** | **Prediction studio** |
| ![Explainability](docs/screenshots/explainability.png) | ![Prediction](docs/screenshots/prediction.png) |
| **Data analysis** | **Training configuration** |
| ![Data analysis](docs/screenshots/data_analysis.png) | ![Training](docs/screenshots/training.png) |

<sub>Screenshots use the synthetic demo datasets shipped in `examples/`.</sub>

## Installation

### Option 1 — Windows installer (no Python needed)

1. Download **`BestFitML-Setup-x.y.z.exe`** from the [latest release](https://github.com/WalidDataLab/Bestfit-ML-Platform/releases/latest).
2. Run it and click **Next → Install**. No administrator rights are needed.
3. Open **BestFit ML Platform** from the desktop or the Start menu. Your browser opens on the app,
   and a small window lets you reopen it or quit.

> **"Windows protected your PC"?** The installer is not signed with a paid certificate, so Windows
> SmartScreen warns about it. Click **More info → Run anyway**. The installer is built automatically
> from this repository by [GitHub Actions](.github/workflows/windows-installer.yml).

Your data and models are stored in `%LOCALAPPDATA%\BestFitML`.

### Option 2 — From source (Windows, macOS, Linux)

Requires Python 3.11 or 3.12.

```bash
git clone https://github.com/WalidDataLab/Bestfit-ML-Platform.git
cd Bestfit-ML-Platform
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

`run.py` starts the API and the web interface on free ports and opens your browser.
On Windows you can also double-click **`start.bat`**.

### Option 3 — Docker

```bash
docker compose up --build
```

Web interface on http://localhost:8501, API documentation on http://localhost:8000/docs.

## Quick start

1. **Dataset Manager** — upload `examples/credit_default_synthetic.csv`, choose the target
   `default payment next month`, keep the suggested exclusion (`ID`) and save.
2. **Data Analysis** — check missing values, class imbalance and correlations.
3. **AutoML Training** — pick a metric (for example *PR-AUC*), optionally enable tuning or
   cost-sensitive evaluation, and press **Start training**.
4. **Model Benchmark** — compare the models, read why the winner was chosen, change the priorities
   if speed or size matter more, then **register** the model.
5. **Prediction Studio** — fill in the form or upload a CSV and export the predictions.

## How it works

```mermaid
flowchart LR
    A[Upload CSV / XLSX] --> B[Profile & quality checks]
    B --> C[Target & task detection]
    C --> D[Train / validation / test split]
    D --> E[Cross-validated benchmark<br/>of every suitable algorithm]
    E --> F[Ranking & explanation]
    F --> G[Final test evaluation<br/>on untouched data]
    G --> H[Versioned model registry]
    H --> I[Predictions<br/>UI · CSV · REST API]
```

### Architecture

```mermaid
flowchart LR
    U[Browser] --> F[Streamlit UI<br/>frontend/]
    C[Scripts / apps] --> B
    F -- REST / JSON --> B[FastAPI backend<br/>backend/app]
    B --> E[AutoML engine<br/>automl/]
    B --> D[(SQLite via SQLAlchemy)]
    B --> S[(Files: datasets,<br/>models, reports)]
```

The engine (`automl/`) is a plain Python package with no web dependency, so it can also be used
from a notebook. The UI only talks to the API, and everything the UI does is available over REST.

### Evaluation protocol

1. Data is split into **train / validation / test** (70 / 15 / 15 by default, stratified for
   classification, time-based on request).
2. Every algorithm is cross-validated **on the training split**, with preprocessing refitted in each fold.
3. Models are ranked on the cross-validation mean (or the validation split) of the primary metric.
4. The selected pipeline is refitted on train + validation and evaluated **once** on the test split.
   The test set is never used to choose a model, and reusing it triggers a warning.

### Selection score

By default the ranking uses the primary metric only. You can add priorities for speed, memory and size:

```
score(m) = Σ_c  w_c · n_c(m)                         weights normalised to sum to 1
performance  n = (p − p_min) / (p_max − p_min)        inverted when lower is better
costs        n = 1 − (ln(1+x) − ln(1+x_min)) / (ln(1+x_max) − ln(1+x_min))
             x = training time, median latency, memory increase, model size
```

Raw values with different units are never added together. The app shows the weights, every
normalised score, and whether the performance gap between the top models exceeds their
fold-to-fold variation.

### Algorithms

| Classification | Regression |
|---|---|
| Logistic Regression | Linear Regression |
| K-Nearest Neighbors | Ridge |
| Decision Tree | Lasso |
| Random Forest | Decision Tree |
| Extra Trees | Random Forest |
| Support Vector Machine | Extra Trees |
| AdaBoost | Support Vector Regressor |
| Gradient Boosting | AdaBoost |
| HistGradientBoosting | Gradient Boosting |
| | HistGradientBoosting |

Scaling is applied only to the algorithms that need it (linear models, KNN, SVM).

## REST API

Interactive documentation is served at `/docs` (Swagger UI).

```bash
BASE=http://localhost:8000

# Upload a dataset and choose the target
curl -F "file=@examples/credit_default_synthetic.csv" $BASE/api/datasets/upload
curl -X POST $BASE/api/datasets/$DATASET_ID/target \
     -H "Content-Type: application/json" -d '{"target": "default payment next month"}'

# Start a benchmark (runs in the background) and follow its progress
curl -X POST $BASE/api/datasets/$DATASET_ID/train \
     -H "Content-Type: application/json" -d '{"primary_metric": "pr_auc", "cv_folds": 5}'
curl $BASE/api/experiments/$EXPERIMENT_ID

# Register the selected model, then predict
curl -X POST $BASE/api/experiments/$EXPERIMENT_ID/select-model -H "Content-Type: application/json" -d '{}'
curl -X POST $BASE/api/models/$MODEL_ID/predict \
     -H "Content-Type: application/json" -d '{"record": {"LIMIT_BAL": 50000, "AGE": 31, "...": "..."}}'
```

<details>
<summary>All endpoints</summary>

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/datasets/upload` | Upload CSV / XLSX |
| GET | `/api/datasets`, `/api/datasets/{id}` | List / read datasets |
| PATCH | `/api/datasets/{id}` | Rename, set excluded columns |
| DELETE | `/api/datasets/{id}` | Delete (`force=true` also deletes its models) |
| GET | `/api/datasets/{id}/profile` | Profile and quality warnings |
| POST | `/api/datasets/{id}/target` | Select the target, detect or override the task |
| POST | `/api/datasets/{id}/train` | Start an experiment (background job) |
| GET | `/api/experiments/{id}` | Status and progress |
| GET | `/api/experiments/{id}/results`, `/report` | Results, Markdown report |
| POST | `/api/experiments/{id}/rerank` | Re-rank with other weights |
| GET | `/api/experiments/{id}/explain` | Feature importance |
| POST | `/api/experiments/{id}/select-model` | Final test evaluation + registry |
| GET | `/api/models`, `/api/models/{id}` | Model registry |
| POST | `/api/models/{id}/activate`, `/deactivate` | Deployment state |
| DELETE | `/api/models/{id}?confirm=true` | Delete a model |
| POST | `/api/models/{id}/predict`, `/predict-batch` | Predictions |
| GET | `/api/algorithms`, `/api/stats`, `/api/system/info`, `/api/health` | Reference and status |

</details>

## Configuration

All settings are optional environment variables (see [`.env.example`](.env.example)).

| Variable | Default | Meaning |
|---|---|---|
| `AUTOML_STORAGE_DIR` | `./storage` | Datasets, models, reports and the SQLite database |
| `AUTOML_DATABASE_URL` | SQLite in the storage folder | Any SQLAlchemy URL (PostgreSQL, MySQL) |
| `AUTOML_MAX_UPLOAD_MB` | `50` | Upload size limit |
| `AUTOML_MAX_TRAINING_SECONDS` | `1800` | Time budget cap per experiment |
| `AUTOML_MAX_TRAINING_ROWS` | `200000` | Larger datasets are down-sampled (and reported) |
| `AUTOML_API_KEY` | unset | When set, API calls need the `X-API-Key` header |
| `AUTOML_API_URL` | `http://127.0.0.1:8000` | API address used by the web interface |

## Project structure

```
bestfit-ml-platform/
├── automl/          AutoML engine: profiling, preprocessing, training, evaluation,
│                    benchmarking, selection, explainability, registry, reports
├── backend/app/     FastAPI application: routes, services, database, schemas, security
├── frontend/        Streamlit application: app.py (navigation), home.py, pages/, components/
├── desktop/         Desktop launcher used by the Windows application
├── packaging/       PyInstaller spec, Inno Setup script, icon
├── examples/        Synthetic demo datasets
├── scripts/         Demo data generator, UCI credit dataset downloader
├── tests/           pytest suite (engine, API and UI)
├── run.py           Start everything with one command
└── docker-compose.yml, Dockerfile
```

## Development

```bash
pip install -r requirements.txt
python -m pytest          # engine, API and UI tests
```

Every push runs the tests on Linux (Python 3.11 and 3.12). The Windows workflow also builds the
desktop application, runs an end-to-end self-test of the packaged build, and produces the installer.
Changing the number in [`VERSION`](VERSION) on `main` publishes a new GitHub release with the installer.

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Limitations

- Tabular data only (no images, text or audio). Date columns are not turned into features.
- Training runs inside the API process, one experiment at a time; restarting the server cancels a
  running experiment.
- The time budget is checked between models, so a single very slow model cannot be interrupted.
- Sensitive attributes are flagged by column name; no fairness metric is computed.
- Benchmark numbers depend on the hardware and the dataset. Compare models within one experiment,
  not across machines.
- Nothing produced by the platform is fit for real decisions about people (credit, hiring,
  health…) without representative validation, a fairness review and human oversight.

## Roadmap

- Separate worker processes with hard timeouts and cancellation
- Fairness metrics per group, probability calibration step
- Date and text feature engineering, target encoding
- XGBoost / LightGBM / CatBoost, Bayesian optimisation
- User accounts and per-user projects

## Author

**[Walid Najjar](https://www.linkedin.com/in/walidnajjarr/)** — Master 2 HSIM (Human & System
Intelligence for Management), IAE Lyon, Université Jean Moulin Lyon 3, academic year 2026–2027.

### Acknowledgements

With thanks to the teaching staff of the Master 2 HSIM:
[Ons Chirine Ghedira Guegan](https://iae.univ-lyon3.fr/ghedira-guegan-ons-chirine),
[Béatrice Fuchs](https://www.linkedin.com/in/b%C3%A9atrice-fuchs-08965722/) and
[Nihel Kaboubi](https://www.linkedin.com/in/nihel-kaboubi-phd-4247aa142/).

The credit-risk demo follows the layout of the *Default of Credit Card Clients* dataset:
Yeh, I. (2009), UCI Machine Learning Repository, https://doi.org/10.24432/C55S3H.
The bundled `examples/` files are synthetic.

## License

Released under the [MIT License](LICENSE). The university logo in `frontend/assets/` belongs to
Université Jean Moulin Lyon 3 and is not covered by the MIT License.
