# Concrete Compressive Strength Prediction

A machine learning regression project developed for the [Machine Learning Zoomcamp 2026 — Capstone 1](https://datatalks.club/courses/ml-zoomcamp/2026/project/capstone1) by DataTalks.Club.

[Live API documentation](https://concrete-strength-prediction-6gl0.onrender.com/docs) · [Health check](https://concrete-strength-prediction-6gl0.onrender.com/health)

## Problem Description

Concrete compressive strength is an important property of concrete. It depends on the proportions of the materials in the mix, the water content and the age of the concrete. These relationships can be nonlinear, making it difficult to estimate strength from the mixture composition alone.

The objective is to predict the compressive strength of a concrete mixture in megapascals (MPa) using its seven constituent quantities and age in days.

The model will help engineers and laboratory teams compare candidate mixtures, estimate strength at different ages and prioritize mixtures for physical testing during preliminary mix design. For example, a user could estimate the 28-day strength of two mixes with different cement and water contents before selecting candidates for laboratory evaluation. The REST API accepts mixture composition and age and returns the estimated strength in MPa.

## Dataset

The project uses the [Concrete Compressive Strength Data Set on Kaggle](https://www.kaggle.com/datasets/elikplim/concrete-compressive-strength-data-set), originally published by I-Cheng Yeh through the UCI Machine Learning Repository. The downloaded dataset contains 1,030 observations, eight numerical predictors and one continuous target.

| Field | Role | Unit |
| --- | --- | --- |
| Cement | Feature | kg/m³ |
| Blast furnace slag | Feature | kg/m³ |
| Fly ash | Feature | kg/m³ |
| Water | Feature | kg/m³ |
| Superplasticizer | Feature | kg/m³ |
| Coarse aggregate | Feature | kg/m³ |
| Fine aggregate | Feature | kg/m³ |
| Age | Feature | days |
| Concrete compressive strength | Target | MPa |

[Yeh, I. (1998). Concrete Compressive Strength. UCI Machine Learning Repository.](https://doi.org/10.24432/C5PK67)

### Download the data

The original CSV is available at `data/concrete_data.csv`. To obtain a fresh copy, download the archive from the [Kaggle dataset page](https://www.kaggle.com/datasets/elikplim/concrete-compressive-strength-data-set) and extract `concrete_data.csv` into the `data/` directory.

### Data preparation

The notebook standardizes column names, validates numeric types and values, and removes 25 exact duplicate rows, leaving 1,005 observations. Different strength measurements for the same mixture and age are retained. A group-based split keeps all observations from a given concrete mixture together, reserving approximately 20% of unique mixtures for the final test set.

| Partition | Observations | Unique mixtures |
| --- | ---: | ---: |
| Development | 800 | 341 |
| Test | 205 | 86 |

### Exploratory data analysis

The notebook explores the distributions, potential outliers, feature relationships and exploratory feature relevance using the 800 development observations. The held-out test set is reserved for final evaluation.

- Development strength ranges from 2.33 to 80.20 MPa, with a median of 33.78 MPa.
- Age, water and cement have the highest individual mutual information scores. Age has a stronger rank correlation with strength than linear correlation.
- Comparing identical mixtures measured at 7 and 28 days shows a median strength gain of 12.31 MPa across 86 mixtures.
- Total binder content, water-to-binder ratio and logarithmic age exhibit stronger linear correlations with strength than their corresponding original inputs. These features will be evaluated during model selection.

## Project Structure

The repository includes the source data, analysis notebook, training script, prediction API, tests and Docker build files.

```text
concrete-strength-prediction/
├── data/
│   └── concrete_data.csv # Original source dataset
├── models/
│   └── model.joblib      # Generated model pipeline
├── reports/              # Evaluation results and deployment evidence
├── notebook.ipynb        # Data preparation, EDA and model selection
├── features.py           # Shared feature schema and transformations
├── train.py              # Reproducible training and model serialization
├── predict.py            # REST API for inference
├── tests/
│   └── test_predict.py   # Prediction and validation tests
├── requirements.txt      # Full environment for analysis and testing
├── requirements-api.txt  # Dependencies for training and serving
├── Dockerfile            # Container configuration
├── render.yaml           # Render Blueprint for the web service
├── .dockerignore         # Docker build exclusions
├── .gitignore
└── README.md
```

## Modeling Approach

- Establish a baseline using a mean-value predictor and linear regression.
- Compare regularized linear regression, decision trees, random forests and gradient boosting models.
- Explore features such as the water-to-cement ratio, water-to-binder ratio and total binder content. Evaluate whether they improve predictive performance using cross-validation.
- Reserve 20% of the data as a held-out test set. Where multiple observations share the same mixture at different ages, keep each mixture in a single partition and use group-aware cross-validation on the remaining data.
- Select and tune models using cross-validation with a fixed random seed. Evaluate the selected model on the held-out test set and inspect prediction errors.
- Save the final trained pipeline, including any preprocessing required for inference.

### Evaluation metrics

| Metric | Purpose |
| --- | --- |
| RMSE (MPa) | Primary selection metric, with greater weight on large errors |
| MAE (MPa) | Average absolute prediction error |
| R² | Proportion of target variance explained by the model |

### Initial regression model comparison

The notebook compares the original eight predictors with an engineered set that adds total binder content, water-to-cement ratio, water-to-binder ratio and logarithmic age. Each configuration is evaluated with the same five group-aware cross-validation folds on the development set.

The table shows the best feature configuration for each regression algorithm. All metrics are means across validation folds.

| Model | Feature set | RMSE (MPa) | MAE (MPa) | R² |
| --- | --- | ---: | ---: | ---: |
| Extra Trees | Engineered | 5.223 | 3.554 | 0.889 |
| Gradient boosting | Engineered | 5.637 | 4.186 | 0.869 |
| Random forest | Engineered | 5.647 | 4.038 | 0.869 |
| Ridge regression | Engineered | 7.037 | 5.555 | 0.796 |
| Linear regression | Engineered | 7.042 | 5.560 | 0.796 |
| Decision tree | Engineered | 7.297 | 4.929 | 0.785 |
| Mean baseline | Original | 15.846 | 12.852 | -0.013 |

### Hyperparameter tuning and final model

Group-aware grid search evaluates 96 configurations across Extra Trees, random forest and gradient boosting, including both feature sets. Each configuration uses the same five validation folds, for a total of 480 cross-validation fits.

| Model | Feature set | Best validation RMSE (MPa) |
| --- | --- | ---: |
| Extra Trees | Engineered | 5.223 |
| Gradient boosting | Engineered | 5.331 |
| Extra Trees | Original | 5.356 |
| Random forest | Engineered | 5.536 |
| Gradient boosting | Original | 5.550 |
| Random forest | Original | 5.995 |

The search selects **Extra Trees with engineered features**, using 200 estimators, unlimited tree depth, a minimum of one sample per leaf, `max_features=1.0` and random seed 42. The original Extra Trees settings achieve the lowest validation RMSE within the search grid.

### Held-out test performance

After model selection, the pipeline is fitted on the 800 development observations and evaluated on the 205 test observations from 86 unseen mixtures.

| Metric | Cross-validation mean | Held-out test |
| --- | ---: | ---: |
| RMSE (MPa) | 5.223 | 5.587 |
| MAE (MPa) | 3.554 | 3.560 |
| R² | 0.889 | 0.902 |

The mean signed test residual is -0.17 MPa, and the largest absolute error is 27.69 MPa. The notebook includes residual analysis, predicted-versus-measured charts, and age-specific performance. The five largest absolute errors occur in observations at 28 days.

## Technology Stack

| Component | Planned technology |
| --- | --- |
| Language and environment | Python 3.12, `venv`, `pip` |
| Data preparation | pandas, NumPy |
| Exploration and visualization | Jupyter Notebook, Matplotlib, Seaborn |
| Modeling and evaluation | scikit-learn |
| Model serialization | joblib |
| Prediction service | FastAPI, Uvicorn |
| API testing | pytest, FastAPI TestClient |
| Containerization | Docker |

## Implementation Roadmap

- [x] **Project definition** — describe the regression problem, dataset, repository structure and implementation plan.
- [x] **Data preparation** — obtain the data, inspect its schema, standardize column names, verify units and examine missing values, duplicates and invalid observations.
- [x] **Exploratory data analysis** — investigate feature and target distributions, correlations, outliers, strength variation with age and feature importance.
- [x] **Model experiments** — establish baselines, compare regression algorithms and assess engineered features.
- [x] **Hyperparameter tuning and evaluation** — tune candidate models, select the best model by validation RMSE and report held-out performance using RMSE, MAE and R².
- [x] **Training pipeline** — reproduce the chosen preprocessing and training steps in `train.py` and export the model artifact.
- [x] **Prediction service** — implement `POST /predict`, validate numeric inputs and return predicted strength in MPa.
- [x] **Environment and containerization** — record dependency versions, build the Docker image and verify the prediction service locally.
- [x] **Deployment** — verify the prediction API locally and on Render.
- [ ] **Final documentation and reproducibility** — verify a clean setup from the repository, document the model results, API examples and exact execution commands, and prepare the public GitHub repository for submission.
- [ ] **Capstone submission** — submit the public repository URL and final commit ID, then complete the three required peer reviews in the [course portal](https://datatalks.club/courses/ml-zoomcamp/2026/project/capstone1).

## Running the Project

Run the following commands from the repository root to create a Python 3.12 virtual environment, install the project dependencies and open the analysis notebook.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Run all cells to reproduce data preparation, exploratory statistics, charts, cross-validated model comparisons, hyperparameter tuning and final test evaluation. The notebook reads the source CSV and prepares the development and test sets in memory.

### Train and serialize the final model

With the virtual environment active, run the standalone training script from the repository root.

```bash
python train.py
```

The script loads `data/concrete_data.csv`, validates and deduplicates the data, reproduces the group-based development/test split, trains the selected Extra Trees model on the development set and prints the held-out test metrics. Feature transformations are defined in `features.py` and shared by the notebook and training pipeline.

The fitted scikit-learn pipeline is saved to `models/model.joblib`. The artifact is generated locally and excluded from Git, so it can be recreated by running the training script. Optionally, specify different input and output paths.

```bash
python train.py --data-path data/concrete_data.csv --model-path models/model.joblib
```

The serialized pipeline accepts a pandas DataFrame with the eight original predictors in the order defined by `FEATURE_COLUMNS`. The pipeline calculates the four engineered features internally when making predictions in MPa. The `features.py` module and pinned dependencies must be available when loading the artifact with `joblib.load`.

### Run the prediction API locally

Generate the trained model with `python train.py`, then start the service from the repository root.

```bash
uvicorn predict:app --host 127.0.0.1 --port 9696
```

Running `python predict.py` also starts the service on the same local address and port. The serialized pipeline is loaded once at startup.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Check service availability |
| POST | `/predict` | Predict compressive strength in MPa |
| GET | `/docs` | Interactive Swagger API documentation |
| GET | `/openapi.json` | OpenAPI specification |

Open [Swagger UI](http://127.0.0.1:9696/docs) while the service is running to explore the request and response schema and try a prediction.

#### Example prediction request

All seven mixture component quantities are in kg/m³, and age is in whole days. Send the following request from a separate terminal.

```bash
curl -X POST http://127.0.0.1:9696/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "cement": 350.0,
    "blast_furnace_slag": 50.0,
    "fly_ash": 0.0,
    "water": 180.0,
    "superplasticizer": 5.0,
    "coarse_aggregate": 1000.0,
    "fine_aggregate": 750.0,
    "age_days": 28
  }'
```

Example response from the local macOS environment (HTTP 200)

```json
{
  "predicted_strength_mpa": 41.79385
}
```

The trained pipeline calculates the engineered features internally.

#### Input validation

The API requires all eight input fields. Cement and water quantities must be positive; the other material quantities must be non-negative. Age must be a positive integer. Material quantities must be finite JSON numbers. Missing or unexpected fields, numeric strings, invalid numeric values and inputs outside the model's numerical range return HTTP 422.

#### Run the API tests

With the model artifact generated and dependencies installed, run the test suite from the repository root.

```bash
python -m pytest -q
```

The tests verify that predictions match the serialized pipeline, valid mixtures with optional ingredients set to zero are accepted, invalid requests receive HTTP 422, and the service requires a trained model at startup. No running server is required for the tests.

### Build and run with Docker

Start Docker and run these commands from the repository root. The build trains the pipeline from the committed CSV using Python 3.12 and `requirements-api.txt`. A fresh clone has everything needed for the build. The final image runs as a non-root user and includes the trained pipeline, feature transformations and API.

```bash
docker build -t concrete-strength:local .
docker run --rm -p 127.0.0.1:9696:9696 concrete-strength:local
```

Once Uvicorn reports that startup is complete, check the service from a second terminal.

```bash
curl -fsS http://127.0.0.1:9696/health
```

The health endpoint returns `{"status":"ok"}`. Send the [example prediction request](#example-prediction-request) to the same address or use [Swagger UI](http://127.0.0.1:9696/docs). Press Ctrl+C in the server terminal to stop the container.

The Linux ARM64 build returned HTTP 200 and `{"predicted_strength_mpa":41.663600000000024}` for the example mixture. Setting `cement` to zero returned HTTP 422. Retraining in the container produced slightly different results from the macOS run, even with the same split and random seed.

| Environment | Test RMSE (MPa) | Test MAE (MPa) | Test R² |
| --- | ---: | ---: | ---: |
| macOS notebook and training script | 5.587 | 3.560 | 0.902 |
| Docker on Linux ARM64 | 5.598 | 3.566 | 0.901 |

### Deploy to Render

The [public API](https://concrete-strength-prediction-6gl0.onrender.com/docs) runs on Render's Free plan in Oregon. The first deployment used commit `4fa5abf` on `main`.

The [Render Blueprint](render.yaml) defines a Docker web service on the Free plan in Oregon. It builds from the repository root, trains the model from the CSV, sets `PORT` to 9696 and checks `/health`. The existing public service was created manually.

1. Push the repository, including `render.yaml`, to the `main` branch of a GitHub repository you can connect to Render.
2. In the [Render dashboard](https://dashboard.render.com/), select **New → Blueprint** and connect that repository. Select `main` and use the root `render.yaml` file.
3. Review the proposed service before applying the Blueprint. Render can adopt a service with the same name in your workspace. For a separate deployment, change the service name in your copy of the file before connecting it.
4. Apply the Blueprint and wait for **Live**. Copy the assigned HTTPS URL and substitute it for `SERVICE_URL` below. The Blueprint uses manual deployments for code changes. Use **Manual Deploy → Deploy latest commit** after pushing updates. [Render Blueprint guide](https://render.com/docs/infrastructure-as-code)

The Blueprint passed [Render's JSON Schema](https://render.com/schema/render.yaml.json) validation. For a workspace-specific check, run `render blueprints validate render.yaml` with the authenticated Render CLI and a selected workspace. [Blueprint validation](https://render.com/docs/blueprint-spec#validating-blueprints)

Free services spin down after 15 minutes of inactivity. Allow extra time for the first request. [Render free service limits](https://render.com/docs/free)

```bash
SERVICE_URL="https://concrete-strength-prediction-6gl0.onrender.com"
curl -fsS --max-time 120 "$SERVICE_URL/health"
curl -fsS --max-time 120 "$SERVICE_URL/predict" \
  -H 'Content-Type: application/json' \
  -d '{"cement":350,"blast_furnace_slag":50,"fly_ash":0,"water":180,"superplasticizer":5,"coarse_aggregate":1000,"fine_aggregate":750,"age_days":28}'
```

The live health check returned HTTP 200 with `{"status":"ok"}`. The prediction returned HTTP 200 with `{"predicted_strength_mpa":41.663600000000024}`. Repeating the request with zero cement returned HTTP 422.
