# Concrete Compressive Strength Prediction

A machine learning regression project developed for the [Machine Learning Zoomcamp 2026 — Capstone 1](https://datatalks.club/courses/ml-zoomcamp/2026/project/capstone1) by DataTalks.Club.

## Problem Description

Concrete compressive strength is an important property of concrete. It depends on the proportions of the materials in the mix, the water content and the age of the concrete. These relationships can be nonlinear, making it difficult to estimate strength from the mixture composition alone.

The objective is to predict the compressive strength of a concrete mixture in megapascals (MPa) using its seven constituent quantities and age in days.

The model will help engineers and laboratory teams compare candidate mixtures, estimate strength at different ages and prioritize mixtures for physical testing during preliminary mix design. For example, a user could estimate the 28-day strength of two mixes with different cement and water contents before selecting candidates for laboratory evaluation. A prediction will be available through a REST API that accepts the mixture composition and age.

## Dataset

The project uses the [Concrete Compressive Strength Data Set on Kaggle](https://www.kaggle.com/datasets/elikplim/concrete-compressive-strength-data-set), originally published by I-Cheng Yeh through the UCI Machine Learning Repository. The original dataset contains 1,030 observations, eight numerical predictors and one continuous target. The downloaded data will be inspected to confirm its contents before training.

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

1. Open the [Kaggle dataset page](https://www.kaggle.com/datasets/elikplim/concrete-compressive-strength-data-set).
2. Download the dataset and extract the archive into the `data/` directory.
3. Keep the original data file in that directory. The notebook and training script will use a documented input path after the dataset is inspected.

## Project Structure

The repository is currently in the planning stage. The following structure describes the intended final implementation.

```text
concrete-strength-prediction/
├── data/                 # Source dataset
├── models/               # Trained model artifact
├── reports/              # Evaluation results and deployment evidence
├── notebook.ipynb        # Data preparation, EDA and model selection
├── train.py              # Reproducible training and model serialization
├── predict.py            # REST API for inference
├── requirements.txt      # Python dependencies
├── Dockerfile            # Container configuration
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

## Technology Stack

| Component | Planned technology |
| --- | --- |
| Language and environment | Python 3.12, `venv`, `pip` |
| Data preparation | pandas, NumPy |
| Exploration and visualization | Jupyter Notebook, Matplotlib, Seaborn |
| Modeling and evaluation | scikit-learn |
| Model serialization | joblib |
| Prediction service | FastAPI, Uvicorn |
| Containerization | Docker |

## Implementation Roadmap

- [x] **Project definition** — describe the regression problem, dataset, repository structure and implementation plan.
- [ ] **Data preparation** — obtain the data, inspect its schema, standardize column names, verify units and examine missing values, duplicates and invalid observations.
- [ ] **Exploratory data analysis** — investigate feature and target distributions, correlations, outliers, strength variation with age and feature importance.
- [ ] **Model experiments** — establish baselines, compare regression algorithms and assess engineered features.
- [ ] **Hyperparameter tuning and evaluation** — tune candidate models, select the best model by validation RMSE and report held-out performance using RMSE, MAE and R².
- [ ] **Training pipeline** — reproduce the chosen preprocessing and training steps in `train.py` and export the model artifact.
- [ ] **Prediction service** — implement `POST /predict`, validate numeric inputs and return predicted strength in MPa.
- [ ] **Environment and containerization** — record dependency versions, build the Docker image and verify the prediction service locally.
- [ ] **Deployment** — document local deployment with evidence of a working request. Pursue cloud deployment for the optional capstone credit.
- [ ] **Final documentation and reproducibility** — verify a clean setup from the repository, document the model results, API examples and exact execution commands, and prepare the public GitHub repository for submission.
- [ ] **Capstone submission** — submit the public repository URL and final commit ID, then complete the three required peer reviews in the [course portal](https://datatalks.club/courses/ml-zoomcamp/2026/project/capstone1).

## Running the Project

The data can be downloaded using the instructions above. The training pipeline, prediction service and Docker configuration will be implemented in the subsequent stages.

Once implemented, the project is intended to be run from the repository root with the following workflow.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook notebook.ipynb
python train.py
uvicorn predict:app --host 0.0.0.0 --port 9696
```

The completed service will also support execution through Docker. Final setup instructions, tested commands, sample requests and deployment evidence will be added as each component is completed.
