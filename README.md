# End-to-End Diabetes Prediction MLOps Platform

This repository contains a production-grade, end-to-end diabetes prediction platform built using Python, Scikit-Learn, FastAPI, DVC, Docker, KServe, and ArgoCD.

## 🎯 Project Goal

The primary objective is to build a reliable, scalable clinical decision support system to predict the likelihood of diabetes onset in patients based on metabolic and physiological features (from the Pima Indians Diabetes Dataset).

- **Target Variable**: `Outcome` (0 = Non-Diabetic, 1 = Diabetic)
- **Features**: Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, Age

---

## 🏗️ Architecture & GitOps Flow

The workflow is designed around GitOps and containerized deployments:

```
Developer Push Code
        │
        ▼
 GitHub Repository (cicd branch)
        │
        ▼
 ArgoCD (Auto Sync)
        │
        ▼
 Kubernetes Cluster (diabetes-mlops namespace)
        │
        ▼
 KServe (InferenceService)
        │
        ▼
 FastAPI Backend (app.py) ◄──► HTML/CSS/JS Frontend
```

1. **Model Versioning (DVC)**: Pipelines are orchestrated using `dvc.yaml` and parameterized using `params.yaml`. Model and preprocessing artifacts are tracked using DVC.
2. **FastAPI Backend**: Hosts the API endpoints for single predictions, batch cohort analysis, health diagnostics, and metrics.
3. **Frontend Dashboard**: A responsive dark-mode slate/indigo interface utilizing pure HTML5, CSS3, and ES6 Javascript (zero-dependency).
4. **GitOps CD**: ArgoCD automatically tracks changes on the remote branch `cicd` under the `k8s/` directory and synchronizes manifests onto the Kubernetes cluster.

---

## 📋 Dataset Schema & Feature Dictionary

The pipeline consumes the following patient features:

| Feature | Description | Unit / Range |
| :--- | :--- | :--- |
| **Pregnancies** | Number of times pregnant | 0 - 20 |
| **Glucose** | Plasma glucose concentration at 2 hours in an oral glucose tolerance test | 50 - 200 mg/dL |
| **BloodPressure** | Diastolic blood pressure | 40 - 122 mmHg |
| **SkinThickness** | Triceps skin fold thickness | 0 - 99 mm |
| **Insulin** | 2-Hour serum insulin | 0 - 900 mu U/ml |
| **BMI** | Body mass index (weight in kg/(height in m)²) | 15 - 70 |
| **DiabetesPedigreeFunction** | Diabetes pedigree function (genetic score) | 0.08 - 3.00 |
| **Age** | Patient age in years | 21 - 120 |

---

## 🛠️ Project Structure

```
.
├── .github/                  # Removed GitHub Actions CI as requested
├── artifacts/                # Generated datasets, metrics, and validation reports
│   ├── metrics.json          # Precision, Recall, Accuracy, F1-Score, AUC
│   └── validation_report.yaml# Data schema validation details
├── frontend/                 # Zero-dependency UI
│   ├── index.html            # Patient Profile Input & Analyzer
│   ├── about.html            # Clinical specifications and features
│   ├── style.css             # Premium Slate/Indigo Dark Theme styling
│   └── script.js             # Form handling & async metric updates
├── k8s/                      # Kubernetes & GitOps Manifests
│   ├── namespace.yaml        # isolated diabetes-mlops workspace
│   ├── serviceaccount.yaml   # RBAC settings
│   ├── inference.yaml        # KServe InferenceService config
│   └── application.yaml      # ArgoCD Application configuration
├── models/                   # Serialized ML models
│   └── diabetes_model.pkl    # Best trained estimator
├── src/                      # Source codebase
│   ├── components/           # Pipeline components
│   │   ├── data_ingestion.py # Raw data splits and synthetic fallback
│   │   ├── data_validation.py# Nulls, type, and column verification
│   │   ├── data_transformation.py # Standardization / scaling
│   │   ├── model_trainer.py  # Model hyperparameter tuning
│   │   └── model_evaluation.py # Save accuracy, precision, recall
│   ├── pipeline/             # Executable pipelines
│   │   ├── training_pipeline.py # Training orchestration wrapper
│   │   └── prediction_pipeline.py # Inference wrapper
│   ├── exception.py          # Custom error handlers
│   ├── logger.py             # Log writers
│   └── utils.py              # Serializers, file handlers, grid-search
├── tests/                    # Pipeline validation test suites
│   └── test_pipeline.py      # Health, prediction, and validation tests
├── Dockerfile                # Production multi-stage app runner
├── docker-compose.yml        # Local runner with Prometheus & Grafana monitoring
├── params.yaml               # Model parameters & paths
├── requirements.txt          # Package requirements
├── train.py                  # Entry execution script
└── README.md                 # Project README
```

---

## 🚀 Local Setup & Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Pipeline Training & Evaluation
```bash
python train.py
```
This performs data ingestion, split, schema validation, feature transformation (StandardScaler), model tuning (Logistic Regression, Random Forest, XGBoost), selects the best estimator, and outputs evaluation metrics to `artifacts/metrics.json`.

### 3. Run unit tests
```bash
pytest
```

### 4. Run FastAPI app locally
```bash
uvicorn app:app --reload --port 8000
```
Open `http://localhost:8000` to access the interactive web dashboard.

---

## 🐳 Docker Deployment

To spin up the application along with Prometheus monitoring:
```bash
docker-compose up --build
```
- **Web App/API**: `http://localhost:8000`
- **Prometheus Scraper**: `http://localhost:9090`
- **Grafana Dashboard**: `http://localhost:3000` (Default password: `admin`)
