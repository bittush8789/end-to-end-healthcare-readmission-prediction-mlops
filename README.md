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
 GitHub Actions CI (Runs Tests & S3 Push)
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
 FastAPI Backend (api.py) ◄──► HTML/CSS/JS Frontend
```

1. **Model Versioning (DVC)**: Pipelines are orchestrated using `dvc.yaml` and parameterized using `params.yaml`. Model and preprocessing artifacts are tracked using DVC.
2. **GitHub Actions (CI)**: Automatically triggers on commit push, tests the code, trains the model, pushes weights to AWS S3, and commits update manifests.
3. **ArgoCD (CD)**: Automatically tracks changes on the remote branch `cicd` under the `k8s/` and `argocd/` directories and synchronizes manifests onto the Kubernetes cluster.
4. **KServe**: Serves the model using an `InferenceService` configuration.
5. **FastAPI Backend & Frontend**: Exposes prediction, health, and monitoring endpoints, serving the web dashboard.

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
├── .github/workflows/        # CI workflows
│   └── mlops-pipeline.yaml   # AWS S3 model push and inference config updater
├── argocd/                   # ArgoCD GitOps Application Setup
│   └── application.yaml      # Tracks repo and syncs manifests to Kubernetes
├── artifacts/                # Generated datasets, metrics, and validation reports
│   ├── metrics.json          # Precision, Recall, Accuracy, F1-Score, AUC
│   └── validation_report.yaml# Data schema validation details
├── frontend/                 # Zero-dependency UI
│   ├── index.html            # Patient Profile Input & Analyzer
│   ├── about.html            # Clinical specifications and features
│   ├── style.css             # Premium Slate/Indigo Dark Theme styling
│   └── script.js             # Form handling & async metric updates
├── k8s/                      # Kubernetes & KServe Manifests
│   ├── namespace.yaml        # isolated diabetes-mlops workspace
│   ├── serviceaccount.yaml   # RBAC settings
│   └── inference.yaml        # KServe InferenceService config with storageUri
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
├── generate_data.py          # Data ingestion launcher script
├── train.py                  # Entry execution script
└── README.md                 # Project README
```

---

## 🚀 MLOps Tools Step-by-Step Guide

Here are the step-by-step instructions for running and managing each tool in our MLOps lifecycle:

### 1. Data & Model Versioning (DVC)
DVC tracks raw datasets, standard scaling metrics, and trained model files without bloating git.
* **Initialize DVC**:
  ```bash
  dvc init
  ```
* **Run Pipeline Stages**:
  The stages are defined inside `dvc.yaml`. Execute the pipeline end-to-end:
  ```bash
  dvc repro
  ```
* **Verify Pipeline DAG Structure**:
  ```bash
  dvc dag
  ```

### 2. Cloud Model Storage (AWS S3)
The trained classifier is pushed to an AWS S3 bucket to be served by KServe.
* **Setup AWS Credentials**:
  Make sure you configure AWS CLI with read/write permissions:
  ```bash
  aws configure
  ```
* **Manually Push Model to S3**:
  ```bash
  aws s3 cp models/diabetes_model.pkl s3://churn-model-bucket-cicd-abhi/models/diabetes_model.pkl
  ```

### 3. Continuous Integration (GitHub Actions)
Our automated workflow (.github/workflows/mlops-pipeline.yaml) triggers on code pushes.
* **Configure GitHub Secrets**:
  Add the following secrets under your GitHub repository settings (`Settings -> Secrets and Variables -> Actions`):
  * `AWS_ACCESS_KEY_ID`: AWS Access Key ID.
  * `AWS_SECRET_ACCESS_KEY`: AWS Secret Access Key.
* **Action Steps Carried Out**:
  1. Installs dependencies.
  2. Ingests data (`python generate_data.py`) and trains models (`python train.py`).
  3. Uploads the output artifact directly to AWS S3.
  4. Updates the target KServe storage configuration in `k8s/inference.yaml` using regex replacement.
  5. Commits and pushes changes back to the remote `cicd` branch.

### 4. Containerization (Docker & Docker Compose)
Used to bundle our API and setup local monitoring tools.
* **Build App Container Image**:
  ```bash
  docker build -t diabetes-predictor:latest .
  ```
* **Run App with Monitoring Stack (Prometheus & Grafana)**:
  ```bash
  docker-compose up --build -d
  ```
* **View running containers**:
  ```bash
  docker ps
  ```

### 5. GitOps Delivery (ArgoCD)
ArgoCD pulls configuration states from the repository and syncs them automatically to Kubernetes.
* **Install ArgoCD Application**:
  Apply our ArgoCD Application manifest:
  ```bash
  kubectl apply -f argocd/application.yaml
  ```
* **Force Sync Application**:
  You can sync the deployment manually via CLI:
  ```bash
  argocd app sync churn-model
  ```

### 6. Kubernetes Serving (KServe)
Handles container scheduling and deployment scaling using the custom KServe wrapper.
* **Create Isolated Namespace**:
  ```bash
  kubectl apply -f k8s/namespace.yaml
  ```
* **Deploy Service Accounts**:
  ```bash
  kubectl apply -f k8s/serviceaccount.yaml
  ```
* **Deploy KServe Predictor Service**:
  ```bash
  kubectl apply -f k8s/inference.yaml
  ```
* **Check Deployment Status**:
  ```bash
  kubectl get inferenceservice -n diabetes-mlops
  ```

### 7. Performance Monitoring (Prometheus & Grafana)
Scrapes model diagnostics and metrics from the FastAPI endpoint `/metrics`.
* **Access Prometheus**:
  Open `http://localhost:9090` and query metrics such as `diabetes_predictions_total` or `diabetes_inference_latency_seconds_count`.
* **Access Grafana**:
  Open `http://localhost:3000` (Default Credentials: `admin` / `admin`). Set up Prometheus as a Data Source and build interactive dashboard graphs.

---

## 🧪 Testing Verification

Run the unit test suite locally:
```bash
pytest
```
All endpoints and components will be tested.
