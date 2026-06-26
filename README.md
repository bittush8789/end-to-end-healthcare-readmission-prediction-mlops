# Aegis Readmit - Healthcare Patient Readmission Prediction Platform

An AI-powered, production-grade platform designed to predict 30-day patient readmission risks using machine learning, explainable AI (SHAP), and a high-fidelity HTML/CSS/JS dashboard.

![Aegis Readmit Executive Dashboard](./photo/image.png)

---

## 🏥 Business Problem Statement

Hospital readmissions are highly costly and negatively impact patient outcomes. Care management teams need proactive tools to identify patients who are likely to return to the hospital shortly after their release.

This platform is built to solve these challenges by:
1. **Predicting Patient Readmission Risk**: Classifying whether a patient is likely to be readmitted within **30 days after discharge** (Target: `0` = No Readmission, `1` = Readmitted).
2. **Identifying High-Risk Patients**: Flagging high-risk patients before their scheduled discharge so clinicians can perform timely interventions.
3. **Reducing Readmission Rates**: Helping hospitals meet quality standards and avoid costly readmission penalties.
4. **Optimizing Resources**: Supporting care teams with key features and metrics to allocate hospital resources, post-discharge support, and home health care efficiently.

---

## 🎨 UI/UX Design Specifications

The platform is designed with a premium, professional healthcare SaaS aesthetic, maximizing performance and compatibility:
- **Zero-Dependency Architecture**: Crafted using pure HTML5, CSS3, and ES6 Javascript. Bypasses React, Tailwind, and other CDNs to ensure 100% offline functionality.
- **Harmonious Dark Theme**: Built on a curated Slate and Indigo palette (`#030712` background) with subtle glassmorphic panels for optimal clinical focus.
- **Adaptive Form Grids**: The clinical evaluator uses a responsive 3-column input layout that automatically collapses on smaller viewports, avoiding full-width input stretching.
- **Inline SVG Iconography**: Employs lightweight, crisp vector SVG medical icons instead of heavy image loads or emojis.
- **CSS-Powered Data Charts**: Interactive risk distribution meters and SHAP explanation timelines are rendered using pure CSS transition animations.

---

## 📋 Data Schema & Feature Dictionary

The pipeline consumes the following patient features grouped by clinical relevance:

### 1. Patient Demographics
- `patient_id`: Unique identifier (e.g., `PAT-100001`).
- `age`: Patient age in years.
- `gender`: Gender (`Male`, `Female`, `Other`).
- `race`: Patient race/ethnicity (`Caucasian`, `African American`, `Asian`, `Hispanic`, `Other`).
- `marital_status`: Marital status (`Married`, `Single`, `Divorced`, `Widowed`).

### 2. Admission Information
- `admission_type`: Admission status (`Emergency`, `Urgent`, `Elective`).
- `admission_source`: Origin of patient (`Emergency Room`, `Physician Referral`, `Clinic Referral`).
- `length_of_stay`: Duration of current stay in days.
- `discharge_disposition`: Discharge destination (`Discharged to Home`, `Discharged to Home Health Care`, `Transfer to SNF`, `Left AMA`).

### 3. Clinical Information
- `primary_diagnosis`: Primary ICD-10 mapped diagnosis.
- `secondary_diagnosis`: Secondary diagnosis.
- `chronic_disease_count`: Sum of pre-existing conditions.
- `diabetes` / `hypertension` / `heart_disease`: Binary clinical flags (`0` = No, `1` = Yes).
- `bmi`: Body Mass Index.

### 4. Hospital Utilization
- `previous_admissions`: Number of hospital stays in the past 12 months.
- `emergency_visits`: Number of ER visits in the past 12 months.
- `medication_count`: Count of unique medications prescribed at discharge.

### 5. Financial Information
- `insurance_type`: Primary insurer (`Medicare`, `Medicaid`, `Private`, `Self-Pay`).
- `coverage_status`: Coverage level (`Fully Covered`, `Partially Covered`, `Uncovered`).

---

## 🛠️ Project Structure

```
healthcare-readmission-platform/
├── data/                      # Data storage
│   ├── raw/                   # Raw patients.csv
│   └── processed/             # Engineered features
├── src/                       # Machine Learning codebase
│   ├── ingestion.py           # Data generation
│   ├── preprocessing.py       # ColumnTransformer scaling/encoding
│   ├── feature_engineering.py # Derived feature calculations
│   ├── train.py               # Model tuning & MLflow logs
│   ├── evaluate.py            # Diagnostic curves & metrics
│   └── predict.py             # Inference & SHAP explanations
├── models/                    # Serialized joblib pipelines & weights
├── api/
│   └── app.py                 # FastAPI backend router & DB models
├── dashboard/
│   └── index.html             # HTML/CSS/JS Dashboard SPA
├── monitoring/
│   └── prometheus.yml         # Prometheus scraping config
├── tests/
│   └── test_platform.py       # Pytest unit tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🚀 Local Setup & Quickstart

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Ingestion, Model Training, and Evaluation Pipelines
```bash
# Generate synthetic dataset
python src/ingestion.py

# Train models and choose the best performer by Recall
python src/train.py

# Evaluate model metrics and generate charts under artifacts/
python src/evaluate.py
```

### 3. Run FastAPI Application
```bash
python api/app.py
# Or using uvicorn directly:
uvicorn api.app:app --reload --port 8000
```
Visit `http://localhost:8000` in your web browser to open the interactive dashboard.

---

## 🧪 Verification & Test Suite

Run unit tests checking dataset properties, feature math, and health endpoints:
```bash
pytest tests/
```

---

## 🔌 API Endpoints Reference

All endpoints are public and do not require JWT authentication headers:

| Method | Endpoint | Description | Input Payload |
|:---|:---|:---|:---|
| **POST** | `/predict` | Predict 30-day readmission risk for a patient | Patient clinical features JSON |
| **POST** | `/batch_predict` | Predict risks for multiple patients in batch | JSON Array of patient profiles |
| **GET** | `/patients` | List all unique patient demographics logged | None |
| **GET** | `/predictions` | Fetch prediction history logs | None |
| **GET** | `/metrics` | Retrieve ML training validation metrics | None |
| **GET** | `/health` | Service health status check | None |

---

## 📈 Model Performance Summary (XGBoost)

Healthcare readmission tasks prioritize **Recall** (Sensitivity) to minimize false negative diagnoses (missing a high-risk patient is highly expensive). The current production model has been trained and evaluated with the following validation results:

- **Recall**: `56.18%`
- **F1 Score**: `57.14%`
- **ROC-AUC**: `71.98%`
- **Accuracy**: `68.75%`

---

## 🐳 Docker Compose Deployment

Spin up the entire stack including FastAPI, PostgreSQL, MLflow tracking server, Prometheus, and Grafana:

```bash
docker-compose up --build
```
- **Web App/API**: `http://localhost:8000`
- **MLflow Server**: `http://localhost:5000`
- **Prometheus Scraper**: `http://localhost:9090`
- **Grafana Dashboard**: `http://localhost:3000` (Default password: `admin`)
