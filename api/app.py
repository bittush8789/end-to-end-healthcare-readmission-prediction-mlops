import os
import json
import logging
from datetime import datetime, timedelta
from typing import List, Optional
from fastapi import FastAPI, Depends, HTTPException, status, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey, Date
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

# Import our ML predictor
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
try:
    from predict import ReadmissionPredictor
except ImportError:
    # Fallback import if directory structure differs during execution
    from src.predict import ReadmissionPredictor

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("HealthcareReadmissionAPI")

# Security setup
SECRET_KEY = os.getenv("JWT_SECRET", "super-secret-key-for-healthcare-readmission")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

import hashlib

def hash_password(password: str) -> str:
    salt = b"healthcare_secret_salt_value"
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 50000).hex()

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

# Database Setup
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./readmissions.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# DB Models
class DBPatient(Base):
    __tablename__ = "patients"
    patient_id = Column(String, primary_key=True, index=True)
    name = Column(String)
    age = Column(Integer)
    gender = Column(String)
    insurance_type = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)

class DBAdmission(Base):
    __tablename__ = "admissions"
    admission_id = Column(String, primary_key=True, index=True)
    patient_id = Column(String, ForeignKey("patients.patient_id"))
    diagnosis = Column(String)
    admission_date = Column(Date)
    discharge_date = Column(Date)
    length_of_stay = Column(Integer)

class DBPrediction(Base):
    __tablename__ = "predictions"
    prediction_id = Column(String, primary_key=True, index=True)
    patient_id = Column(String, ForeignKey("patients.patient_id"))
    probability = Column(Float)
    risk_level = Column(String)
    prediction_time = Column(DateTime, default=datetime.utcnow)

# Create tables
Base.metadata.create_all(bind=engine)

# Pydantic Schemas
class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    username: Optional[str] = None
    role: Optional[str] = None

class PatientDemographics(BaseModel):
    patient_id: str = Field(..., example="PAT-100001")
    name: str = Field("John Doe", example="John Doe")
    age: int = Field(..., ge=0, le=120)
    gender: str = Field(..., example="Male")
    race: str = Field(..., example="Caucasian")
    marital_status: str = Field(..., example="Married")

class AdmissionInfo(BaseModel):
    admission_type: str = Field(..., example="Emergency")
    admission_source: str = Field(..., example="Emergency Room")
    length_of_stay: int = Field(..., ge=1)
    discharge_disposition: str = Field(..., example="Discharged to Home")

class ClinicalInfo(BaseModel):
    primary_diagnosis: str = Field(..., example="Heart Failure")
    secondary_diagnosis: str = Field(..., example="Diabetes Complications")
    chronic_disease_count: int = Field(..., ge=0)
    diabetes: int = Field(..., ge=0, le=1)
    hypertension: int = Field(..., ge=0, le=1)
    heart_disease: int = Field(..., ge=0, le=1)
    bmi: float = Field(..., ge=10, le=60)

class HospitalUtilization(BaseModel):
    previous_admissions: int = Field(..., ge=0)
    emergency_visits: int = Field(..., ge=0)
    medication_count: int = Field(..., ge=1)

class FinancialInfo(BaseModel):
    insurance_type: str = Field(..., example="Medicare")
    coverage_status: str = Field(..., example="Fully Covered")

class PatientPredictionInput(BaseModel):
    demographics: PatientDemographics
    admission: AdmissionInfo
    clinical: ClinicalInfo
    utilization: HospitalUtilization
    financial: FinancialInfo

class SinglePredictionResponse(BaseModel):
    patient_id: str
    readmission_probability: float
    risk_level: str
    readmitted: int
    explanations: List[dict]

# Mock Users database
USERS_DB = {
    "admin": {
        "username": "admin",
        "hashed_password": hash_password("admin123"),
        "role": "admin"
    },
    "clinician": {
        "username": "clinician",
        "hashed_password": hash_password("clinical123"),
        "role": "clinician"
    }
}

# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Auth helpers
def get_user(username: str):
    if username in USERS_DB:
        return USERS_DB[username]
    return None

def verify_password(plain_password, hashed_password):
    return hash_password(plain_password) == hashed_password

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

async def get_current_user(token: str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        role: str = payload.get("role")
        if username is None:
            raise credentials_exception
        token_data = TokenData(username=username, role=role)
    except JWTError:
        raise credentials_exception
    user = get_user(token_data.username)
    if user is None:
        raise credentials_exception
    return user

def require_role(allowed_roles: List[str]):
    def dependency(current_user: dict = Depends(get_current_user)):
        if current_user["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Operation not permitted for this role"
            )
        return current_user
    return dependency

# App initialization
app = FastAPI(
    title="Healthcare Patient Readmission Platform API",
    description="API for predicting 30-day patient readmission risk and explainability using SHAP",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Predictor instance
predictor = None
try:
    predictor = ReadmissionPredictor()
    logger.info("Successfully loaded ML Predictor and Best Model.")
except Exception as e:
    logger.warning(f"ML Predictor failed to load initially (model may not be trained yet): {e}")

@app.post("/token", response_model=Token)
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    user = get_user(form_data.username)
    if not user or not verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user["username"], "role": user["role"]},
        expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}

@app.post("/predict", response_model=SinglePredictionResponse)
async def predict_risk(
    payload: PatientPredictionInput,
    db: Session = Depends(get_db)
):
    global predictor
    if predictor is None:
        try:
            predictor = ReadmissionPredictor()
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Predictive model is not available: {e}"
            )
            
    # Flatten fields for model consumption
    raw_patient = {
        "age": payload.demographics.age,
        "gender": payload.demographics.gender,
        "race": payload.demographics.race,
        "marital_status": payload.demographics.marital_status,
        "admission_type": payload.admission.admission_type,
        "admission_source": payload.admission.admission_source,
        "length_of_stay": payload.admission.length_of_stay,
        "discharge_disposition": payload.admission.discharge_disposition,
        "primary_diagnosis": payload.clinical.primary_diagnosis,
        "secondary_diagnosis": payload.clinical.secondary_diagnosis,
        "chronic_disease_count": payload.clinical.chronic_disease_count,
        "diabetes": payload.clinical.diabetes,
        "hypertension": payload.clinical.hypertension,
        "heart_disease": payload.clinical.heart_disease,
        "bmi": payload.clinical.bmi,
        "previous_admissions": payload.utilization.previous_admissions,
        "emergency_visits": payload.utilization.emergency_visits,
        "medication_count": payload.utilization.medication_count,
        "insurance_type": payload.financial.insurance_type,
        "coverage_status": payload.financial.coverage_status
    }
    
    try:
        prediction_res = predictor.predict_single(raw_patient)
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference pipeline execution error: {e}"
        )
        
    # Log patient, admission and prediction to DB
    # Save patient
    db_pat = db.query(DBPatient).filter(DBPatient.patient_id == payload.demographics.patient_id).first()
    if not db_pat:
        db_pat = DBPatient(
            patient_id=payload.demographics.patient_id,
            name=payload.demographics.name,
            age=payload.demographics.age,
            gender=payload.demographics.gender,
            insurance_type=payload.financial.insurance_type
        )
        db.add(db_pat)
        
    # Save admission
    admission_id = f"ADM-{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    db_adm = DBAdmission(
        admission_id=admission_id,
        patient_id=payload.demographics.patient_id,
        diagnosis=payload.clinical.primary_diagnosis,
        admission_date=datetime.utcnow().date() - timedelta(days=payload.admission.length_of_stay),
        discharge_date=datetime.utcnow().date(),
        length_of_stay=payload.admission.length_of_stay
    )
    db.add(db_adm)
    
    # Save prediction
    prediction_id = f"PRD-{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    db_pred = DBPrediction(
        prediction_id=prediction_id,
        patient_id=payload.demographics.patient_id,
        probability=prediction_res["readmission_probability"],
        risk_level=prediction_res["risk_level"]
    )
    db.add(db_pred)
    
    db.commit()
    
    return {
        "patient_id": payload.demographics.patient_id,
        "readmission_probability": prediction_res["readmission_probability"],
        "risk_level": prediction_res["risk_level"],
        "readmitted": prediction_res["readmitted"],
        "explanations": prediction_res["explanations"]
    }

@app.post("/batch_predict", response_model=List[SinglePredictionResponse])
async def batch_predict(
    payload: List[PatientPredictionInput],
    db: Session = Depends(get_db)
):
    results = []
    for item in payload:
        res = await predict_risk(item, db)
        results.append(res)
    return results

@app.get("/patients")
async def list_patients(
    db: Session = Depends(get_db)
):
    patients = db.query(DBPatient).all()
    return patients

@app.get("/predictions")
async def prediction_history(
    db: Session = Depends(get_db)
):
    predictions = db.query(DBPrediction).order_by(DBPrediction.prediction_time.desc()).all()
    return predictions

@app.get("/metrics")
async def model_metrics():
    metrics_path = os.path.join("d:\\Healthcare", "artifacts", "evaluation_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f)
            
    # Try local metrics file from training
    train_metrics_path = os.path.join("models", "metrics.json")
    if os.path.exists(train_metrics_path):
        with open(train_metrics_path, "r") as f:
            return json.load(f)
            
    return {
        "model_name": "No model loaded",
        "recall": 0.0,
        "f1_score": 0.0,
        "accuracy": 0.0,
        "auc": 0.0,
        "status": "Awaiting initial training run."
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "model_loaded": predictor is not None
    }

from fastapi.responses import HTMLResponse

@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    dashboard_path = os.path.join("d:\\Healthcare", "dashboard", "index.html")
    if os.path.exists(dashboard_path):
        with open(dashboard_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h3>Dashboard static file not found.</h3>"

