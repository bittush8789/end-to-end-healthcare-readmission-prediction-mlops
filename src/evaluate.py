import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, precision_recall_curve, auc

# Import local modules
from preprocessing import load_pipeline

def evaluate_best_model():
    print("Evaluating best model performance...")
    
    # Load model and preprocessor
    model_path = os.path.join("models", "best_model.joblib")
    preprocessor_path = os.path.join("models", "preprocessor.joblib")
    meta_path = os.path.join("models", "feature_metadata.joblib")
    
    if not (os.path.exists(model_path) and os.path.exists(preprocessor_path) and os.path.exists(meta_path)):
        raise FileNotFoundError("Model or preprocessor not trained yet. Run train.py first.")
        
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    meta = joblib.load(meta_path)
    
    # Load processed data
    data_path = os.path.join("data", "processed", "processed_patients.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Processed dataset not found: {data_path}")
        
    df = pd.read_csv(data_path)
    
    # Split features and target
    X = df.drop(columns=["patient_id", "name", "readmitted"])
    y = df["readmitted"]
    
    # Simple split to reconstruct a validation set
    from sklearn.model_selection import train_test_split
    _, X_val, _, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    X_val_processed = preprocessor.transform(X_val)
    
    # Predict
    y_pred = model.predict(X_val_processed)
    y_prob = model.predict_proba(X_val_processed)[:, 1]
    
    # Stats
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
    report = classification_report(y_val, y_pred, output_dict=True)
    
    # ROC curve
    fpr, tpr, _ = roc_curve(y_val, y_prob)
    roc_auc = auc(fpr, tpr)
    
    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(y_val, y_prob)
    
    # Set up artifacts folder
    artifacts_dir = os.path.join("d:\\Healthcare", "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)
    
    # Plot ROC curve
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC Curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Receiver Operating Characteristic - {meta['model_name']}")
    plt.legend(loc="lower right")
    roc_path = os.path.join(artifacts_dir, "roc_curve.png")
    plt.savefig(roc_path)
    plt.close()
    
    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_val, y_pred)
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["No Readmit", "Readmit"], rotation=45)
    plt.yticks(tick_marks, ["No Readmit", "Readmit"])
    
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], "d"),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
                 
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = os.path.join(artifacts_dir, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()
    
    # Save validation metrics JSON
    metrics_summary = {
        "model_name": meta["model_name"],
        "accuracy": report["accuracy"],
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1_score": report["1"]["f1-score"],
        "auc": roc_auc,
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        }
    }
    
    summary_path = os.path.join(artifacts_dir, "evaluation_metrics.json")
    with open(summary_path, "w") as f:
        json.dump(metrics_summary, f, indent=4)
        
    print(f"Evaluation complete! Metrics written to {summary_path}")
    print(f"ROC curve saved to {roc_path}")
    print(f"Confusion matrix saved to {cm_path}")

if __name__ == "__main__":
    evaluate_best_model()
