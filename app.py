"""API FastAPI exposant la fonction predict du modèle de churn."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="Churn Prediction API")

try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    model = None
    print(f"ERREUR : impossible de charger le modèle ({e})")


class Features(BaseModel):
    CreditScore: float
    Gender: float
    Age: float
    Tenure: float
    Balance: float
    NumOfProducts: float
    HasCrCard: float
    IsActiveMember: float
    EstimatedSalary: float


@app.get("/")
def root():
    return {"message": "API de prédiction du churn. Voir /docs"}


@app.post("/predict")
def predict_route(features: Features):
    """Prédit si un client va quitter la banque (1) ou rester (0)."""
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    try:
        row = list(features.model_dump().values())
        prediction = predict(model, [row])[0]
        return {"prediction": int(prediction)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")
