import os
import mlflow
import pandas as pd

from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from api.schemas import PassengerInput, PredictionOutput

MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = "passenger_satisfaction"
MODEL_ALIAS = "champion"

mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient()

app = FastAPI(
    title="Passenger Satisfaction API",
    description="API de predicción de satisfacción de pasajeros",
    version="1.0.0"
)


@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionOutput)
def predict(passenger: PassengerInput):

    try:
        # 1. Obtener la versión asociada al alias champion
        version = client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias=MODEL_ALIAS
        )

        # 2. Recuperar el pipeline completo
        modelo = mlflow.sklearn.load_model(
            f"models:/{MODEL_NAME}/{version.version}"
        )

        # 3. Convertir los datos recibidos en un DataFrame
        X = pd.DataFrame([passenger.model_dump(by_alias=True)])
        X["arrival_delay_in_minutes"] = X["arrival_delay_in_minutes"].astype(float)

        # 4. Realizar la predicción
        prediccion = modelo.predict(X)

        # 5. Devolver el resultado
        return PredictionOutput(
            id=passenger.id,
            predicted_satisfaction=str(prediccion[0]),
            model_version=int(version.version)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        ) from e