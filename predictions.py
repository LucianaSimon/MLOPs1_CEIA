import mlflow
import pandas as pd
import os

from mlflow.tracking import MlflowClient
from pipeline.database import Database


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

MLFLOW_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)
MODEL_NAME = "passenger_satisfaction"
MODEL_ALIAS = "champion"

mlflow.set_tracking_uri(MLFLOW_URI)


# ============================================================
# 2. RECUPERAR PIPELINE COMPLETO DESDE MLFLOW
# ============================================================

client = MlflowClient()

version = client.get_model_version_by_alias(
    name=MODEL_NAME,
    alias=MODEL_ALIAS
)

print("Versión del modelo:", version.version)
print("ID del entrenamiento:", version.run_id)

# Recuperar pipeline completo de inferencia
modelo = mlflow.sklearn.load_model(
    f"models:/{MODEL_NAME}/{version.version}"
)

print("Pipeline completo recuperado correctamente")

# ============================================================
# 3. LEER PASAJEROS NUEVOS DESDE POSTGRESQL
# ============================================================

db = Database()

pasajeros = db.read(
    "bronze",
    "passenger_satisfaction_predict"
)

print("Pasajeros recuperados:", len(pasajeros))




# ============================================================
# 4. REALIZAR PREDICCIONES
# ============================================================

X = pasajeros.drop(columns=["raw_id"], errors="ignore")

predicciones = modelo.predict(X)

print("Predicciones realizadas:", len(predicciones))


# ============================================================
# 5. PREPARAR RESULTADOS
# ============================================================

resultados = pd.DataFrame({
    "id": pasajeros["id"].to_numpy(),
    "predicted_satisfaction": predicciones,
    "model_version": int(version.version)
})

print(resultados.head(10))


# ============================================================
# 6. GUARDAR PREDICCIONES EN POSTGRESQL
# ============================================================

db.write(
    resultados,
    "gold",
    "passenger_satisfaction_predictions"
)

print("Predicciones guardadas correctamente en PostgreSQL")