"""Entrenamiento: Bronze -> Silver -> Gold -> modelo registrado en MLflow.

Cada tarea ejecuta un paso de pipeline.run.MedallionPipeline en el venv del pipeline.
Los pasos se pasan datos por Postgres (silver, gold) y por la carpeta de artefactos
(cleaner.joblib, model.joblib, metrics.json), no por memoria.

    check_inputs -> bronze_to_silver -> silver_to_gold -> train_and_evaluate
                 -> register_model -> promote_if_better

promote_if_better asigna el alias "champion" a la versión nueva solo si supera al
champion actual en la métrica de promoción (ver pipeline/run.py).

max_active_runs=1: dos corridas a la vez se pisarían las tablas y los artefactos.
"""

import os
from datetime import timedelta

import pendulum
from airflow.sdk import dag, task

ML_PYTHON = os.environ.get("ML_PYTHON", "/opt/ml-venv/bin/python")


@dag(
    dag_id="train_passenger_satisfaction",
    schedule=None,
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 1,
        "retry_delay": timedelta(minutes=1),
        "execution_timeout": timedelta(minutes=30),
    },
    tags=["entrenamiento", "mlflow"],
)
def train_passenger_satisfaction():
    # Las funciones corren en el venv del pipeline (sin Airflow): deben ser autocontenidas

    @task.external_python(python=ML_PYTHON, expect_airflow=False, retries=0)
    def check_inputs() -> None:
        """Falla rápido si Bronze está vacío o MLflow no responde, antes de entrenar."""
        import os
        import urllib.request

        from pipeline.config import TABLES
        from pipeline.database import Database

        db = Database()
        for table in TABLES.values():
            if db.read("bronze", table, limit=1).empty:
                raise ValueError(f"bronze.{table} está vacía: ejecutar antes ingest_bronze")

        tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
        urllib.request.urlopen(f"{tracking_uri}/health", timeout=10)
        print(f"Bronze con datos y MLflow disponible en {tracking_uri}")

    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def bronze_to_silver() -> dict:
        from pipeline.run import MedallionPipeline

        return MedallionPipeline.from_env().bronze_to_silver()

    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def silver_to_gold() -> dict:
        from pipeline.run import MedallionPipeline

        return MedallionPipeline.from_env().silver_to_gold()

    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def train_and_evaluate() -> dict:
        from pipeline.run import MedallionPipeline

        return MedallionPipeline.from_env().train_and_evaluate()

    # Sin reintentos: un reintento registraría otra versión del modelo
    @task.external_python(python=ML_PYTHON, expect_airflow=False, retries=0)
    def register_model() -> str:
        from pipeline.run import MedallionPipeline

        return MedallionPipeline.from_env().register_model()

    # El argumento no puede llamarse run_id: Airflow reserva ese nombre para su contexto
    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def promote_if_better(mlflow_run_id: str) -> bool:
        from pipeline.run import MedallionPipeline

        return MedallionPipeline.from_env().promote_if_better(mlflow_run_id)

    registered_run_id = register_model()
    (
        check_inputs()
        >> bronze_to_silver()
        >> silver_to_gold()
        >> train_and_evaluate()
        >> registered_run_id
    )
    promote_if_better(registered_run_id)


train_passenger_satisfaction()
