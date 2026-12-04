"""DAG de prueba de la infraestructura de Airflow.

Verifica que:
- el scheduler ejecuta tareas comunes (entorno de Airflow);
- @task.external_python corre en el venv del pipeline (/opt/ml-venv);
- desde ese venv se importa el paquete pipeline y se lee Bronze en Postgres.
"""

import os

import pendulum
from airflow.sdk import dag, task

ML_PYTHON = os.environ.get("ML_PYTHON", "/opt/ml-venv/bin/python")


@dag(
    dag_id="smoke_test",
    schedule=None,
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    tags=["infra"],
)
def smoke_test():
    @task
    def airflow_environment() -> str:
        import sys

        print(f"Python de Airflow: {sys.executable} ({sys.version.split()[0]})")
        return sys.executable

    # El venv no tiene Airflow instalado: la función debe ser autocontenida
    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def ml_environment() -> dict:
        import sys

        import mlflow
        import sklearn

        from pipeline.database import Database

        db = Database()
        counts = {
            table: len(db.read("bronze", table))
            for table in ("passenger_satisfaction_train", "passenger_satisfaction_test")
        }
        print(f"Python del pipeline: {sys.executable}")
        print(f"scikit-learn {sklearn.__version__}, mlflow {mlflow.__version__}")
        print(f"Filas en bronze: {counts}")
        return counts

    airflow_environment() >> ml_environment()


smoke_test()
