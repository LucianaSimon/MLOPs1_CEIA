"""Inferencia por lotes: bronze.passenger_satisfaction_predict -> gold.passenger_satisfaction_predictions.

    count_passengers -> has_passengers -> run_predictions

Ejecuta predictions.py tal como está, en el venv del pipeline. El DAG solo orquesta:
qué modelo se usa y cómo se escriben los resultados lo decide predictions.py, así que
los cambios que se le hagan no requieren
tocar este DAG.

Si no hay pasajeros para predecir, has_passengers corta
el DAG y run_predictions queda como "skipped" en lugar de fallar.
"""

import os

import pendulum
from airflow.sdk import dag, task

ML_PYTHON = os.environ.get("ML_PYTHON", "/opt/ml-venv/bin/python")
PREDICTIONS_SCRIPT = "/opt/airflow/predictions.py"


@dag(
    dag_id="batch_predict",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1},
    tags=["inferencia"],
)
def batch_predict():
    # Corre en el venv del pipeline (sin Airflow): debe ser autocontenida
    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def count_passengers() -> int:
        from sqlalchemy import inspect

        from pipeline.database import Database

        db = Database()
        if not inspect(db.engine).has_table(
            "passenger_satisfaction_predict", schema="bronze"
        ):
            print("No existe bronze.passenger_satisfaction_predict")
            return 0
        count = len(db.read("bronze", "passenger_satisfaction_predict"))
        print(f"Pasajeros para predecir: {count}")
        return count

    @task.short_circuit
    def has_passengers(count: int) -> bool:
        return count > 0

    # Hereda las variables de entorno del contenedor (POSTGRES_*, MLFLOW_TRACKING_URI, PYTHONPATH)
    @task.bash
    def run_predictions() -> str:
        return f'"{ML_PYTHON}" {PREDICTIONS_SCRIPT}'

    has_passengers(count_passengers()) >> run_predictions()


batch_predict()
