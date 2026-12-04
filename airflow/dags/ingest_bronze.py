"""Ingesta: dataset de Kaggle (o CSV locales) -> Bronze.

Agrega a bronze.passenger_satisfaction_train y _test los pasajeros (por id) que todavía
no estén; nunca borra ni modifica filas existentes, así que re-ejecutarlo no duplica nada.
Así la carga de Bronze deja de depender de que Postgres se inicialice con un volumen nuevo.

Parámetro source:
- "kaggle" (por defecto): descarga el dataset; si no hay credenciales o falla,
  usa los CSV locales de Dockerfiles/datasets.
- "local": usa directamente los CSV locales.
"""

import os

import pendulum
from airflow.sdk import Param, dag, task

ML_PYTHON = os.environ.get("ML_PYTHON", "/opt/ml-venv/bin/python")


@dag(
    dag_id="ingest_bronze",
    schedule=None,
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    params={
        "source": Param(
            "kaggle",
            enum=["kaggle", "local"],
            description="Origen de los CSV: Kaggle (con respaldo local) o solo locales",
        )
    },
    tags=["ingesta", "bronze"],
)
def ingest_bronze():
    # Las funciones corren en el venv del pipeline (sin Airflow): deben ser autocontenidas
    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def resolve_source(source: str) -> str:
        from pipeline.ingestion import resolve_source

        return str(resolve_source(source))

    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def load_bronze(csv_dir: str) -> dict:
        from pipeline.database import Database
        from pipeline.ingestion import load_bronze

        return load_bronze(Database(), csv_dir)

    load_bronze(resolve_source("{{ params.source }}"))


ingest_bronze()
