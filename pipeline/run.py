"""Ejecuta el pipeline medallion completo: bronze -> silver -> gold -> modelo.

    python -m pipeline.run

Cada etapa es un método independiente que lee su entrada de Postgres o de
artifacts_dir (no de memoria), para que un orquestador como Airflow pueda
ejecutarlas como tareas separadas:

    pipeline = MedallionPipeline(Database(), Path("artifacts"))
    pipeline.bronze_to_silver()
    pipeline.silver_to_gold()
    pipeline.train_and_evaluate()
    pipeline.register_model()
"""

import json
import os
from pathlib import Path

import joblib
import mlflow
from mlflow.models import infer_signature

from pipeline.cleaning import DataCleaner
from pipeline.config import FEATURES, ID_COLUMN, TABLES
from pipeline.database import Database
from pipeline.features import FeatureBuilder
from pipeline.training import SatisfactionClassifier

EXPERIMENT = "passenger_satisfaction"

CLEANER_FILE = "cleaner.joblib"
MODEL_FILE = "model.joblib"
METRICS_FILE = "metrics.json"


class MedallionPipeline:
    """Lee bronze, escribe silver y gold, entrena el modelo y guarda los artefactos.

    Artefactos en artifacts_dir:
    - cleaner.joblib: DataCleaner ajustado con train; pasa de bronze_to_silver
      a train_and_evaluate.
    - model.joblib: DataCleaner (con las medianas de train), FeatureBuilder y
      SatisfactionClassifier entrenado, para aplicar sobre datos nuevos de bronze.
    - metrics.json: métricas de validación cruzada y de test.

    Si MLFLOW_TRACKING_URI está definido, register_model registra la corrida como
    un experimento: hiperparámetros del Random Forest, métricas y el modelo.
    """

    def __init__(self, db: Database, artifacts_dir: Path):
        self.db = db
        self.artifacts_dir = Path(artifacts_dir)

    def run(self) -> dict:
        self.bronze_to_silver()
        self.silver_to_gold()
        metrics = self.train_and_evaluate()
        self.register_model()
        return metrics

    def bronze_to_silver(self) -> dict[str, int]:
        """Ajusta DataCleaner solo con train, limpia ambos splits y los escribe en silver."""
        bronze = self._read("bronze", order_by="raw_id")

        cleaner = DataCleaner().fit(bronze["train"])
        silver = {split: cleaner.transform(df) for split, df in bronze.items()}

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(cleaner, self.artifacts_dir / CLEANER_FILE)
        return self._write("silver", silver)

    def silver_to_gold(self) -> dict[str, int]:
        """Construye las features de ambos splits y los escribe en gold."""
        builder = FeatureBuilder()
        silver = self._read("silver", order_by=ID_COLUMN)
        gold = {split: builder.transform(df) for split, df in silver.items()}
        return self._write("gold", gold)

    def train_and_evaluate(self) -> dict:
        """Valida, entrena con gold train, evalúa con gold test y guarda los artefactos."""
        gold = self._read("gold", order_by=ID_COLUMN)
        classifier = SatisfactionClassifier()

        metrics = {"cross_validation": classifier.cross_validate(gold["train"])}
        classifier.fit(gold["train"])
        metrics["test"] = classifier.evaluate(gold["test"])

        joblib.dump(
            {
                "cleaner": joblib.load(self.artifacts_dir / CLEANER_FILE),
                "builder": FeatureBuilder(),
                "classifier": classifier,
            },
            self.artifacts_dir / MODEL_FILE,
        )
        (self.artifacts_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2))
        return metrics

    def register_model(self) -> str | None:
        """Registra parámetros, métricas y modelo en MLflow. Devuelve el run_id de MLflow."""
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not tracking_uri:
            print("MLFLOW_TRACKING_URI no está definido: no se registra el experimento")
            return None

        classifier = joblib.load(self.artifacts_dir / MODEL_FILE)["classifier"]
        metrics = json.loads((self.artifacts_dir / METRICS_FILE).read_text())

        sample = self.db.read("gold", TABLES["train"], order_by=ID_COLUMN, limit=20)
        signature = infer_signature(sample[FEATURES], classifier.predict(sample))
        flat_metrics = {
            f"{split}_{name}": float(value)
            for split, values in metrics.items()
            for name, value in values.items()
        }

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run() as run:
            mlflow.log_params(classifier.logged_params())
            mlflow.log_metrics(flat_metrics)
            mlflow.sklearn.log_model(
                classifier.pipeline,
                name="satisfaction_model",
                signature=signature,
                input_example=sample[FEATURES],
                serialization_format="cloudpickle",
                registered_model_name=EXPERIMENT,
            )
            mlflow.log_artifact(self.artifacts_dir / MODEL_FILE)
            print(f"Experimento {EXPERIMENT} registrado en {tracking_uri}")
            return run.info.run_id

    def _read(self, schema: str, order_by: str) -> dict:
        return {
            split: self.db.read(schema, table, order_by=order_by)
            for split, table in TABLES.items()
        }

    def _write(self, schema: str, data: dict) -> dict[str, int]:
        rows = {}
        for split, df in data.items():
            self.db.write(df, schema, TABLES[split])
            rows[split] = len(df)
            print(f"{schema}.{TABLES[split]}: {len(df)} filas")
        return rows


if __name__ == "__main__":
    artifacts_dir = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
    metrics = MedallionPipeline(Database(), artifacts_dir).run()
    print(json.dumps(metrics, indent=2))
