"""Ejecuta el pipeline medallion completo: bronze -> silver -> gold -> modelo.

    python -m pipeline.run

Cada etapa es un método independiente que lee su entrada de Postgres o de
artifacts_dir (no de memoria), para que un orquestador como Airflow pueda
ejecutarlas como tareas separadas:

    pipeline = MedallionPipeline(Database(), Path("artifacts"))
    pipeline.bronze_to_silver()
    pipeline.silver_to_gold()
    pipeline.train_and_evaluate()
    run_id = pipeline.register_model()
    pipeline.promote_if_better(run_id)
"""

import json
import os
from pathlib import Path

import joblib
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from pipeline.cleaning import DataCleaner
from pipeline.config import FEATURES, ID_COLUMN, TABLES, TARGET
from pipeline.database import Database
from pipeline.features import FeatureBuilder
from pipeline.s3 import S3Uploader
from pipeline.training import SatisfactionClassifier, build_inference_pipeline

EXPERIMENT = "passenger_satisfaction"

# Alias de MLflow que apunta a la versión del modelo que debe usar la inferencia
CHAMPION_ALIAS = "champion"
# Métrica (registrada en MLflow) con la que se decide si una versión nueva reemplaza al champion
PROMOTION_METRIC = "test_fbeta_0.5"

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
    promote_if_better mueve el alias champion a esa versión si mejora PROMOTION_METRIC.
    """

    def __init__(self, db: Database, artifacts_dir: Path, s3_uploader: S3Uploader | None = None):
        self.db = db
        self.artifacts_dir = Path(artifacts_dir)
        self.s3_uploader = s3_uploader or S3Uploader()

    @classmethod
    def from_env(cls) -> "MedallionPipeline":
        """Pipeline con la base y la carpeta de artefactos definidas por variables de entorno."""
        return cls(Database(), Path(os.environ.get("ARTIFACTS_DIR", "artifacts")))

    def run(self) -> dict:
        self.bronze_to_silver()
        self.silver_to_gold()
        metrics = self.train_and_evaluate()
        run_id = self.register_model()
        if run_id:
            self.promote_if_better(run_id)
        return metrics

    def bronze_to_silver(self) -> dict[str, int]:
        """Ajusta DataCleaner solo con train, limpia ambos splits y los escribe en silver."""
        bronze = self._read("bronze", order_by="raw_id")

        cleaner = DataCleaner().fit(bronze["train"])
        silver = {split: cleaner.transform(df) for split, df in bronze.items()}

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        cleaner_path = self.artifacts_dir / CLEANER_FILE
        joblib.dump(cleaner, cleaner_path)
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

        cleaner_path = self.artifacts_dir / CLEANER_FILE
        model_path = self.artifacts_dir / MODEL_FILE
        metrics_path = self.artifacts_dir / METRICS_FILE

        joblib.dump(
            {
                "cleaner": joblib.load(cleaner_path),
                "builder": FeatureBuilder(),
                "classifier": classifier,
            },
            model_path,
        )
        metrics_path.write_text(json.dumps(metrics, indent=2))
        return metrics

    def register_model(self) -> str | None:
        """Registra en MLflow el modelo completo (limpieza + features + clasificador).

        El modelo registrado recibe datos crudos de bronze y devuelve la predicción,
        así la inferencia no necesita aplicar transformaciones a mano.
        Devuelve el run_id de MLflow.
        """
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not tracking_uri:
            print("MLFLOW_TRACKING_URI no está definido: no se registra el experimento")
            return None

        # Cargar las tres piezas ya entrenadas
        artefactos = joblib.load(self.artifacts_dir / MODEL_FILE)
        classifier = artefactos["classifier"]

        # Encadenarlas en un único Pipeline (no se vuelve a entrenar nada)
        modelo_completo = build_inference_pipeline(artefactos["cleaner"], artefactos["builder"], classifier)

        metrics = json.loads((self.artifacts_dir / METRICS_FILE).read_text())
        flat_metrics = {
            f"{split}_{name}": float(value)
            for split, values in metrics.items()
            for name, value in values.items()
        }

        # Ejemplo de entrada: datos crudos de bronze, sin el target
        sample = self.db.read("bronze", TABLES["train"], order_by="raw_id", limit=20)
        sample = sample.drop(columns=[TARGET, "raw_id"])
        signature = infer_signature(sample, modelo_completo.predict(sample))

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run() as run:
            mlflow.log_params(classifier.logged_params())
            mlflow.log_metrics(flat_metrics)
            # (D) Registrar el modelo completo
            mlflow.sklearn.log_model(
                modelo_completo,
                name="satisfaction_model",
                signature=signature,
                input_example=sample,
                serialization_format="cloudpickle",
                registered_model_name=EXPERIMENT,
            )
            # Se mantiene mientras predictions.py lo siga usando
            mlflow.log_artifact(self.artifacts_dir / MODEL_FILE)
            print(f"Experimento {EXPERIMENT} registrado en {tracking_uri}")

            # Subir artefactos a S3 posterior a la ejecución y registro exitoso de MLflow
            cleaner_path = self.artifacts_dir / CLEANER_FILE
            model_path = self.artifacts_dir / MODEL_FILE
            metrics_path = self.artifacts_dir / METRICS_FILE

            self.s3_uploader.upload_file(cleaner_path)
            self.s3_uploader.upload_file(model_path)
            self.s3_uploader.upload_file(metrics_path)

            return run.info.run_id

    def promote_if_better(self, run_id: str) -> bool:
        """Asigna el alias champion a la versión registrada por run_id si supera al champion actual.

        Compara PROMOTION_METRIC de ambas corridas; si todavía no hay champion, la
        versión nueva lo es. En caso de empate se mantiene el champion actual.
        Devuelve True si se movió el alias.
        """
        client = MlflowClient(os.environ["MLFLOW_TRACKING_URI"])
        versions = client.search_model_versions(f"name='{EXPERIMENT}' and run_id='{run_id}'")
        if not versions:
            raise ValueError(f"No hay una versión de {EXPERIMENT} registrada por la corrida {run_id}")
        candidate = versions[0]
        candidate_score = client.get_run(run_id).data.metrics[PROMOTION_METRIC]

        try:
            champion = client.get_model_version_by_alias(EXPERIMENT, CHAMPION_ALIAS)
        except MlflowException:
            champion = None

        if champion is not None:
            champion_score = client.get_run(champion.run_id).data.metrics.get(PROMOTION_METRIC)
            print(
                f"{PROMOTION_METRIC}: versión {candidate.version} = {candidate_score:.5f}, "
                f"champion (versión {champion.version}) = {champion_score}"
            )
            if champion_score is not None and candidate_score <= champion_score:
                print(f"Se mantiene la versión {champion.version} como {CHAMPION_ALIAS}")
                return False
        else:
            print(f"No hay {CHAMPION_ALIAS}: la versión {candidate.version} pasa a serlo")

        client.set_registered_model_alias(EXPERIMENT, CHAMPION_ALIAS, candidate.version)
        print(f"Versión {candidate.version} promovida a {CHAMPION_ALIAS}")
        return True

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
    metrics = MedallionPipeline.from_env().run()
    print(json.dumps(metrics, indent=2))
