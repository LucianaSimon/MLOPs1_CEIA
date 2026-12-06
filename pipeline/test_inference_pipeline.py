"""Pruebas del Pipeline completo que se registra en MLflow (bronze crudo -> predicción)."""

import unittest

import numpy as np
import pandas as pd

from pipeline.cleaning import DataCleaner
from pipeline.config import (
    ARRIVAL_DELAY_COLUMN,
    DEPARTURE_DELAY_COLUMN,
    ID_COLUMN,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    TARGET,
)
from pipeline.features import FeatureBuilder
from pipeline.training import SatisfactionClassifier, build_inference_pipeline


def bronze_de_ejemplo(n=40, seed=0):
    """Datos inventados con la forma de bronze, con algunos faltantes en la demora de llegada."""
    rng = np.random.default_rng(seed)
    datos = {
        "raw_id": np.arange(n),
        ID_COLUMN: np.arange(1000, 1000 + n),
        DEPARTURE_DELAY_COLUMN: rng.integers(0, 90, n),
    }
    for col in NUMERIC_FEATURES:
        datos[col] = rng.uniform(0, 100, n)
    for col in NOMINAL_FEATURES:
        datos[col] = rng.choice(["a", "b", "c"], n)
    for col in ORDINAL_FEATURES:
        datos[col] = rng.integers(0, 6, n)
    datos[TARGET] = np.where(np.arange(n) % 2 == 0, "satisfied", "neutral or dissatisfied")
    df = pd.DataFrame(datos)
    df.loc[:4, ARRIVAL_DELAY_COLUMN] = np.nan
    return df


class TestInferencePipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Se entrena una sola vez, con datos chicos, igual que en el pipeline real
        bronze = bronze_de_ejemplo()
        cls.cleaner = DataCleaner().fit(bronze)
        cls.builder = FeatureBuilder()
        gold = cls.builder.transform(cls.cleaner.transform(bronze))
        cls.classifier = SatisfactionClassifier().fit(gold)
        cls.pipeline = build_inference_pipeline(cls.cleaner, cls.builder, cls.classifier)
        # Pasajeros "nuevos": datos crudos sin el target, como los que hay que predecir
        cls.nuevos = bronze_de_ejemplo(n=10, seed=1).drop(columns=[TARGET])

    def test_tiene_los_tres_pasos(self):
        pasos = [nombre for nombre, _ in self.pipeline.steps]
        self.assertEqual(pasos, ["cleaner", "features", "model"])

    def test_predice_sobre_datos_crudos_sin_target(self):
        prediccion = self.pipeline.predict(self.nuevos)
        self.assertEqual(len(prediccion), len(self.nuevos))
        self.assertTrue(set(prediccion) <= {"satisfied", "not satisfied"})

    def test_da_lo_mismo_que_aplicar_los_pasos_a_mano(self):
        a_mano = self.classifier.predict(
            self.builder.transform(self.cleaner.transform(self.nuevos))
        )
        self.assertEqual(list(self.pipeline.predict(self.nuevos)), list(a_mano))


if __name__ == "__main__":
    unittest.main()