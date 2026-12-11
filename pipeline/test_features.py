"""Pruebas unitarias de FeatureBuilder (silver -> gold)."""

import unittest

import pandas as pd

from pipeline.config import (
    FEATURES,
    ID_COLUMN,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    TARGET,
)
from pipeline.features import FeatureBuilder


def silver_de_ejemplo(con_target=True):
    """Dos pasajeros: uno no calificó ningún servicio (0) y el otro puso 4 en todos."""
    datos = {ID_COLUMN: [1, 2], "columna_extra": ["x", "y"]}
    for col in NUMERIC_FEATURES:
        datos[col] = [10.0, 20.0]
    for col in NOMINAL_FEATURES:
        datos[col] = ["a", "b"]
    for col in ORDINAL_FEATURES:
        datos[col] = [0, 4]
    if con_target:
        datos[TARGET] = ["satisfied", "not satisfied"]
    return pd.DataFrame(datos)


class TestFeatureBuilder(unittest.TestCase):

    def test_crea_indicadores_de_servicio_calificado(self):
        gold = FeatureBuilder().transform(silver_de_ejemplo())
        for col in ORDINAL_FEATURES:
            self.assertEqual(list(gold[f"{col}_rated"]), [0, 1])

    def test_deja_solo_id_features_y_target(self):
        gold = FeatureBuilder().transform(silver_de_ejemplo())
        self.assertEqual(list(gold.columns), [ID_COLUMN] + FEATURES + [TARGET])

    def test_funciona_sin_target(self):
        gold = FeatureBuilder().transform(silver_de_ejemplo(con_target=False))
        self.assertEqual(list(gold.columns), [ID_COLUMN] + FEATURES)


if __name__ == "__main__":
    unittest.main()