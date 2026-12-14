"""Pruebas unitarias de DataCleaner (bronze -> silver)."""

import unittest

import numpy as np
import pandas as pd

from pipeline.cleaning import DataCleaner
from pipeline.config import ARRIVAL_DELAY_COLUMN, DEPARTURE_DELAY_COLUMN, TARGET


class TestDataCleaner(unittest.TestCase):

    def setUp(self):
        # Train: demora de salida 0 -> llegadas 0 y 2 (mediana 1)
        #        demora de salida 30 -> llegadas 40 y 60 (mediana 50)
        self.train = pd.DataFrame({
            "raw_id": [1, 2, 3, 4],
            DEPARTURE_DELAY_COLUMN: [0, 0, 30, 30],
            ARRIVAL_DELAY_COLUMN: [0.0, 2.0, 40.0, 60.0],
            TARGET: ["satisfied", "neutral or dissatisfied", "satisfied", "satisfied"],
        })

    def test_imputa_con_la_mediana_de_train(self):
        cleaner = DataCleaner().fit(self.train)
        test = pd.DataFrame({
            DEPARTURE_DELAY_COLUMN: [0, 30],
            ARRIVAL_DELAY_COLUMN: [np.nan, np.nan],
        })
        resultado = cleaner.transform(test)
        self.assertEqual(list(resultado[ARRIVAL_DELAY_COLUMN]), [1.0, 50.0])

    def test_elimina_raw_id_y_renombra_el_target(self):
        resultado = DataCleaner().fit(self.train).transform(self.train)
        self.assertNotIn("raw_id", resultado.columns)
        self.assertNotIn("neutral or dissatisfied", set(resultado[TARGET]))
        self.assertIn("not satisfied", set(resultado[TARGET]))

    def test_funciona_sin_target(self):
        cleaner = DataCleaner().fit(self.train)
        sin_target = self.train.drop(columns=[TARGET])
        resultado = cleaner.transform(sin_target)
        self.assertEqual(len(resultado), len(sin_target))


if __name__ == "__main__":
    unittest.main()