"""Origen -> Bronze: descarga el dataset de Kaggle (o usa los CSV locales) y lo carga en Bronze.

    python -m pipeline.ingestion                 # intenta Kaggle, si falla usa los CSV locales
    python -m pipeline.ingestion --source local  # solo CSV locales

Dataset: https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction

Credenciales de Kaggle (opcionales): variables KAGGLE_USERNAME y KAGGLE_KEY, o el archivo
~/.kaggle/kaggle.json (Kaggle -> Settings -> API -> Create New Token).

Las tablas de Bronze (con sus tipos y restricciones) las crea el script de
inicialización de Postgres; acá solo se agregan los pasajeros nuevos (por id).
"""

import argparse
import csv
import os
from pathlib import Path

from pipeline.config import TABLES
from pipeline.database import Database

KAGGLE_DATASET = "teejmahal20/airline-passenger-satisfaction"

FILES = {"train": "train.csv", "test": "test.csv"}

# Encabezado de los CSV de Kaggle; la primera columna (sin nombre) es el índice original
CSV_HEADER = [
    "", "id", "Gender", "Customer Type", "Age", "Type of Travel", "Class",
    "Flight Distance", "Inflight wifi service", "Departure/Arrival time convenient",
    "Ease of Online booking", "Gate location", "Food and drink", "Online boarding",
    "Seat comfort", "Inflight entertainment", "On-board service", "Leg room service",
    "Baggage handling", "Checkin service", "Inflight service", "Cleanliness",
    "Departure Delay in Minutes", "Arrival Delay in Minutes", "satisfaction",
]  # fmt: skip

# Columnas de Bronze en el mismo orden que CSV_HEADER
BRONZE_COLUMNS = [
    "raw_id", "id", "gender", "customer_type", "age", "type_of_travel", "class",
    "flight_distance", "inflight_wifi_service", "departure_arrival_time_convenient",
    "ease_of_online_booking", "gate_location", "food_and_drink", "online_boarding",
    "seat_comfort", "inflight_entertainment", "on_board_service", "leg_room_service",
    "baggage_handling", "checkin_service", "inflight_service", "cleanliness",
    "departure_delay_in_minutes", "arrival_delay_in_minutes", "satisfaction",
]  # fmt: skip

LOCAL_DIR = Path(os.environ.get("LOCAL_DATASETS_DIR", "Dockerfiles/datasets"))


def download_from_kaggle() -> Path:
    """Descarga el dataset con kagglehub y devuelve la carpeta con los CSV."""
    import kagglehub

    path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    print(f"Dataset descargado de Kaggle en {path}")
    return path


def resolve_source(source: str = "kaggle", local_dir: Path = LOCAL_DIR) -> Path:
    """Devuelve la carpeta con train.csv y test.csv.

    Con source="kaggle" intenta descargar el dataset; si falla (sin credenciales,
    sin red, etc.) usa los CSV locales. Con source="local" usa directamente los locales.
    """
    if source not in ("kaggle", "local"):
        raise ValueError(f"source debe ser 'kaggle' o 'local', no {source!r}")

    if source == "kaggle":
        try:
            path = download_from_kaggle()
            _validate(path)
            return path
        except Exception as error:
            print(f"No se pudo usar Kaggle ({type(error).__name__}: {error})")
            print(f"Se usan los CSV locales de {local_dir}")

    _validate(local_dir)
    return local_dir


def load_bronze(db: Database, csv_dir: Path) -> dict[str, dict[str, int]]:
    """Agrega a Bronze los pasajeros de los CSV de csv_dir que todavía no estén.

    Bronze solo crece: nunca se borra ni se modifica lo que ya existe. Cada CSV se
    copia a una tabla temporal y de ahí se inserta con ON CONFLICT (id) DO NOTHING,
    así que volver a cargar el mismo archivo no duplica filas (agrega 0).

    Ambos splits se cargan en una sola transacción: si algo falla, Bronze queda como
    estaba. Devuelve, por split, las filas leídas del CSV y las agregadas.
    """
    csv_dir = Path(csv_dir)
    _validate(csv_dir)
    columns = ", ".join(BRONZE_COLUMNS)
    rows = {}

    with db.engine.begin() as connection:
        cursor = connection.connection.cursor()
        for split, file in FILES.items():
            table = f"bronze.{TABLES[split]}"
            staging = f"staging_{TABLES[split]}"

            cursor.execute(
                f"CREATE TEMP TABLE {staging} (LIKE {table} INCLUDING DEFAULTS) ON COMMIT DROP"
            )
            with open(csv_dir / file, encoding="utf-8") as f:
                cursor.copy_expert(
                    f"COPY {staging} ({columns}) FROM STDIN WITH (FORMAT csv, HEADER true)", f
                )
            read = cursor.rowcount

            cursor.execute(
                f"INSERT INTO {table} ({columns}) SELECT {columns} FROM {staging} "
                "ON CONFLICT (id) DO NOTHING"
            )
            rows[split] = {"read": read, "inserted": cursor.rowcount}
            print(f"{table}: {read} filas leídas, {cursor.rowcount} agregadas")
    return rows


def _validate(csv_dir: Path) -> None:
    """Verifica que estén ambos CSV y con las columnas esperadas, para no cargar columnas corridas."""
    for file in FILES.values():
        path = Path(csv_dir) / file
        if not path.is_file():
            raise FileNotFoundError(f"No existe {path}")
        with open(path, encoding="utf-8", newline="") as f:
            header = next(csv.reader(f))
        if header != CSV_HEADER:
            raise ValueError(f"{path} no tiene las columnas esperadas: {header}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", choices=["kaggle", "local"], default="kaggle")
    args = parser.parse_args()
    print(load_bronze(Database(), resolve_source(args.source)))
