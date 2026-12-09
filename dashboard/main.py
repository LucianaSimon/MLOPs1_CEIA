import json
import os
from pathlib import Path
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor

import mlflow
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from mlflow.tracking import MlflowClient
from sqlalchemy import create_engine, text, URL
from api.schemas import PassengerInput

app = FastAPI(title="MLOps Interactive Dashboard")
static = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static), name="static")
uri = os.environ["MLFLOW_TRACKING_URI"]
mlflow.set_tracking_uri(uri)
engine = create_engine(URL.create("postgresql+psycopg2", username=os.environ["POSTGRES_USER"], password=os.environ["POSTGRES_PASSWORD"], host=os.environ["POSTGRES_HOST"], port=int(os.environ["POSTGRES_PORT"]), database=os.environ["POSTGRES_DB"]), connect_args={"options": "-c default_transaction_read_only=on -c statement_timeout=5000", "connect_timeout": 3}, pool_pre_ping=True)

def query(sql, **params):
    with engine.connect() as conn:
        return [dict(row) for row in conn.execute(text(sql), params).mappings()]

@app.get("/")
def home():
    return FileResponse(static / "index.html")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/demo/status")
def status():
    def check(item):
        name, url = item
        try:
            if url is None:
                query("SELECT 1")
            else:
                requests.get(url, timeout=3).raise_for_status()
            return name, True
        except Exception:
            return name, False
    items = [("PostgreSQL", None), ("MLflow", uri + "/health"), ("FastAPI", os.environ["API_URL"] + "/health"), ("Airflow API", os.environ["AIRFLOW_URL"] + "/api/v2/version")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(check, items))

@app.get("/demo/passengers")
def passengers():
    return query("SELECT id FROM bronze.passenger_satisfaction_predict ORDER BY id LIMIT 1000")

@app.get("/demo/passengers/{pid}")
def get_passenger(pid: int):
    rows = query("SELECT * FROM bronze.passenger_satisfaction_predict WHERE id=:pid LIMIT 1", pid=pid)
    if not rows:
        raise HTTPException(404, "Pasajero no encontrado en Bronze")
    row = rows[0]
    row.pop("raw_id", None)
    return PassengerInput.model_validate(row).model_dump(by_alias=True)

@app.post("/demo/predict")
def predict(passenger: PassengerInput):
    def stream():
        start = perf_counter()
        def event(stage, state, **extra):
            return json.dumps(dict(stage=stage, state=state, **extra), ensure_ascii=False) + "\n"
        stage = "validation"
        try:
            t = perf_counter()
            yield event(stage, "running")
            payload = passenger.model_dump(by_alias=True)
            X = pd.DataFrame([payload])
            X["arrival_delay_in_minutes"] = X["arrival_delay_in_minutes"].astype(float)
            yield event(stage, "done", ms=round((perf_counter()-t)*1000, 1))
            stage = "registry"
            yield event(stage, "running")
            t = perf_counter()
            version = MlflowClient().get_model_version_by_alias("passenger_satisfaction", "champion")
            yield event(stage, "done", ms=round((perf_counter()-t)*1000, 1), detail=f"champion → v{version.version}")
            stage = "load"
            yield event(stage, "running")
            t = perf_counter()
            model = mlflow.sklearn.load_model(f"models:/passenger_satisfaction/{version.version}")
            if list(model.named_steps) != ["cleaner", "features", "model"]:
                raise ValueError("El champion debe contener cleaner, features y model")
            yield event(stage, "done", ms=round((perf_counter()-t)*1000, 1))
            for stage in ("cleaner", "features", "model"):
                yield event(stage, "running")
                t = perf_counter()
                step = model.named_steps[stage]
                X = step.predict(X) if stage == "model" else step.transform(X)
                yield event(stage, "done", ms=round((perf_counter()-t)*1000, 1))
            label = str(X[0]); elapsed = round((perf_counter()-start)*1000, 1)
            stage = "comparison"
            yield event(stage, "running")
            t = perf_counter()
            batch = None; warning = None; edited = None
            try:
                original = get_passenger(passenger.id)
                edited = original != payload
                rows = query("SELECT id, predicted_satisfaction, model_version FROM gold.passenger_satisfaction_predictions WHERE id=:pid LIMIT 1", pid=passenger.id)
                batch = rows[0] if rows else None
            except Exception:
                warning = "No se pudo consultar Bronze/Gold para comparar"
            yield event(stage, "done" if not warning else "error", ms=round((perf_counter()-t)*1000, 1), detail=warning)
            yield event("result", "done", label=label, version=int(version.version), elapsed=elapsed, batch=batch, edited=edited, warning=warning)
        except Exception as exc:
            yield event(stage, "error", detail=str(exc))
    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control":"no-store", "X-Accel-Buffering":"no"})

@app.post('/demo/api-predict')
def api_predict(passenger: PassengerInput):
    payload = passenger.model_dump(by_alias=True)
    t = perf_counter()
    try:
        response = requests.post(os.environ['API_URL'] + '/predict', json=payload, timeout=90)
        response.raise_for_status()
        result = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(502, f'API original: {exc}') from exc
    return {'label': result['predicted_satisfaction'], 'version': int(result['model_version']), 'elapsed': round((perf_counter()-t)*1000, 1), 'id': result['id']}
