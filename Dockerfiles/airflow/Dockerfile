FROM apache/airflow:3.4.0-python3.12

# Entorno virtual separado para el código del pipeline 
# Las tareas lo usan con @task.external_python(python=ML_PYTHON), así sus dependencias
# no chocan con las de Airflow.
# Se reutiliza el requirements del trainer para que ambos entornos no se desincronicen.
ENV ML_VENV=/opt/ml-venv
ENV ML_PYTHON=${ML_VENV}/bin/python

USER root
RUN python -m venv ${ML_VENV} && chown -R airflow: ${ML_VENV}

USER airflow
COPY Dockerfiles/trainer/requirements.txt /tmp/ml-requirements.txt
RUN ${ML_PYTHON} -m pip install --no-cache-dir -r /tmp/ml-requirements.txt

# Dependencias extra que solo usan las tareas de Airflow (por ejemplo kagglehub para la ingesta)
COPY Dockerfiles/airflow/requirements.txt /tmp/airflow-ml-requirements.txt
RUN ${ML_PYTHON} -m pip install --no-cache-dir -r /tmp/airflow-ml-requirements.txt

# external_python verifica si el venv tiene pendulum (python -c "import pendulum") antes
# de cada tarea; si falta, el ModuleNotFoundError queda en el log aunque la tarea funcione.
# Se instala la misma versión que usa Airflow para que el chequeo pase.
RUN ${ML_PYTHON} -m pip install --no-cache-dir \
    "pendulum==$(python -c 'from importlib.metadata import version; print(version("pendulum"))')"
