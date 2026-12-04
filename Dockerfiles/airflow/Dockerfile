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
