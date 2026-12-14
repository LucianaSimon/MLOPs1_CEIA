# MLOps I — Arquitectura reproducible para satisfacción de pasajeros

Especialización en Inteligencia Artificial — CEIA, Universidad de Buenos Aires
Trabajo práctico grupal | Documentación de arquitectura, implementación y operación

> Enfoque de la entrega. El objetivo central es demostrar cómo se implementó un sistema de MLOps: separación de responsabilidades, persistencia, transformación de datos, entrenamiento, registro de modelos, inferencia, contenerización y reproducibilidad. La calidad predictiva del clasificador no es el criterio principal de este documento.

## Integrantes

1. Matias Souto
2. Luciana Simón González
3. Franco Solano Lombardi
4. Bernardo Eppenstein

## 1. Resumen de la solución

Se implementó una arquitectura local de MLOps para un caso de clasificación binaria de satisfacción de pasajeros. El problema predictivo sirve como vehículo para demostrar un ciclo técnico completo: datos de origen → almacenamiento → transformación → entrenamiento → registro versionado → inferencia → persistencia de resultados.

Los componentes principales son:

| Componente | Tecnología | Responsabilidad |
| --- | --- | --- |
| Almacenamiento de datos | PostgreSQL | Tablas de entrada, capas Bronze/Silver/Gold y resultados de inferencia |
| Procesamiento y entrenamiento | Python, pandas, scikit-learn | Transformaciones, entrenamiento y evaluación |
| Inferencia Online | FastAPI, Pydantic, Uvicorn | Predicción individual mediante HTTP, validación de entrada y respuesta JSON |
| Seguimiento y registro | MLflow | Experimentos, parámetros, métricas, artefactos y versiones del modelo |
| Almacenamiento de objetos | MinIO (compatible con S3) | Buckets `data` y `models`; copia de artefactos del entrenamiento en `models` |
| Orquestación | Apache Airflow | DAGs de ingesta, entrenamiento, promoción e inferencia Batch |
| Dashboard interactivo | FastAPI, HTML, CSS y JavaScript | Demostración y diagnóstico de inferencia |
| Ejecución aislada | Docker | Empaquetado de dependencias y procesos |
| Coordinación de servicios | Docker Compose | Construcción, redes, variables de entorno, dependencias y volúmenes |
| Versionado e integración | Git y GitHub | Ramas de trabajo, commits y Pull Requests |

La principal decisión de diseño es desacoplar el entrenamiento de la inferencia. El proceso de predicción no vuelve a entrenar: recupera el pipeline completo registrado, con sus transformadores y clasificador.

## 2. Arquitectura general

### 2.1 Entrenamiento e inferencia Batch y Online

Entrenamiento: PostgreSQL Bronze → DataCleaner.fit/transform → Silver → FeatureBuilder.transform → Gold → SatisfactionClassifier → MLflow Registry y artefactos.

Inferencia Batch: PostgreSQL Bronze (nuevos pasajeros) → resolución de `champion` en MLflow → pipeline completo (limpieza, features y clasificador) → PostgreSQL Gold (predicciones).

Inferencia Online: cliente HTTP → FastAPI / Pydantic → MLflow Registry (alias `champion`) → pipeline completo de inferencia → respuesta JSON con predicción y versión.

Dashboard: consulta de Bronze y Gold, inferencia mediante API REST y diagnóstico directo del pipeline registrado. Airflow orquesta los procesos Batch; MinIO conserva copias de artefactos del entrenamiento.

Esta separación evita que el proceso de inferencia dependa de ejecutar nuevamente la etapa de entrenamiento. También hace explícita la trazabilidad: cada predicción incluye model_version.

## 3. Docker Compose: servicios e infraestructura

La arquitectura definida en docker-compose.yml contempla los servicios postgres, mlflow, trainer, prediction y api, los dos de almacenamiento de objetos (s3 y create_s3_buckets) y los servicios de Airflow descritos en la sección 8.

| Servicio | Imagen / construcción | Dependencias | Persistencia / salida |
| --- | --- | --- | --- |
| postgres | Dockerfiles/postgres/Dockerfile | Ninguna | Volumen db_data; puerto 5432 |
| mlflow | Dockerfiles/mlflow/Dockerfile | PostgreSQL saludable | Volumen mlflow_data; puerto 5000 |
| trainer | Dockerfiles/trainer/Dockerfile | PostgreSQL y MLflow saludables | Carpeta local ./artifacts montada en /artifacts |
| prediction | Dockerfiles/prediction/Dockerfile | PostgreSQL y MLflow saludables | Escribe resultados en PostgreSQL |
| api | Dockerfiles/api/Dockerfile | MLflow disponible para predecir | Puerto 8000; respuesta JSON sin escritura directa en PostgreSQL |
| s3 | Imagen coollabsio/minio | Ninguna | Puertos 9000 (API) y 9001 (consola); red default y backend; volúmenes `minio_data` y `mini_models` |
| create_s3_buckets | Imagen coollabsio/minio | Servicio s3 | Crea los buckets `data` y `models` al iniciar y finaliza |

### 3.1 Redes y estado de MinIO

MinIO comparte la red por defecto con los consumidores del pipeline y utiliza también la red `backend`. El dashboard se ejecuta mediante un Compose separado y se conecta a la red existente del proyecto.

El pipeline intenta subir `cleaner.joblib`, `model.joblib` y `metrics.json` al bucket `models` mediante `S3Uploader` después del registro del modelo en MLflow. El bucket `data` queda disponible. Las credenciales de MinIO se pasan desde `.env` al trainer y a Airflow. Los volúmenes `minio_data:/data` y `mini_models:/models` están definidos; el servidor utiliza `/data` como directorio de datos.

MLflow conserva sus propios artefactos en `mlflow_data`: MinIO es complementario, no el backend de artefactos de MLflow. Las copias en MinIO utilizan nombres fijos y pueden sobrescribirse; una subida fallida devuelve `False` y no impide por sí sola la promoción del modelo.

## 4. PostgreSQL y arquitectura Medallion

La base principal es mlops_ceia; MLflow utiliza además mlflow_db para su backend de tracking. Los scripts de inicialización están en Dockerfiles/postgres/.

| Capa | Función | Ejemplos |
| --- | --- | --- |
| Bronze | Conservar registros de origen | bronze.passenger_satisfaction_train, bronze.passenger_satisfaction_test |
| Silver | Guardar datos luego de limpieza y normalización | silver.passenger_satisfaction_train, silver.passenger_satisfaction_test |
| Gold | Guardar características para modelado y salidas | gold.passenger_satisfaction_train, gold.passenger_satisfaction_test, gold.passenger_satisfaction_predictions |

Los CSV se encuentran en Dockerfiles/datasets/train.csv y Dockerfiles/datasets/test.csv. El script de inicialización de PostgreSQL crea esquemas/tablas y carga datos a Bronze. Los archivos contienen 103.904 registros de entrenamiento y 25.976 de test, respectivamente.

### 4.1 Transformaciones

pipeline/cleaning.py implementa DataCleaner, encargado de la limpieza y del tratamiento de datos faltantes. Se ejecuta fit solamente con entrenamiento y luego transform tanto sobre entrenamiento como sobre test; así se reutilizan las reglas aprendidas y se evita calcularlas con datos de evaluación.

pipeline/features.py implementa FeatureBuilder, que construye y selecciona las características esperadas por el modelo. El procesamiento admite datos sin la variable objetivo satisfaction durante la inferencia, mientras que el entrenamiento necesita esa variable.

### 4.2 Comportamiento de escritura

pipeline/database.py encapsula la lectura/escritura SQL. Su método write utiliza reemplazo de tabla (if_exists="replace"). La ingesta a Bronze es incremental e idempotente mediante `ON CONFLICT DO NOTHING` (sección 8). Por lo tanto, las tablas de salida Silver y Gold se regeneran en cada ejecución: no existe todavía un mecanismo de actualización incremental ni de conservación histórica de predicciones.

## 5. Pipeline de entrenamiento

El punto de entrada es python -m pipeline.run, ejecutado por el servicio trainer.

El orquestador de aplicación es la clase MedallionPipeline en pipeline/run.py. Su método run() realiza, en este orden:

1. Lee train y test desde Bronze, ordenados por raw_id.
2. Ajusta DataCleaner exclusivamente con train.
3. Transforma ambos conjuntos y los escribe en Silver.
4. Construye las características y escribe ambos conjuntos en Gold.
5. Ejecuta validación cruzada sobre el conjunto de entrenamiento.
6. Entrena el clasificador y evalúa sobre test.
7. Guarda model.joblib y metrics.json.
8. Si está configurado MLFLOW_TRACKING_URI, registra la corrida y publica el pipeline completo en MLflow; intenta copiar los tres artefactos a MinIO.
9. Evalúa la promoción de la versión al alias `champion`.

### 5.1 ¿Qué se guarda y por qué?

- cleaner.joblib: estado del limpiador ajustado con train, compartido entre etapas.
- model.joblib: un paquete con cleaner, builder y classifier, necesario para aplicar exactamente las transformaciones ajustadas durante el entrenamiento.
- metrics.json: evidencia de la ejecución y evaluación; se conserva por trazabilidad, no porque la nota del trabajo dependa de obtener una métrica alta.
- Modelo MLflow: el pipeline de scikit-learn se registra bajo el nombre passenger_satisfaction.

El clasificador implementado es Random Forest. Su elección es secundaria frente al diseño del flujo: el foco está en la capacidad de entrenar, registrar y reutilizar un modelo de manera consistente.

## 6. MLflow: tracking, artefactos y registro de modelos

MLflow cumple dos funciones complementarias:

Tracking: registra la ejecución del entrenamiento, sus parámetros, métricas y artefactos. pipeline/run.py crea o selecciona el experimento passenger_satisfaction y abre una corrida con mlflow.start_run().

Model Registry: publica el modelo con registered_model_name="passenger_satisfaction". El registro permite referirse a versiones concretas del modelo en lugar de depender de un archivo local sin identificación.

### 6.1 Consistencia entre modelo y preprocesamiento

El modelo registrado es un único `sklearn.pipeline.Pipeline` que encadena limpieza, features y clasificador. Su firma se infiere a partir de una muestra de Bronze sin `satisfaction` ni `raw_id`. Batch y Online resuelven el alias `champion` y cargan la versión concreta, sin descargar transformadores por separado.

La promoción compara `test_fbeta_0.5`: la primera versión se convierte en champion; una nueva versión reemplaza al champion si mejora su métrica. Si empata o es inferior, se conserva la anterior. Si el champion no tiene la métrica registrada, se promueve la candidata. Véase sección 8.3.

## 7. Inferencia desacoplada: servicio prediction

El módulo predictions.py implementa inferencia por lotes sin volver a ajustar transformadores ni entrenar el clasificador.

Secuencia implementada y probada:

1. Conecta a MLflow mediante MLFLOW_TRACKING_URI.
2. Resuelve el alias `champion` con `MlflowClient` y obtiene versión y run_id.
3. Carga el pipeline completo mediante `mlflow.sklearn.load_model` usando la versión concreta.
4. Lee los registros de bronze.passenger_satisfaction_predict.
5. Elimina `raw_id` si existe.
6. Ejecuta `modelo.predict(X)`, que incluye limpieza, features y clasificación.
7. Escribe id, predicted_satisfaction y model_version en gold.passenger_satisfaction_predictions.

Prueba realizada: se ejecutó el contenedor prediction con 100 pasajeros y se almacenaron 100 resultados en PostgreSQL.

### 7.1 Preparación de datos sin etiqueta

El proyecto incluye scripts/create_prediction_data.sql, que crea bronze.passenger_satisfaction_predict a partir de 100 filas de bronze.passenger_satisfaction_test y elimina satisfaction.

Esto es un mecanismo de prueba, no una ingesta de pasajeros reales. Requiere que la tabla de test ya exista. El script usa CREATE TABLE IF NOT EXISTS, por lo que no duplica registros si la tabla ya fue creada.

## 8. Orquestación con Airflow

Airflow ejecuta como DAGs de la ingesta a Bronze, el entrenamiento con registro y promoción del modelo, y la inferencia por lotes. El código de dominio sigue en `pipeline/` y `predictions.py`; los DAGs solo definen el orden, los reintentos y cuándo se ejecuta cada paso.

### 8.1 Qué usa

| Elemento | Detalle |
| --- | --- |
| Versión | Apache Airflow 3.4.0 sobre Python 3.12 (imagen `apache/airflow:3.4.0-python3.12`) |
| Executor | `LocalExecutor`: las tareas corren como procesos dentro del scheduler, sin Celery ni Redis |
| Base de metadatos | `airflow_db`, en el mismo PostgreSQL del proyecto, separada de `mlops_ceia` y `mlflow_db` |
| Imagen | `Dockerfiles/airflow/Dockerfile`, construida como `airflow_system` |
| Interfaz y API | `http://localhost:8080`, usuario `airflow` y contraseña `airflow` |

Airflow 3 se divide en varios procesos, cada uno en su contenedor:

| Servicio | Función |
| --- | --- |
| `airflow-init` | Migra `airflow_db`, crea el usuario admin y termina |
| `airflow-apiserver` | Interfaz web y API de ejecución de tareas (puerto 8080) |
| `airflow-scheduler` | Decide qué tareas corren y las ejecuta |
| `airflow-dag-processor` | Lee y valida los archivos de `airflow/dags/` |

La configuración común a los cuatro servicios está una sola vez en el bloque `x-airflow-common` de `docker-compose.yml` y se reutiliza con anclas de YAML (`<<: *airflow-common`).

#### Entorno aislado para el código del pipeline

La imagen contiene dos entornos de Python:

- El de Airflow, con sus propias dependencias.
- Un venv en `/opt/ml-venv` con las mismas dependencias que el trainer (`Dockerfiles/trainer/requirements.txt`), más `kagglehub` (`Dockerfiles/airflow/requirements.txt`) y `pendulum`.

Las tareas que usan el pipeline se declaran con `@task.external_python(python=ML_PYTHON)` y corren en el venv. Así mlflow, scikit-learn y su versión de SQLAlchemy no chocan con las dependencias de Airflow, y el código se ejecuta con las mismas versiones que en el contenedor `trainer`. Como el venv no tiene Airflow instalado, cada función de tarea es autocontenida: hace sus propios imports.

#### Montajes

| Carpeta local | En el contenedor | Uso |
| --- | --- | --- |
| `airflow/dags/` | `/opt/airflow/dags` | Definición de los DAGs |
| `airflow/logs/` | `/opt/airflow/logs` | Logs de cada tarea (ignorado por git) |
| `airflow/plugins/` | `/opt/airflow/plugins` | Reservado para plugins; hoy vacío |
| `pipeline/` | `/opt/airflow/pipeline` | Código del pipeline, importable gracias a `PYTHONPATH=/opt/airflow` |
| `predictions.py` | `/opt/airflow/predictions.py` (solo lectura) | Script de inferencia que ejecuta `batch_predict` |
| `artifacts/` | `/opt/airflow/artifacts` | Artefactos que se pasan entre tareas del entrenamiento |
| `Dockerfiles/datasets/` | `/opt/airflow/datasets` (solo lectura) | CSV locales de respaldo para la ingesta |

Como el código está montado y no copiado en la imagen, los cambios en `pipeline/`, `predictions.py` o los DAGs se ven sin reconstruir. Solo hace falta reconstruir la imagen si cambian las dependencias.

### 8.2 Cómo levantarlo

#### Base de metadatos

En un volumen de PostgreSQL nuevo, `airflow_db` se crea sola con `Dockerfiles/postgres/create_airflow_db.sql`. Si `db_data` ya existía de antes, los scripts de inicialización no se vuelven a ejecutar y hay que crearla una vez a mano:

```bash
docker compose exec postgres psql -U postgres -c "CREATE DATABASE airflow_db;"
```

#### Levantar los servicios

Las credenciales de los servicios (PostgreSQL, MinIO y Airflow) se leen de un archivo `.env` en la raíz, que no se sube al repositorio. Antes del primer arranque se crea a partir del ejemplo:

```bash
cp .env.example .env
docker compose up -d --build postgres mlflow s3 create_s3_buckets airflow-apiserver airflow-scheduler airflow-dag-processor
```

Notas sobre las credenciales:

- Los comandos de este README usan los valores de `.env.example` (por ejemplo, el usuario `postgres` en `psql -U postgres`). Si se cambian en el `.env`, hay que ajustarlos.
- PostgreSQL toma el usuario y la contraseña solo la primera vez que se crea su volumen. Si se cambian después del primer arranque, se deben gestionar las credenciales de la base existente. No eliminar volúmenes con datos que se quieran conservar; `docker compose down -v` borra datos.

#### Descarga de Kaggle

La ingesta puede descargar el dataset de Kaggle. Es público, así que funciona sin credenciales. Si hicieran falta, se agregan al mismo archivo `.env`:

```text
KAGGLE_USERNAME=tu_usuario
KAGGLE_KEY=tu_api_key
```

Si la descarga falla por cualquier motivo, la ingesta usa los CSV de `Dockerfiles/datasets/`.

#### Ejecutar DAGs

Los DAGs nuevos aparecen pausados. Desde la interfaz se activan con el interruptor de cada DAG y se lanzan con el botón Trigger. Desde la línea de comandos:

```bash
# Activar un DAG
docker compose exec airflow-scheduler airflow dags unpause train_passenger_satisfaction

# Lanzar una corrida (opcionalmente con parámetros)
docker compose exec airflow-scheduler airflow dags trigger train_passenger_satisfaction
docker compose exec airflow-scheduler airflow dags trigger ingest_bronze --conf '{"source": "local"}'

# Ver el estado de las corridas
docker compose exec airflow-scheduler airflow dags list-runs train_passenger_satisfaction
```

Para comprobar que la infraestructura funciona, se puede lanzar primero `smoke_test` (ver 8.3).

Para detener Airflow sin perder su estado:

```bash
docker compose stop airflow-apiserver airflow-scheduler airflow-dag-processor
```

### 8.3 DAGs disponibles

| DAG | Programación | Qué hace |
| --- | --- | --- |
| `smoke_test` | Manual | Verifica la infraestructura de Airflow |
| `ingest_bronze` | Manual | Kaggle (o CSV locales) → Bronze |
| `train_passenger_satisfaction` | Manual | Bronze → Silver → Gold → modelo registrado y promovido en MLflow |
| `batch_predict` | Diaria (`@daily`) | Pasajeros nuevos → predicciones en Gold |

En un entorno nuevo, el orden es: `ingest_bronze` → `train_passenger_satisfaction` → preparar pasajeros a predecir (sección 9.4) → `batch_predict`.

Todos los DAGs tienen `catchup=False`, es decir, no ejecutan retroactivamente los días previos a su activación. Los que escriben tablas o artefactos tienen `max_active_runs=1`, para que dos corridas simultáneas no se pisen.

#### `smoke_test`

```text
airflow_environment → ml_environment
```

`airflow_environment` corre en el Python de Airflow. `ml_environment` corre en el venv del pipeline: importa `pipeline`, muestra las versiones de scikit-learn y mlflow, y cuenta las filas de Bronze. Si ambas tareas terminan bien, el entorno aislado, el código montado y la conexión a PostgreSQL funcionan.

#### `ingest_bronze`

```text
resolve_source → load_bronze
```

Hace que la carga de Bronze deje de depender de que PostgreSQL se inicialice con un volumen nuevo. La lógica está en `pipeline/ingestion.py`, que también puede ejecutarse por fuera de Airflow con `python -m pipeline.ingestion [--source local]`.

- **Parámetro `source`**: `kaggle` (por defecto) o `local`.
- **`resolve_source`**: con `kaggle`, descarga el dataset con `kagglehub`; si falla (sin red o sin permisos), usa los CSV locales. Con `local`, usa directamente los CSV locales. En ambos casos verifica que los archivos tengan exactamente las columnas esperadas, para no cargar columnas corridas.
- **`load_bronze`**: Bronze solo crece. Cada CSV se copia con `COPY` a una tabla temporal y desde ahí se inserta con `INSERT ... ON CONFLICT (id) DO NOTHING`: los pasajeros cuyo `id` ya existe se ignoran, y nunca se borra ni modifica una fila. Volver a ejecutar el DAG con los mismos datos agrega 0 filas. Ambos splits se cargan en una sola transacción, así que si algo falla Bronze queda como estaba. El log muestra, por tabla, las filas leídas y las agregadas.

Las tablas de Bronze, con sus tipos y restricciones, las sigue creando el script de inicialización de PostgreSQL; el DAG solo carga datos.

#### `train_passenger_satisfaction`

```text
check_inputs → bronze_to_silver → silver_to_gold → train_and_evaluate → register_model → promote_if_better
```

Cada tarea ejecuta un método de `MedallionPipeline` (`pipeline/run.py`). Como cada tarea es un proceso separado, los pasos no comparten memoria: se pasan los datos por PostgreSQL (Silver y Gold) y por la carpeta `artifacts/`.

| Tarea | Lee | Escribe |
| --- | --- | --- |
| `check_inputs` | Bronze y `/health` de MLflow | Nada; falla rápido si Bronze está vacío o MLflow no responde |
| `bronze_to_silver` | Bronze | Silver y `cleaner.joblib` (DataCleaner ajustado solo con train) |
| `silver_to_gold` | Silver | Gold |
| `train_and_evaluate` | Gold y `cleaner.joblib` | `model.joblib` y `metrics.json` |
| `register_model` | Artefactos y una muestra de Bronze | Corrida y nueva versión de `passenger_satisfaction` en MLflow; intento de copia a MinIO |
| `promote_if_better` | Métricas en MLflow | Alias `champion` |

**Promoción**: `promote_if_better` compara la métrica `test_fbeta_0.5` de la versión nueva con la del modelo que tiene el alias `champion`. El alias pasa a la versión nueva solo si la supera; si empata o es peor, se mantiene el `champion` actual. Si todavía no hay `champion`, la primera versión registrada lo es. La métrica y el alias se configuran con las constantes `PROMOTION_METRIC` y `CHAMPION_ALIAS` de `pipeline/run.py`. La inferencia puede cargar el modelo vigente con `models:/passenger_satisfaction@champion`.

**Reintentos**: cada tarea tiene 1 reintento y un límite de 30 minutos, salvo `check_inputs` y `register_model`, que no se reintentan; un reintento de `register_model` registraría una versión duplicada. Una corrida completa tarda unos 5 minutos y medio.

`python -m pipeline.run` (el servicio `trainer`) ejecuta los mismos pasos en secuencia, incluida la promoción, así que entrenar desde Airflow o desde el contenedor deja el mismo resultado.

#### `batch_predict`

```text
count_passengers → has_passengers → run_predictions
```

- **`count_passengers`**: cuenta las filas de `bronze.passenger_satisfaction_predict`; devuelve 0 si la tabla no existe.
- **`has_passengers`**: si no hay pasajeros, corta el DAG y `run_predictions` queda como `skipped` en lugar de fallar.
- **`run_predictions`**: ejecuta `predictions.py` sin modificaciones en el venv del pipeline.

El DAG solo orquesta: qué versión del modelo se usa y cómo se escriben los resultados lo define `predictions.py` (ver sección 7), por lo que los cambios en ese script no requieren tocar el DAG. Corre una vez por día a las 00:00 UTC mientras esté activado.

## 9. Reproducción de la arquitectura desde cero

### 9.1 Requisitos

- Docker Desktop con Docker Compose disponible.
- Git para obtener el repositorio.
- Puertos locales 5432 (PostgreSQL), 5000 (MLflow), 8000 (API), 8001 (dashboard), 8080 (Airflow), 9000 y 9001 (MinIO) disponibles, o adaptar el mapeo.
- La versión integrada del repositorio (staging durante la validación; main una vez aprobada la entrega).

> Advertencia: los siguientes comandos asumen que los scripts de inicialización se ejecutan sobre un volumen PostgreSQL nuevo. Si ya existe db_data, los scripts de inicialización no necesariamente se vuelven a ejecutar.

### 9.2 Obtener el proyecto y levantar infraestructura

```bash
git clone https://github.com/LucianaSimon/MLOPs1_CEIA.git
cd MLOPs1_CEIA

# Crear el archivo de credenciales a partir del ejemplo (en Windows: copy .env.example .env)
cp .env.example .env

# Levantar base de datos y servidor MLflow
docker compose up -d --build postgres mlflow s3 create_s3_buckets

# Verificar estado
docker compose ps
```

La interfaz MLflow estará disponible localmente en el puerto 5000. En la primera inicialización, PostgreSQL prepara las bases, los esquemas y los datos incluidos en los CSV.

Verificar que el servicio MinIO esté saludable y que el inicializador haya creado los buckets `data` y `models`:

```bash
docker compose logs create_s3_buckets
```

La consola web de MinIO está en el puerto 9001; las credenciales se definen en `.env`.

### 9.3 Entrenar y registrar el modelo

```bash
docker compose build trainer
docker compose run --rm trainer
```

Este paso es necesario en un entorno nuevo para disponer de un modelo registrado y sus artefactos en MLflow. La ejecución también produce artifacts/model.joblib y artifacts/metrics.json en la carpeta local montada.

### 9.4 Crear pasajeros de prueba

Windows / Anaconda Prompt (CMD):

```bash
docker compose exec -T postgres psql -U postgres -d mlops_ceia < scripts\create_prediction_data.sql
```

Linux / macOS / shell compatible:

```bash
docker compose exec -T postgres psql -U postgres -d mlops_ceia < scripts/create_prediction_data.sql
```

Nota: el script fue probado con una base que ya contenía los datos de test. Si la tabla de origen no existe, debe resolverse primero la carga de Bronze.

Windows PowerShell:

```powershell
Get-Content scripts/create_prediction_data.sql -Raw | docker compose exec -T postgres psql -U postgres -d mlops_ceia
```

### 9.5 Ejecutar inferencia

```bash
docker compose build prediction
docker compose run --rm prediction
```

En el entorno de desarrollo se comprobó también la ejecución con --no-deps cuando PostgreSQL y MLflow ya estaban levantados:

```bash
docker compose run --rm --no-deps prediction
```

### 9.6 Verificar resultados

```bash
docker compose exec postgres psql -U postgres -d mlops_ceia -c "SELECT COUNT(*) FROM bronze.passenger_satisfaction_predict;"

docker compose exec postgres psql -U postgres -d mlops_ceia -c "SELECT id, predicted_satisfaction, model_version FROM gold.passenger_satisfaction_predictions LIMIT 10;"
```

El primer conteo debería ser 100 después de preparar los datos de prueba. El segundo comando debe devolver filas solamente después de ejecutar la inferencia correctamente.

### 9.7 Ejecutar inferencia Online

Con PostgreSQL y MLflow levantados y un pipeline completo registrado bajo el alias `champion`, ejecutar:

```bash
docker compose up -d --build api
```

Abrir `http://localhost:8000/docs` para probar la API desde Swagger UI. Los requisitos del modelo y un ejemplo completo se detallan en la sección 13.

### 9.8 Ejecución orquestada y dashboard

Como alternativa al entrenamiento y la inferencia por contenedores de ejecución puntual, levantar Airflow según la sección 8.2 y ejecutar `ingest_bronze`, `train_passenger_satisfaction`, preparar los pasajeros de prueba (9.4) y ejecutar `batch_predict`, esperando el éxito de cada etapa. Verificar el alias en MLflow, los objetos en MinIO y los resultados en Gold. Levantar la API según 9.7 y el dashboard según la sección 14.

La prueba integral desde un clon limpio de staging fue realizada exitosamente el 13/12/2026 sobre el commit `b7a4e87`, utilizando contenedores, redes y volúmenes independientes del entorno de desarrollo. Los resultados se detallan en la sección 11.

## 10. Organización del repositorio

```text
MLOPs1_CEIA/
├── README.md                        # Documentación del proyecto
├── DASHBOARD_README.md              # Guía del dashboard
├── Negocio.md                       # Contexto del problema
├── .env.example                     # Configuración local de ejemplo
├── docker-compose.dashboard.yml     # Dashboard independiente
├── docker-compose.yml               # Infraestructura y servicios
├── .dockerignore                    # Contexto de construcción de imágenes
├── Dockerfiles/
│   ├── datasets/
│   │   ├── train.csv
│   │   └── test.csv
│   ├── postgres/
│   │   ├── Dockerfile
│   │   ├── create_schemas.sql
│   │   ├── create_mlflow_db.sql
│   │   └── create_airflow_db.sql    # Base de metadatos de Airflow
│   ├── mlflow/
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── trainer/
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── airflow/
│   │   ├── Dockerfile               # Imagen de Airflow con un venv aparte para el pipeline
│   │   └── requirements.txt         # Dependencias extra del venv (kagglehub)
│   ├── api/                         # Servicio de inferencia Online
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── dashboard/                   # Imagen del dashboard
│   │   ├── Dockerfile
│   │   ├── Dockerfile.dockerignore
│   │   └── requirements.txt
│   └── prediction/                  # Servicio de inferencia
│       ├── Dockerfile
│       └── requirements.txt
├── airflow/
│   ├── dags/
│   │   ├── smoke_test.py            # Prueba de la infraestructura de Airflow
│   │   ├── ingest_bronze.py         # Kaggle (o CSV locales) → Bronze
│   │   ├── train_passenger_satisfaction.py  # Bronze → Gold → modelo en MLflow
│   │   └── batch_predict.py         # Inferencia por lotes diaria
│   ├── plugins/
│   └── logs/                        # Se genera al ejecutar Airflow (ignorado por git)
├── api/
│   ├── __init__.py
│   ├── main.py                      # Endpoints REST e integración con MLflow
│   └── schemas.py                   # Validación de entrada y salida
├── dashboard/                       # Backend y archivos estáticos
│   ├── __init__.py
│   ├── main.py
│   └── static/
│       ├── app.js
│       ├── index.html
│       └── styles.css
├── pipeline/
│   ├── config.py                    # Definiciones de columnas y variables
│   ├── database.py                  # Acceso a PostgreSQL
│   ├── ingestion.py                 # Descarga del dataset y carga en Bronze
│   ├── cleaning.py                  # Limpieza y ajuste de imputación
│   ├── features.py                  # Ingeniería de características
│   ├── training.py                  # Clasificador y evaluación
│   ├── s3.py                        # Subida de artefactos a MinIO
│   ├── test_cleaning.py
│   ├── test_features.py
│   ├── test_inference_pipeline.py
│   ├── test_s3.py
│   └── run.py                       # Pipeline de entrenamiento
├── predictions.py                   # Inferencia
├── scripts/
│   └── create_prediction_data.sql   # Datos de prueba
└── artifacts/                       # Se genera al ejecutar trainer
```

La estructura mezcla infraestructura (Dockerfiles, Compose), lógica de dominio (pipeline) y puntos de entrada (pipeline.run, predictions.py). Esto permite construir imágenes separadas para entrenamiento e inferencia.

## 11. Pruebas y criterios de aceptación de la arquitectura

La evaluación de esta entrega se enfoca en la ejecución técnica y en la trazabilidad, no en alcanzar un valor objetivo de accuracy o F1.

| Comprobación | Evidencia esperada |
| --- | --- |
| Infraestructura | docker compose ps muestra PostgreSQL y MLflow saludables |
| Inicialización | Existen esquemas Bronze, Silver y Gold y las tablas de origen |
| Entrenamiento | trainer finaliza y genera artefactos locales |
| Registro | MLflow muestra una corrida y una versión del modelo passenger_satisfaction |
| Consistencia | El pipeline completo corresponde a la versión resuelta mediante champion |
| Datos de prueba | La tabla de inferencia contiene 100 pasajeros sin satisfaction |
| Inferencia | prediction procesa esos registros sin reentrenar |
| Persistencia | La tabla Gold de predicciones incluye id, resultado y versión |
| API Online | GET /health devuelve HTTP 200; POST /predict devuelve predicción y versión |
| Validación de entrada | Un valor no convertible a entero en age devuelve HTTP 422 |
| Consistencia Batch/Online | Mismos datos y misma versión del modelo producen la misma predicción en la prueba realizada |
| MinIO | Los tres archivos esperados aparecen en el bucket models |
| Airflow | Los DAGs completan sus tareas según el flujo previsto |
| Dashboard | Consulta de pasajeros, inferencia y comparación de versiones |
| Portabilidad | Los servicios pueden construirse en otro equipo con Docker y datos/modelo inicializados |

Los tests unitarios cubren limpieza, features, pipeline de inferencia y cliente S3. Con Airflow levantado se pueden ejecutar mediante:

```bash
docker compose exec airflow-scheduler /opt/ml-venv/bin/python -m unittest pipeline.test_cleaning pipeline.test_features pipeline.test_inference_pipeline pipeline.test_s3 -v
```

### 11.1 Validación integral desde un clon limpio

El 13/12/2026 se realizó una validación integral de la rama `staging` (commit `b7a4e87`) desde un clon limpio del repositorio, utilizando un entorno Docker independiente y volúmenes nuevos.

| Prueba | Resultado obtenido |
|---|---|
| Configuración de Docker Compose | Correcta |
| Construcción e inicialización de servicios | Exitosa |
| PostgreSQL Bronze Train | 103.904 registros |
| PostgreSQL Bronze Test | 25.976 registros |
| Tests unitarios | 12 de 12 exitosos |
| Airflow: `smoke_test` | Success |
| Airflow: `ingest_bronze` | Success |
| Airflow: `train_passenger_satisfaction` | Success |
| Registro del modelo en MLflow | Versión 1 |
| Promoción automática | Alias `champion` asignado a la versión 1 |
| MinIO | Buckets `data` y `models` creados; tres artefactos almacenados en `models` |
| Airflow: `batch_predict` | Success |
| Predicciones almacenadas en Gold | 100 registros |
| Distribución de predicciones | 47 `satisfied` y 53 `not satisfied` |
| Versión utilizada en Batch | Versión 1 |
| API: GET /health | HTTP 200 |
| API: POST /predict válido | HTTP 200 |
| API: entrada inválida | HTTP 422 |
| Dashboard | Conectividad con PostgreSQL, MLflow, FastAPI y Airflow API |
| Consistencia Batch / Online / Dashboard | Coincidencia de predicción y versión para el pasajero evaluado |

### 11.2 Consistencia de inferencia

Para verificar la consistencia entre los distintos mecanismos de inferencia, se utilizó el pasajero con ID `19556`, manteniendo los mismos datos de entrada.

| Mecanismo | Predicción | Versión |
|---|---|---|
| Batch (PostgreSQL Gold) | satisfied | 1 |
| API REST | satisfied | 1 |
| Dashboard: diagnóstico directo | satisfied | 1 |

Los tres mecanismos produjeron el mismo resultado utilizando la misma versión del modelo registrado en MLflow.

### 11.3 Conclusión de la validación

La prueba confirmó la reproducibilidad del flujo completo, desde la inicialización de la infraestructura hasta la inferencia Batch y Online, incluyendo la orquestación, el registro y promoción del modelo, el almacenamiento complementario de artefactos y la visualización interactiva.

No fue necesario modificar el código fuente versionado para completar la validación.

La prueba se realizó en un entorno Docker local, reutilizando la caché de construcción disponible. La comparación entre mecanismos de inferencia se realizó sobre un pasajero representativo y no constituye una validación exhaustiva de todas las entradas posibles. Airflow funcionó con LocalExecutor y sin un servicio triggerer configurado.

## 12. Decisiones arquitectónicas y justificación

| Decisión | Beneficio | Contrapartida actual |
| --- | --- | --- |
| PostgreSQL como repositorio central | Persistencia y consultas SQL verificables | Requiere inicialización y gestión de esquemas |
| Bronze/Silver/Gold | Separa origen, limpieza y características | Escritura por reemplazo, no incremental |
| fit solo con train | Consistencia y menor riesgo de fuga de datos | Obliga a conservar el estado de transformadores |
| MLflow Registry | Versionado y trazabilidad del modelo | Registro local no compartido automáticamente |
| Docker por proceso | Aislamiento de dependencias y portabilidad | Se deben construir imágenes y configurar servicios |
| Inferencia independiente | No necesita volver a entrenar | Requiere modelo y artefactos previamente disponibles |
| SQL de datos de prueba | Permite demostrar el flujo sin fuente externa nueva | Depende de Bronze Test ya cargado |
| MinIO (compatible con S3) | Copia complementaria de artefactos en almacenamiento persistente | Nombres fijos, sin versionado por corrida; MLflow mantiene su propio almacenamiento |
| API REST independiente | Permite inferencia bajo demanda sin ejecutar Airflow ni reentrenar | Carga el modelo en cada petición; requiere MLflow disponible y un alias compatible |
| Alias champion | Desacopla inferencia de números de versión fijos | Requiere un modelo compatible promovido |
| Dashboard separado | Demostración sin modificar servicios centrales | Depende de la infraestructura existente |
| Git con flujo feature → staging → main | Revisión y control de integración mediante Pull Requests | La integración depende de revisión y aprobación |

## 13. API REST de inferencia Online

### 13.1 Objetivo y arquitectura

El servicio `api` permite obtener una predicción individual bajo demanda mediante HTTP, como complemento de la inferencia por lotes. FastAPI define los endpoints, Pydantic valida los datos y Uvicorn ejecuta el servidor. El servicio se construye en una imagen Docker independiente, con las dependencias de inferencia compatibles con las del entrenamiento.

```text
Cliente HTTP → FastAPI / Pydantic → MLflow Model Registry
                                        ↓
                              Alias champion → versión concreta
                                        ↓
                        Pipeline: limpieza → features → clasificador
                                        ↓
                          Respuesta JSON (id, predicción, versión)
```

`api/main.py` consulta el alias `champion` mediante `MlflowClient.get_model_version_by_alias`, carga la versión concreta mediante `mlflow.sklearn.load_model` y convierte los datos recibidos en un DataFrame. El pipeline registrado ejecuta las transformaciones y la clasificación mediante `predict()`, sin duplicar la lógica de preprocesamiento ni volver a entrenar. Resolver el alias una sola vez por petición permite devolver la versión efectivamente utilizada.

La API recibe los datos directamente del cliente y no consulta ni escribe las tablas Bronze o Gold. La inferencia Batch conserva su responsabilidad de persistir resultados en PostgreSQL.

### 13.2 Requisitos y puesta en marcha

- PostgreSQL y MLflow deben estar levantados.
- El modelo `passenger_satisfaction` debe tener el alias `champion` asociado a una versión que contenga el pipeline completo (limpieza, features y clasificador), con la firma de entrada de los datos originales.
- El puerto local 8000 debe estar disponible.

> Dependencia de integración: el registro del pipeline completo del PR #8 ya está integrado. En un entorno con versiones anteriores, verificar que `champion` apunte a un pipeline compatible. Si la nueva versión empata en la métrica de promoción, el alias anterior puede mantenerse y será necesario actualizarlo de forma controlada en MLflow. No se requiere una versión numérica fija.

```bash
docker compose build api
docker compose up -d --no-deps api
docker compose logs api
```

El contenedor utiliza `MLFLOW_TRACKING_URI=http://mlflow:5000` y comparte la red por defecto de Compose con MLflow. Uvicorn escucha en `0.0.0.0:8000` dentro del contenedor.

### 13.3 Endpoints

| Método | Ruta | Función |
| --- | --- | --- |
| GET | `/health` | Verifica que la API responde; no comprueba la disponibilidad de MLflow ni del modelo |
| POST | `/predict` | Recibe los datos de un pasajero y devuelve su predicción y la versión utilizada |
| GET | `/docs` | Documentación interactiva Swagger UI |

Abrir `http://localhost:8000/health` para verificar el servicio. La respuesta esperada es:

```json
{"status": "ok"}
```

### 13.4 Ejemplo de predicción desde Swagger UI

Abrir `http://localhost:8000/docs`, desplegar `POST /predict`, seleccionar **Try it out**, ingresar el siguiente JSON y presionar **Execute**.

```json
{
  "id": 19556,
  "gender": "Female",
  "customer_type": "Loyal Customer",
  "age": 52,
  "type_of_travel": "Business travel",
  "class": "Eco",
  "flight_distance": 160,
  "inflight_wifi_service": 5,
  "departure_arrival_time_convenient": 4,
  "ease_of_online_booking": 3,
  "gate_location": 4,
  "food_and_drink": 3,
  "online_boarding": 4,
  "seat_comfort": 3,
  "inflight_entertainment": 5,
  "on_board_service": 5,
  "leg_room_service": 5,
  "baggage_handling": 5,
  "checkin_service": 2,
  "inflight_service": 5,
  "cleanliness": 5,
  "departure_delay_in_minutes": 50,
  "arrival_delay_in_minutes": 44.0
}
```

Respuesta HTTP 200 obtenida durante la prueba local:

```json
{
  "id": 19556,
  "predicted_satisfaction": "satisfied",
  "model_version": 3
}
```

La versión y el resultado pueden cambiar si se promueve otro modelo. `api/schemas.py` define los 23 campos de entrada y los tres de salida. El campo `class` se conserva en el JSON mediante un alias de Pydantic; `arrival_delay_in_minutes` es obligatorio pero admite `null` para permitir el tratamiento de faltantes por el pipeline.

### 13.5 Pruebas realizadas

| Prueba | Resultado observado |
| --- | --- |
| Construcción e inicio del contenedor | Correctos |
| GET /health | HTTP 200 |
| Acceso a Swagger UI | Correcto |
| POST /predict con pasajero 19556 | HTTP 200; satisfied; versión 3 |
| Comparación con la predicción Batch del mismo pasajero | Coincidencia de resultado y versión |
| POST /predict con age igual a "abc" | HTTP 422 por validación de Pydantic |
| Recreación del contenedor y conexión con MLflow | Correctas; predicción en aproximadamente 2 segundos |

La comparación Batch/Online se realizó localmente con el pipeline completo y el script Batch adaptado al alias. Para repetirla después de integrar ambos cambios y ejecutar la inferencia Batch:

```bash
docker compose exec postgres psql -U postgres -d mlops_ceia -c "SELECT id, predicted_satisfaction, model_version FROM gold.passenger_satisfaction_predictions WHERE id = 19556;"
```

### 13.6 Alcance y limitaciones

La implementación está orientada a una demostración académica local. Carga el modelo en cada petición para mantener la lógica simple y utilizar la versión vigente del alias; no incorpora caché, autenticación, persistencia de solicitudes ni monitoreo de latencia. Los errores internos devuelven HTTP 500 con detalle de la excepción, apropiado para diagnóstico local pero no para exposición pública. La validación de Pydantic comprueba los campos y tipos declarados, sin imponer todos los rangos y categorías del dominio. La prueba de rendimiento indicada es una observación local, no un benchmark.

## 14. Dashboard interactivo

El dashboard ofrece una demostración local de la arquitectura. Permite consultar pasajeros de Bronze, modificar datos de entrada, ejecutar inferencia mediante FastAPI o diagnosticar directamente el pipeline registrado en MLflow, observar tiempos por etapa y comparar con predicciones Batch persistidas en Gold. La comparación advierte cuando las versiones o los datos de entrada no son equivalentes.

Se ejecuta en un Compose independiente (`docker-compose.dashboard.yml`), conectado a la red existente de los servicios principales. No entrena modelos ni escribe predicciones en PostgreSQL; sus consultas SQL utilizan una sesión de solo lectura.

Con PostgreSQL, MLflow, API y Airflow levantados, un champion compatible y el `.env` configurado, ejecutar:

```bash
docker compose -p mlops-demo -f docker-compose.dashboard.yml up -d --build --no-deps dashboard
```

Abrir `http://localhost:8001`. La red por defecto esperada es `mlops1_ceia_default`; si el proyecto principal utiliza otro nombre, configurar `MLOPS_NETWORK` con la red correspondiente.

Para detener únicamente el dashboard:

```bash
docker compose -p mlops-demo -f docker-compose.dashboard.yml down
```

La guía detallada de operación, configuración y limitaciones está en [DASHBOARD_README.md](DASHBOARD_README.md). El dashboard fue probado en el entorno de desarrollo con el champion versión 3 y posteriormente validado desde un clon limpio con el champion versión 1, verificando la consistencia entre la API REST, el diagnóstico directo y las predicciones almacenadas en Gold.
