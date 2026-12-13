# Passenger Intelligence — MLOps Interactive Dashboard

**UBA · CEIA · MLOps I** | Demostración interactiva de inferencia y trazabilidad

## 1. Objetivo

Aplicación complementaria al trabajo práctico que permite visualizar la arquitectura MLOps, realizar predicciones online, simular escenarios y analizar los tiempos de ejecución del pipeline registrado en MLflow.

No reemplaza la API REST ni la inferencia Batch del proyecto principal.

## 2. Requisitos previos

- Docker Desktop con Docker Compose v2.
- Archivos del dashboard incorporados en la raíz del repositorio.
- Infraestructura principal en ejecución: PostgreSQL, MLflow y API REST. Airflow debe estar activo para visualizar su disponibilidad.
- Modelo `passenger_satisfaction` registrado en MLflow, con alias `champion` asociado al pipeline completo (`cleaner`, `features`, `model`).
- Tabla `bronze.passenger_satisfaction_predict` con pasajeros disponibles.
- Para comparar con Batch, tabla `gold.passenger_satisfaction_predictions` con resultados existentes.

En una instalación nueva, completar primero la puesta en marcha, ingesta y entrenamiento según el README principal. El dashboard no inicializa estos componentes ni entrena modelos.

## 3. Puesta en marcha

Ejecutar los comandos desde la raíz del repositorio `MLOPs1_CEIA`, en una terminal PowerShell.

### 3.1. Verificar los servicios existentes

```powershell
docker compose ps
docker network ls
```

El dashboard utiliza por defecto la red `mlops1_ceia_default`. Si la instalación utiliza otro nombre, configurar la red real antes de continuar:

```powershell
$env:MLOPS_NETWORK = 'nombre_real_de_la_red'
```

El dashboard utiliza el mismo archivo .env que la infraestructura principal. Si todavía no existe, crearlo a partir de .env.example siguiendo las instrucciones del README principal.
Las variables POSTGRES_USER y POSTGRES_PASSWORD son obligatorias. La variable POSTGRES_DB es opcional y utiliza mlops_ceia por defecto.

No publicar ni versionar el archivo .env.

### 3.2. Construir e iniciar el dashboard

```powershell
docker compose -p mlops-demo -f docker-compose.dashboard.yml up -d --build --no-deps dashboard
```

La primera construcción puede demorar varios minutos debido a la descarga de dependencias de Python y MLflow. Las siguientes construcciones reutilizan la caché de Docker cuando es posible.

### 3.3. Verificar el contenedor

```powershell
docker compose -p mlops-demo -f docker-compose.dashboard.yml ps
```

El servicio `dashboard` debe aparecer en ejecución.

### 3.4. Acceder a la interfaz

Abrir en el navegador: [http://localhost:8001](http://localhost:8001).

La API original continúa disponible en el puerto 8000. El dashboard utiliza el puerto 8001, publicado únicamente en localhost.

## 4. Uso de la aplicación

1. Presionar **Actualizar servicios** para verificar la disponibilidad de PostgreSQL, MLflow, FastAPI y Airflow API.
2. Ingresar un ID de pasajero existente en Bronze (por ejemplo, `19556` o `12312` en el entorno de prueba) y presionar **Buscar**.
3. Seleccionar el modo de ejecución.
4. Presionar **Ejecutar inferencia**.
5. Consultar las predicciones, versiones del modelo, latencias, gráfico de tiempos y registro de ejecución.
6. Probar **Servicio excelente** o **Servicio deficiente** para modificar las características del pasajero y ejecutar nuevamente. **Restaurar** recupera los valores originales del formulario.

Los escenarios no garantizan una etiqueta determinada: la predicción depende del modelo registrado.

## 5. Modos de ejecución

| Modo | Funcionamiento |
|---|---|
| API REST | Envía los datos al endpoint `/predict` de la API original y mide su latencia total. |
| Diagnóstico | Recupera el pipeline registrado en MLflow y ejecuta sus etapas individualmente dentro del contenedor del dashboard. |
| Comparar API + diagnóstico | Ejecuta ambas rutas secuencialmente con la misma entrada y compara la etiqueta y versión del modelo. |

### Arquitectura

```mermaid
flowchart TD
    U[Navegador :8001] --> D[Dashboard]
    B[(PostgreSQL Bronze)] --> D
    D --> A[API REST :8000]
    A --> M[MLflow Model Registry / champion]
    M --> P[Pipeline completo en API]
    D --> R[Resolver champion y cargar pipeline]
    M --> R
    R --> C[Data Cleaning]
    C --> F[Feature Engineering]
    F --> I[Clasificación]
    P --> O[Resultados y comparación]
    I --> O
    G[(PostgreSQL Gold)] --> O
```

## 6. Interpretación de resultados

- **Consistencia API / diagnóstico:** se comparan la etiqueta y la versión informadas por ambas rutas. El alias podría cambiar entre las dos llamadas; no se garantiza una versión común si hay promociones concurrentes.
- **Comparación con Gold:** solo es equivalente si se utilizan los datos originales del pasajero y la misma versión del modelo. El dashboard advierte sobre entradas modificadas o versiones diferentes.
- **Telemetría:** los tiempos de diagnóstico corresponden a etapas medidas en el backend. El gráfico representa las etapas medidas, no necesariamente la latencia total. La API original informa únicamente su latencia total medida desde el dashboard.
- **Disponibilidad:** los indicadores verifican conectividad y respuesta de los servicios. No certifican la salud de todos los DAGs ni la capacidad de inferencia del modelo.

## 7. Detener o actualizar el dashboard

Para detener y eliminar únicamente el contenedor de la demostración:

```powershell
docker compose -p mlops-demo -f docker-compose.dashboard.yml down
```

Para reconstruirlo después de modificar sus archivos:

```powershell
docker compose -p mlops-demo -f docker-compose.dashboard.yml up -d --build --no-deps dashboard
```

Actualizar el navegador con `Ctrl + F5` si continúa mostrando la versión anterior.

**No ejecutar `docker compose down` sobre el proyecto principal para detener el dashboard.**

## 8. Resolución de problemas

| Problema | Verificación |
|---|---|
| Red externa no encontrada | Ejecutar `docker network ls` y configurar `MLOPS_NETWORK`. |
| No abre localhost:8001 | Verificar el contenedor, los logs y que el puerto esté libre. |
| Servicio no disponible | Verificar que esté activo y conectado a la red compartida. |
| Pasajero no encontrado | Utilizar un ID existente en Bronze. |
| Error al recuperar champion | Verificar el alias, los artefactos y que el modelo contenga el pipeline completo. |
| Error en modo API REST | Verificar que la API original esté activa y sea compatible con el pipeline registrado. |
| Gold sin resultado o con otra versión | Revisar el estado de la inferencia Batch; no es necesario modificar Gold para utilizar la demo. |

Para consultar los logs:

```powershell
docker compose -p mlops-demo -f docker-compose.dashboard.yml logs --tail=100 dashboard
```

Para consultar IDs disponibles (consulta de lectura):

```powershell
docker compose exec postgres psql -U postgres -d mlops_ceia -c "SELECT id FROM bronze.passenger_satisfaction_predict ORDER BY id LIMIT 10;"
```

## 9. Aislamiento y alcance

El dashboard se ejecuta como proyecto Docker independiente (`mlops-demo`) y utiliza la red externa de la infraestructura existente. No modifica el Compose principal, la API original, los DAGs ni el pipeline de entrenamiento. Las conexiones propias a PostgreSQL se configuran con transacciones de solo lectura; no se modifican los alias ni modelos de MLflow. Los escenarios alteran únicamente los datos enviados para inferencia.

Se comparten los servicios y recursos de la instalación local. El modo de solo lectura de PostgreSQL es una configuración de sesión, no un rol de seguridad independiente. Esta aplicación está destinada a una demostración académica local, no a producción.
