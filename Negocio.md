# Contexto de negocio

## El problema de negocio

En la industria aérea, la satisfacción del pasajero es un indicador clave: incide directamente en la retención de clientes, en la reputación de la aerolínea y en las decisiones sobre qué servicios priorizar (embarque, comodidad de asientos, puntualidad, entretenimiento a bordo, etc.).

El problema es que la aerolínea se entera de cómo le fue a un pasajero recién cuando contesta la encuesta, y no todos la contestan. Nos propusimos armar un modelo que, a partir de las características del pasajero, del vuelo y de sus calificaciones de servicio, anticipe si va a calificar su experiencia como satisfactoria. Se trata entonces de un problema de **clasificación binaria**: el target `satisfaction` puede ser `satisfied` o `neutral or dissatisfied`, que por prolijidad renombramos `not satisfied`.

Para el negocio no todos los errores pesan igual. Sospechamos que es más costoso un **falso positivo** (predecir que un pasajero está satisfecho cuando en realidad no lo está) que un falso negativo. Si el modelo predice satisfacción de forma incorrecta, ese pasajero insatisfecho no dispara ninguna acción de parte de la aerolínea. En cambio, si el modelo es conservador y predice insatisfacción de más, en el peor de los casos se revisa un caso que ya estaba bien. Por esta asimetría elegimos como métrica principal `fbeta_score` con `beta=0.5`, que le da más peso a la precisión que al recall:

$$F_\beta = (1 + \beta^2) \cdot \frac{\text{precision} \cdot \text{recall}}{\beta^2 \cdot \text{precision} + \text{recall}}$$

## El dataset

Trabajamos con [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction), una encuesta de satisfacción a pasajeros de una compañía aérea publicada en Kaggle. Viene separada en train (103.904 pasajeros) y test (25.976), con 24 columnas cada uno.

Las columnas se pueden agrupar así:

- **Datos del pasajero:** `Gender`, `Customer Type` (cliente leal o no leal) y `Age`.
- **Datos del vuelo:** `Type of Travel` (negocios o personal), `Class` (`Business`, `Eco`, `Eco Plus`) y `Flight Distance`.
- **Demoras:** `Departure Delay in Minutes` y `Arrival Delay in Minutes`.
- **Calificación de 14 servicios**, en escala de 1 a 5: wifi, conveniencia de horarios, reserva online, ubicación de la puerta, comida y bebida, embarque online, comodidad del asiento, entretenimiento, servicio para abordar, espacio para las piernas, equipaje, check-in, servicio a bordo y limpieza.
- **Target:** `satisfaction`.

Algunas cosas que encontramos al explorarlo:

- No hay duplicados. La única columna con faltantes es `Arrival Delay in Minutes`, con un 0,3 %. Vimos que la tasa de faltantes crece con la demora de salida (un mecanismo compatible con MAR), así que en vez de eliminar esas filas las imputamos con la mediana de la demora de llegada de su grupo de demora de salida, calculada sobre train.
- En los servicios, el 0 no es una mala nota sino `No aplica`. Hay servicios donde llega al 5 %, como la conveniencia de horarios o la reserva online.
- El desbalance de clases es moderado: el 56,67 % de los pasajeros está neutral o insatisfecho y el 43,33 % satisfecho.
- La satisfacción es mayor entre clientes leales, en viajes de negocios y en clase Business. El género, en cambio, no es relevante.
- Entre los servicios, `Online boarding` es el que tiene la asociación más fuerte con la satisfacción (Kendall Tau-b = 0,53), seguido por `Inflight entertainment` (0,36), `Inflight wifi service` y `Seat comfort` (0,33). `Gate location` y `Departure/Arrival time convenient` muestran asociaciones prácticamente nulas.
- Las demoras de salida y de llegada están fuertemente correlacionadas entre sí (Pearson = 0,97), y los pasajeros satisfechos tienden a hacer vuelos más largos y a tener menos demoras.

## Cómo funciona el modelo

Para elegir las variables combinamos tres criterios: ANOVA para las numéricas, Chi² para las categóricas y Mutual Information para todas. Nos quedamos con las que puntuaron alto en al menos uno de los métodos, para no depender de lo que ve un único test. Así quedaron:

- **Numéricas:** `Age`, `Flight Distance` y `Arrival Delay in Minutes`. Descartamos la demora de salida porque es casi redundante con la de llegada.
- **Nominales:** `Type of Travel`, `Class` y `Customer Type`, codificadas con One-Hot Encoding.
- **Servicios:** `Online boarding`, `Inflight wifi service`, `Inflight entertainment`, `Seat comfort`, `On-board service`, `Leg room service`, `Cleanliness`, `Ease of Online booking`, `Baggage handling`, `Inflight service`, `Checkin service` y `Food and drink`.

Además, para cada servicio agregamos una columna binaria `<servicio>_rated` que indica si fue calificado o no. Así evitamos que el modelo interprete un `No aplica` como una calificación peor que 1. Estas mismas variables son las que usa el pipeline de este repositorio en [pipeline/config.py](pipeline/config.py).

Comparamos con validación cruzada estratificada un baseline armado a mano (un promedio ponderado de seis variables según nuestro criterio), Regresión Logística, SVM y Random Forest. Random Forest obtuvo el mayor F<sub>0,5</sub> y es el que quedó como modelo final.

Un Random Forest es un conjunto de muchos árboles de decisión. Cada árbol aprende una secuencia de preguntas sobre las variables, del tipo "¿es un viaje de negocios?", "¿calificó el wifi con más de 3?" o "¿viaja en Business?", y según las respuestas llega a una predicción. Cada árbol se entrena con una muestra al azar de pasajeros y, en cada pregunta, sólo puede elegir entre un subconjunto al azar de variables, así que los árboles terminan siendo distintos entre sí. Para un pasajero nuevo, todos votan y gana la clase con más votos. Al promediar muchos árboles distintos se reduce el sobreajuste que tendría uno solo.

Creemos que le va bien porque puede representar relaciones no lineales e interacciones entre variables. Eso encaja con este problema, donde la satisfacción no depende de una única característica sino de combinaciones entre clase, tipo de viaje y las valoraciones de los distintos servicios.

En test obtuvo un F<sub>0,5</sub> de **0,9635**, una precisión de **0,9699** y un recall de **0,9385**, muy parecidos a los de validación cruzada, lo que indica una buena capacidad de generalización. De los 25.976 pasajeros de test, cometió 332 falsos positivos y 701 falsos negativos: la baja cantidad de falsos positivos es justamente lo que buscábamos al priorizar la precisión. Como referencia, el baseline se quedó en un F<sub>0,5</sub> de 0,6144. El pipeline de este repositorio reproduce esos resultados (ver [artifacts/metrics.json](artifacts/metrics.json)).

## Potencial de utilizar este algoritmo

El primer beneficio es tener un **estimado de la performance del servicio**. Con el modelo, la aerolínea no depende de esperar a que los pasajeros contesten la encuesta: tiene una predicción de satisfacción para cada pasajero, que se puede agrupar por ruta, por clase, por período o por tipo de cliente y seguir en el tiempo. En este repositorio esa inferencia corre todos los días con el DAG `batch_predict`. Como priorizamos la precisión, cuando el modelo dice que un pasajero está satisfecho, casi siempre es así. Es decir, es difícil que un pasajero insatisfecho pase desapercibido, y a los que el modelo marca como `not satisfied` se los puede contactar o compensar antes de perderlos.

El segundo beneficio viene del análisis: nos dice **qué características influyen más en la satisfacción final**, y eso permite invertir en ellas de manera específica en lugar de repartir el presupuesto entre todos los servicios. Al calcular la importancia por permutación del Random Forest (cuánto empeora el F<sub>0,5</sub> en test si desordenamos cada variable), vemos que las que más pesan son el tipo de viaje (0,142), el wifi a bordo (0,136), el tipo de cliente (0,058), el embarque online (0,050), el check-in (0,040), el manejo del equipaje (0,038) y la comodidad del asiento (0,033).

Del análisis salieron algunos insights que podrían ser útiles para el negocio. Por ejemplo:

- El **wifi a bordo** es de las variables más importantes y, a la vez, el servicio peor calificado (2,81 de 5 en promedio, sin contar los `No aplica`). Es el lugar más claro donde invertir.
- El **embarque online** y el **check-in** también pesan mucho y tienen calificaciones apenas por encima de 3,3, así que tienen margen para mejorar.
- `Gate location` y la conveniencia de los horarios casi no se relacionan con la satisfacción, así que invertir en ellos probablemente no cambie demasiado la percepción final.
- Hay segmentos con muy baja satisfacción: sólo el 10 % de los que viajan por motivos personales, el 19 % de los de clase `Eco` y el 24 % de los clientes no leales quedan satisfechos. Son los grupos donde conviene enfocar las acciones.

Mantener el sistema y ver cómo evolucionan estos valores también podría servir dashboards o cualquier otro sistema de control.

Además, como el modelo se reentrena con datos nuevos (DAG `train_passenger_satisfaction`), después de invertir en un servicio podemos ver si cambia la satisfacción estimada y si cambia el peso de esa variable en el modelo.

