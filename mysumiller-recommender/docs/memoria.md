# MySumiller: predicción de gustos de vino

## 1. Contexto y problema

Al trabajar en MySumiller me interesó ir más allá de mostrar un catálogo de vinos. Un catálogo amplio da muchas opciones, pero también puede dificultar la elección. La pregunta de este proyecto es: **¿puedo estimar qué puntuación daría una persona a un vino a partir de sus gustos anteriores y de las características del vino?**

La aplicación práctica sería ordenar sugerencias más cercanas al gusto de cada persona. Por ejemplo, si alguien suele valorar bien vinos con mucho cuerpo, esa información podría ayudar a distinguir entre varios vinos disponibles. Una predicción no demuestra que vaya a gustarle ni que vaya a comprarlo: el posible impacto en satisfacción, conversión o fidelidad tendría que medirse con usuarios reales.

El proyecto anterior se centraba en la calidad del catálogo y en explorar X-Wines. Reutilizo ese trabajo como punto de partida, pero mantengo este experimento separado: los usuarios y valoraciones de X-Wines no son clientes ni valoraciones propias de MySumiller.

## 2. Datos y objetivo de aprendizaje

Uso **X-Wines Dataset 1.0**, publicado por de Azambuja, Morais y Filipe en 2023 ([artículo](https://doi.org/10.3390/bdcc7010020)). Hay dos fuentes: un catálogo de **100.646 vinos y 17 campos** y un archivo de **21.013.536 valoraciones**, con usuario, vino, añada, puntuación y fecha. Antes de un uso comercial hay que revisar las condiciones de la fuente.

Uno cada valoración al catálogo mediante `WineID`: así, una fila de modelado combina la puntuación y su fecha con las características del vino. El catálogo supera el mínimo de 1.000 registros y 10 campos exigido por la tarea. Los CSV originales permanecen sin modificar y las salidas procesadas se guardan aparte.

Planteo el problema como **regresión supervisada**: la variable objetivo es `Rating`, en escala de 1 a 5. Elegí predecir la puntuación, en vez de convertirla inicialmente en «gusta/no gusta», para conservar las diferencias entre valoraciones. Después se pueden ordenar vinos por la puntuación estimada; eso no convierte automáticamente el modelo en un recomendador validado para producción.

## 3. Exploración: ¿hay historial suficiente?

Antes de modelar analicé el archivo completo de valoraciones, no solo una muestra. Encontré **1.056.079 usuarios**, con una media de **19,90** y una mediana de **11 valoraciones** por usuario. El percentil 90 es 34, el 95 es 49 y el 99 es 164. Todos tienen al menos cinco valoraciones; el 59,72 % tiene diez o más. El mínimo de cinco ratings no significa cinco vinos distintos: algunas personas volvieron a valorar un mismo vino.

Esto confirma que se puede estudiar la personalización. Aun así, los **20.590.800 pares únicos usuario-vino** representan solo el **0,01937 %** de todas las combinaciones posibles. Esa dispersión dificulta encontrar dos personas con suficientes vinos en común y hace importante comparar también atributos del vino y alternativas simples.

Las fechas cubren 2012–2021 y no presentan nulos ni fechas inválidas en el análisis completo. La puntuación media es 3,885 y la más frecuente es 4,0. Hay 422.736 filas adicionales en pares usuario-vino repetidos: pueden representar otra añada o una nueva valoración, por lo que no las considero automáticamente duplicados.

El [informe de viabilidad](../../data-pipeline/reports/recommender_feasibility/Informe_viabilidad_recomendador.md) contiene la distribución por usuario, vinos distintos, series temporales, controles y gráficos. La [memoria anterior](../../data-pipeline/memoria.ipynb) y su EDA usan el catálogo completo y otra muestra de ratings; no presento sus estadísticas muestrales como si fueran del censo.

## 4. Limpieza y preparación

Reutilizo las funciones de limpieza y validación de `data-pipeline` para no rehacer el trabajo anterior. Se comprueba el esquema, se limpian campos y se interpretan las listas de uvas, maridajes y añadas. En el catálogo se conservan los 17 campos originales y se agregan variables derivadas.

En el análisis completo no encontré nulos en las seis columnas de ratings, duplicados exactos ni `RatingID` duplicados; todas las valoraciones enlazan con un `WineID` único del catálogo. `Website` falta en 17.867 vinos, un 17,75 %. Un dato faltante no se interpreta como cero: el pipeline imputa valores numéricos con la mediana y categorías con «Unknown», aprendidos durante el ajuste. Los extremos de ABV identificados en el EDA son casos a revisar, no motivo suficiente para borrar vinos automáticamente.

Los identificadores y la fecha se conservan para unir, ordenar y auditar, pero `RatingID`, `UserID`, `WineID`, `Date` y el propio `Rating` no se introducen como predictores numéricos. Esto evita tratar un identificador como si una diferencia de números representara una diferencia de gusto.

## 5. Por qué reduje el volumen

Primero intenté construir las características temporales sobre los 21 millones de valoraciones con DuckDB y almacenamiento temporal en disco. La unión llegó a generarse, pero el cálculo de las ventanas agotó el límite de memoria con 512 MB; otro intento con 2 GB agotó el límite de espacio temporal. Además, el proceso superaba el tiempo disponible para repetir el experimento.

Consideré el archivo local de 100.000 ratings, pero en esa muestra había **85.562 usuarios** y solo **483** tenían al menos cinco valoraciones: servía peor para estudiar historiales. Por ello seleccioné de forma reproducible aproximadamente **uno de cada 211 usuarios** del archivo completo y conservé todas sus valoraciones. El resultado fue **5.065 usuarios, 97.491 valoraciones y 35.153 vinos distintos**.

El archivo completo se recorre para seleccionar usuarios; después se trabaja con la muestra. Así conservo el historial de cada persona elegida, aunque las estadísticas por vino solo incluyen los usuarios seleccionados. En la ejecución local la preparación tardó unos **46 segundos** y el entrenamiento y evaluación unos **277 segundos**; el tiempo depende del equipo.

## 6. Variables y prevención de fugas

Quise aprovechar los atributos disponibles, no reducir el vino a una puntuación media. Incluí tipo, elaboración, uvas, maridaje, alcohol, cuerpo, acidez, procedencia, región, bodega, nombre y añadas. Las listas se convierten en indicadores; las categorías raras y el número de términos se limitan para controlar memoria. Por tanto, conservar el campo original no significa que cada valor raro tenga una columna propia en el modelo.

También construí variables de historial: número, media y dispersión de ratings del usuario; número y media anteriores del vino; y medias previas del usuario para vinos con la misma acidez, cuerpo, tipo o país. Cada fila usa solo valoraciones de **días anteriores**: no se incluye la propia valoración ni las del mismo día. Las estadísticas del vino corresponden a la muestra, no al total de X-Wines. El [diccionario](./feature_dictionary.md) detalla cada campo.

Separé cronológicamente las interacciones de la muestra: **2012–2019 para train, 2020 para validation y 2021 para test**. Hay 63.837, 17.027 y 16.627 filas respectivamente. Para limitar tiempo y memoria, el ajuste observado usó 5.000 filas de train y las evaluaciones hasta 2.000 filas por partición. Las muestras se obtienen de manera reproducible y estratificada por año y cantidad de historial.

Los perfiles se actualizan con valoraciones de días previos, incluso dentro de validation y test: el supuesto es que esas valoraciones anteriores ya estarían disponibles al predecir cada evento. Esto es distinto a congelar todo el historial al comienzo de 2021. Además, el catálogo es una fotografía del dataset: no he demostrado que todos sus atributos estuvieran disponibles en cada fecha histórica. Esa posible fuga debe investigarse antes de un despliegue.

## 7. Baselines y elección de modelos

Utilicé como referencias la **media global** y una **media de vino regularizada** hacia la media global cuando hay poco soporte. Un modelo complejo debe aportar algo frente a estas opciones sencillas.

Los cinco modelos supervisados comparados tienen el mismo objetivo de regresión:

1. **Ridge:** referencia lineal con regularización; permite comparar con una solución sencilla.
2. **Decision Tree:** identifica relaciones no lineales mediante reglas, aunque un árbol individual puede sobreajustar.
3. **Random Forest:** combina árboles y sirve para estudiar si el promedio mejora la generalización.
4. **Extra Trees:** compara otra estrategia de ensamble que introduce más aleatoriedad en las divisiones.
5. **HistGradientBoosting:** combina árboles secuenciales y usa intervalos, lo que resulta más práctico que el boosting clásico para experimentar con datasets grandes.

Esta selección recoge regresión, árboles, ensembles, pipelines y ajuste de parámetros vistos durante el curso. No incluí `KNeighborsRegressor` entre los cinco: buscar vecinos entre muchas filas puede ser costoso y no equivale por sí mismo a comparar historiales de paladar. Probé aparte un **filtrado colaborativo usuario-usuario** con similitud coseno sobre puntuaciones centradas; si falta soporte, recurre a medias. No es un modelo híbrido integrado y la dispersión limita el solapamiento.

Cada modelo se combina con su preparación en un `Pipeline`. `GridSearchCV` compara una cuadrícula acotada de parámetros con **dos particiones temporales expansivas dentro de train**; por ejemplo, distintas profundidades de árbol. El preprocesamiento se ajusta dentro del pipeline y no con test. Elegí el modelo final por MAE en validation, después lo reajusté con las muestras de train y validation y reservé test para la evaluación posterior.

## 8. Resultados e interpretación

El **MAE** mide en cuántas estrellas se equivoca la predicción de media; cuanto menor, mejor. El RMSE penaliza más los errores grandes. La tabla muestra resultados medidos en las muestras de 2.000 filas de validation y test:

| Modelo | MAE validation | MAE test |
|---|---:|---:|
| Media global | 0,5314 | 0,5267 |
| Media de vino regularizada | 0,5247 | 0,5222 |
| Ridge | 0,4681 | 0,4492 |
| Decision Tree | 0,4959 | 0,4659 |
| Random Forest | 0,4562 | 0,4381 |
| Extra Trees | 0,4589 | 0,4439 |
| **HistGradientBoosting** | **0,4553** | **0,4382** |

HistGradientBoosting fue seleccionado por su menor MAE en **validation**, no por el resultado de test. Su MAE de test de 0,4382 significa un error absoluto medio de aproximadamente 0,44 estrellas, no que todas las predicciones se equivoquen menos de media estrella. Random Forest quedó casi igual e incluso algo por debajo en test; esa diferencia no demuestra superioridad estadística y no debe usarse para volver a elegir el modelo con test.

Como ejemplo real del conjunto de test, una valoración de 4,0 se estimó en torno a 3,87, mientras otra de 3,0 se estimó en torno a 4,70. Ambas muestran por qué conviene analizar errores individuales y no quedarse solo con la media.

El colaborativo obtuvo MAE **0,5235 en validation** y **0,4962 en test**, pero se evaluó sobre 301 y 286 valoraciones, respectivamente, de 100 usuarios seleccionados. No comparo esas cifras directamente con las 2.000 filas de los modelos supervisados.

También calculé precision, recall, NDCG y cobertura con el umbral de relevancia de 4 estrellas. Son orientativos: se ordenan solo vinos presentes en cada muestra de evaluación, muchos usuarios tienen menos de diez candidatos, y no se evalúa una selección sobre todo el catálogo.

Para interpretar variables, el Random Forest asignó sus mayores importancias a la **media histórica del usuario** (0,349) y la **media previa del vino** (0,145); también aparecen ABV y cantidad de historial. Extra Trees resaltó la media del usuario y preferencias por acidez y tipo. Son importancias de esos modelos concretos, no del HistGradientBoosting seleccionado ni pruebas de causalidad. El modelo final no aporta una importancia equivalente mediante este método; sería útil estudiarlo con una técnica de interpretación adicional.

## 9. Demostración web e impacto potencial

La aplicación Streamlit permite escoger un usuario anónimo de la muestra, revisar su historial anterior y ordenar vinos que valoró en 2021 por puntuación estimada. Después enseña la valoración real y el error para entender aciertos y fallos.

Es una **demostración retrospectiva**: los candidatos se construyen con vinos que sabemos que el usuario valoró en test. Cada predicción usa su historial anterior al día correspondiente, de modo que no forman una recomendación simultánea a una fecha única. La añada procede del registro histórico y el catálogo es una fotografía posterior o contemporánea de origen; no demuestra que toda esa información estuviera disponible antes. No equivale a recomendar sobre todo el catálogo ni a una prueba de negocio con clientes.

Si un recomendador futuro reduce el tiempo necesario para descubrir un vino adecuado, podría mejorar la experiencia y ayudar a presentar productos relevantes. Son hipótesis, no resultados medidos. Para valorar factibilidad y retorno habría que estimar coste de infraestructura, integración y mantenimiento, y comparar mediante un piloto métricas como interacción con recomendaciones, satisfacción y conversión. Todavía no dispongo de datos para calcular costes o ROI fiables.

## 10. Limitaciones y siguientes pasos

- Validar los perfiles y el modelo con valoraciones propias, consentidas y actuales; X-Wines termina en 2021.
- Medir rendimiento por cantidad de historial y para usuarios o vinos nuevos; el arranque en frío necesita una estrategia explícita.
- Ampliar muestras o repetir con distintas muestras y semillas para medir estabilidad, especialmente entre Random Forest y HistGradientBoosting.
- Diseñar una evaluación de ranking con candidatos disponibles en una fecha fija, excluir vinos ya consumidos y comparar contra popularidad.
- Comprobar la disponibilidad histórica de catálogo y añada, y comparar perfiles actualizados con perfiles congelados en el corte temporal.
- Mejorar el filtrado colaborativo con controles de solapamiento y estudiar un híbrido real; considerar un modelo secuencial como X-Model4Rec solo después de disponer de baselines sólidos.
- Revisar privacidad, licencia, monitorización de errores y explicabilidad antes de integrar la solución en MySumiller.

En conclusión, los datos permiten construir y evaluar un primer prototipo personalizado y los modelos superaron las referencias simples en esta muestra. No permiten todavía demostrar impacto comercial ni afirmar que el modelo esté listo para producción.
