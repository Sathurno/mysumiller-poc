# Viabilidad del recomendador MySumiller

## Resumen ejecutivo

**Sí hay historial repetido por usuario:** el CSV completo contiene 21.013.536 valoraciones de 1.056.079 usuarios sobre los 100.646 vinos del catálogo. Todos los usuarios tienen al menos cinco ratings; la mediana es 11 y el percentil 90 es 34. Por tanto, es posible evaluar personalización y filtrado colaborativo: no se trata de una valoración por persona.

La limitación principal es la **dispersión extrema**: los 20.590.800 pares únicos usuario-vino ocupan solo el **0,01937 %** de la matriz posible (aprox. 1 de cada 5.162 combinaciones). Además, aunque todos tienen cinco o más ratings, el percentil 99 es 164 y solo el 2,07 % de usuarios llega a 100. Recomiendo una solución híbrida y una comparación de cinco modelos supervisados, con baselines colaborativos y de popularidad. Los datos permiten una evaluación secuencial cronológica, pero no justifican priorizar ahora un Transformer como X-Model4Rec.

Este es un **análisis de viabilidad**, no un entrenamiento ni una comparación de rendimiento. La selección final del mejor modelo requiere el split temporal y la evaluación que se proponen más abajo.

## Alcance y método

- Se leyó el CSV completo de ratings, **21.013.536 filas**, en bloques de 500.000; no se extrapoló la muestra anterior de 100.000 filas.
- Se perfiló el catálogo completo, de **100.646 filas y 17 columnas**.
- La lectura fue local. No se modificaron los CSV originales ni se entrenaron modelos.
- Los resultados se reproducen con [`analyze_recommender_data.py`](./analyze_recommender_data.py); los valores completos, incluidos recuentos mensuales, están en [`metrics.json`](./metrics.json).
- El conjunto es X-Wines, no un registro de valoraciones de clientes MySumiller. Sus `UserID` son identificadores anónimos externos y no se pueden vincular a cuentas de MySumiller.

## 1. Usuarios, vinos e historial individual

| Métrica | Resultado |
|---|---:|
| Valoraciones | 21.013.536 |
| Usuarios | 1.056.079 |
| Vinos del catálogo | 100.646 |
| Vinos distintos con al menos un rating | 100.646 |
| Media de valoraciones por usuario | 19,90 |
| Mediana | 11 |
| P75 | 20 |
| P90 | 34 |
| P95 | 49 |
| P99 | 164 |
| Mínimo / máximo | 5 / 2.986 |

### Usuarios que alcanzan cada umbral de ratings

| Umbral | Usuarios | % de usuarios |
|---:|---:|---:|
| ≥2 | 1.056.079 | 100,00 % |
| ≥5 | 1.056.079 | 100,00 % |
| ≥10 | 630.703 | 59,72 % |
| ≥20 | 270.540 | 25,62 % |
| ≥30 | 142.757 | 13,52 % |
| ≥50 | 52.609 | 4,98 % |
| ≥100 | 21.877 | 2,07 % |

La distribución de **vinos distintos por usuario** también es muy asimétrica: media 19,50; mediana 11; P75 19; P90 33; P95 49; P99 163; mínimo 2 y máximo 2.974. Por tanto, el mínimo de cinco ratings no significa cinco vinos diferentes para cada usuario.

| Umbral de vinos distintos | Usuarios | % de usuarios |
|---:|---:|---:|
| ≥2 | 1.056.079 | 100,00 % |
| ≥5 | 1.052.991 | 99,71 % |
| ≥10 | 621.324 | 58,83 % |
| ≥20 | 260.632 | 24,68 % |
| ≥30 | 131.271 | 12,43 % |
| ≥50 | 51.976 | 4,92 % |
| ≥100 | 21.657 | 2,05 % |

![Distribución de valoraciones por usuario](./figures/ratings_per_user_distribution.png)

![Usuarios por umbral de valoraciones](./figures/users_by_rating_threshold.png)

![Vinos distintos por usuario](./figures/distinct_wines_per_user.png)

![Usuarios por umbral de vinos distintos](./figures/users_by_distinct_wine_threshold.png)

## 2. Cobertura, concentración y naturaleza de la interacción

Los 21.013.536 registros corresponden a **20.590.800 pares únicos `UserID`–`WineID`**. Hay 422.736 filas adicionales en pares repetidos (367.126 pares aparecen más de una vez). Si se incorpora `Vintage`, hay 156.492 filas adicionales en claves `UserID`–`WineID`–`Vintage` repetidas (143.932 claves repetidas).

Estos casos **no son duplicados exactos**: pueden reflejar otra añada o una nueva valoración. No se deben eliminar automáticamente. Antes de entrenar hay que decidir si el producto recomienda un vino del catálogo (`WineID`) o una botella/añada (`WineID` + `Vintage`); esa decisión cambia la unidad del ítem, los duplicados funcionales y qué se excluye de las recomendaciones ya vistas.

La cobertura por vino es desigual: hay 208,79 ratings por vino en promedio, mediana 58, P90 448, P99 2.380 y máximo 27.415. Cada vino tiene entre 3 y 26.139 usuarios diferentes (mediana 57); 89.018 vinos tienen ratings de al menos diez usuarios. La matriz extremadamente dispersa favorece *cold start* y dificulta estimar similitud de paladar para cualquier pareja de usuarios. El filtrado colaborativo es viable como candidato, pero debe exigir suficiente solapamiento de vinos y regularizar similitudes; no basta con que dos usuarios tengan varias valoraciones.

![Distribución de valoraciones por vino](./figures/ratings_per_wine_distribution.png)

La suma de combinaciones de usuarios que comparten cada vino (sin deduplicar una misma pareja de usuarios que coincida en varios vinos) queda en `ratings.co_rater_pair_events_summed_over_wines` dentro del JSON. El soporte real por vino está en `distinct_users_per_wine` y `wines_with_at_least_n_distinct_users`.

## 3. Ratings y evolución temporal

- `Date` está disponible y es válida en las **21.013.536** filas.
- Cobertura: **2012-01-03 08:20:53 — 2021-12-31 23:59:56**. No hay fechas faltantes ni inválidas.
- El volumen crece desde 53.699 ratings en 2012 hasta 3.658.529 en 2020; 2021 contiene 3.634.178. El detalle por mes está en `metrics.json`.
- No hay datos posteriores a 2021; la antigüedad debe figurar como limitación, especialmente al explicar preferencias actuales.
- Ratings válidos: escala de 1 a 5 en incrementos de 0,5; cero valores fuera de rango o fuera de esos incrementos. La media global es 3,885 y la puntuación más frecuente es 4,0 (8.301.655 casos).

| Año | Ratings |
|---:|---:|
| 2012 | 53.699 |
| 2013 | 464.462 |
| 2014 | 1.403.015 |
| 2015 | 1.805.355 |
| 2016 | 1.900.597 |
| 2017 | 2.204.047 |
| 2018 | 2.682.560 |
| 2019 | 3.207.094 |
| 2020 | 3.658.529 |
| 2021 | 3.634.178 |

![Valoraciones por año](./figures/ratings_by_year.png)

![Distribución de puntuaciones](./figures/rating_value_distribution.png)

## 4. Nulos, duplicados y correspondencia entre fuentes

| Control | Resultado |
|---|---:|
| Nulos en las seis columnas de ratings | 0 |
| `RatingID` duplicados | 0 |
| Filas exactas duplicadas en ratings | 0 |
| Ratings fuera de rango / incrementos de 0,5 | 0 / 0 |
| Catálogo duplicado exacto | 0 |
| Filas con `WineID` duplicado en catálogo | 0 |
| Ratings con `WineID` enlazado al catálogo | 21.013.536 (100 %) |
| `Website` ausente en catálogo | 17.867 (17,75 %) |

El catálogo no tiene columna `UserID`; por tanto, **no existe un cruce de usuarios con el catálogo**. La relación válida entre fuentes es `ratings.WineID` → `catalog.WineID`, con clave única en catálogo y todos los registros enlazados. Los ratings repetidos de usuario-vino no contradicen el control de duplicados exactos.

## 5. Qué permiten los datos

| Enfoque | Viabilidad observada | Recomendación |
|---|---|---|
| Filtrado colaborativo | Sí hay historial por usuario y todos los vinos aparecen en ratings; la matriz tiene densidad 0,01937 % y una cola larga. | Probar similitud usuario-usuario o ítem-ítem solo con solapamiento suficiente, regularización y baseline de popularidad. Evaluar la cobertura de usuarios e ítems. |
| Basado en contenido | El catálogo tiene 17 atributos y todos los IDs de ratings enlazan. Salvo `Website`, los campos del catálogo no presentan nulos en este perfil. | Usar metadatos de vino (tipo, país, uvas, ABV, cuerpo, acidez y otros) y características de preferencias del usuario computadas con su historial anterior. Es el fallback más defendible para ítems nuevos o con poco soporte. |
| Híbrido | Complementa la escasez de interacciones con información del catálogo. | Es la dirección recomendada: combinar evidencia de usuario/ítem con contenido y respaldar predicciones de baja evidencia mediante promedios regularizados o popularidad. |
| Secuencial / X-Model4Rec | Hay fechas ordenables y todos los usuarios tienen al menos cinco ratings; 59,72 % tiene diez o más. El referente usa ventanas de hasta diez eventos y una división cronológica del último evento por usuario. | Técnicamente posible como fase posterior de “siguiente vino”, no requisito inicial. No hay ID de sesión: sería una secuencia por usuario, no una sesión observada. Comparar primero contra baselines y modelos más simples. |

La secuencia puede ordenar interacciones, pero no demuestra por sí sola causalidad, disponibilidad del vino en el momento ni intención de compra. El notebook local de X-Model4Rec trabaja con la muestra `XWines_Slim_150K_ratings.csv` y, tras filtrar, informa 133.278 interacciones, 8.369 usuarios y 894 vinos. Define secuencias de longitud mínima 2 y máxima 10, usa un umbral de rating ≥3 para la señal de preferencia y deja el último evento cronológico de cada usuario para test. Es una referencia de arquitectura Transformer/atención, no una comparación con el censo usado aquí. Sus tamaños y resultados no deben transferirse sin reproducirlos con este conjunto. Referencia del artículo: de Azambuja, Morais y Filipe (2024), [X-Model4Rec](https://doi.org/10.1007/s44230-024-00073-3).

## 6. Revisión de `02_ML_Supervisado` y requisitos del proyecto

La revisión del material del curso identifica estos bloques técnicos:

1. Regresión lineal y evaluación.
2. Regresión polinómica y regularización (Ridge/Lasso).
3. Regresión logística binaria y multiclase, métricas y matrices de confusión.
4. Árboles de decisión de clasificación y regresión, optimización de hiperparámetros.
5. Ensembles: Bagging/Random Forest, Boosting y comparación de modelos.
6. Transformers de sklearn, `Pipeline`, `ColumnTransformer` y preprocesamiento.
7. KNN, SVM, balanceo de clases y análisis de errores.
8. Guía de repaso de clasificación y regresión.

`Proyecto_ML_final.ipynb` exige cinco modelos supervisados diferentes, pipelines, GridSearch, evaluación e interpretación, además de un volumen mínimo de 1.000 filas × 10 campos. El catálogo completo (100.646 × 17) cumple por sí solo esa dimensión; el CSV de ratings tiene 21 M filas pero solo seis columnas. La tabla de modelado puede enriquecer cada interacción con atributos de catálogo mediante el join muchos-a-uno validado, documentando la granularidad y sin contar IDs como señales útiles solo para alcanzar diez campos. La estructura de entrega solicita `data/raw`, `processed`, `train`, `test`, tres notebooks ordenados, `src` con procesamiento/entrenamiento/evaluación, artefactos en `models`, `docs` con memoria y presentación y un README. Streamlit es opcional.

La carpeta `02_ML_Supervisado` es el material docente, no un proyecto MySumiller con esa arquitectura; no conviene convertirla en raíz del entregable. Propuesta para una fase futura: crear una carpeta independiente `mysumiller-recommender/` con los directorios y nombres requeridos, reutilizar `data-pipeline/` como fuente/ETL y configurar la ruta local de los CSV sin copiar los 1,1 GB de datos originales. Mantener raw, train/test generados y modelos fuera de Git; documentar adquisición y ejecución. Esta fase solo deja la propuesta: no mueve ni reorganiza el curso.

## 7. Cinco modelos supervisados recomendados para comparar

La unidad común sugerida para esta primera comparación es predecir la **puntuación numérica `Rating` (1–5)**. Así se conserva la información ordinal del dato y se pueden comparar modelos de regresión. Una etiqueta binaria “le gusta/no le gusta” puede añadirse después, pero su umbral debe definirse con negocio; no convertir ratings a positivo/negativo silenciosamente.

| Modelo (cinco familias distintas) | Conexión con el curso | Papel en el recomendador y cautelas |
|---|---|---|
| **Ridge Regression** | Regresión y regularización | Primer modelo supervisado interpretable y apto para variables dispersas si las categorías se codifican de forma sparse. Regularizar efectos de usuario/ítem y usar fallback para categorías desconocidas. |
| **KNeighborsRegressor** / vecinos usuario-ítem | KNN | Candidato que refleja directamente “usuarios con paladar parecido”. Basar la distancia en valoraciones de vinos compartidos; exigir mínimo de solapamiento, ponderar por similitud y no construir una matriz densa. Evaluar coste y cobertura por la densidad baja. |
| **DecisionTreeRegressor** | Árboles | Referencia no lineal sencilla sobre contenido del vino y perfil histórico del usuario. Limitar profundidad y hojas: es sensible a sobreajuste y no debe recibir IDs como valores numéricos. |
| **RandomForestRegressor** | Bagging / Random Forest | Captura interacciones no lineales entre perfil y atributos de vino; medir tiempo/memoria a escala real y controlar profundidad/tamaño. No sustituye a la validación temporal. |
| **GradientBoostingRegressor** | Boosting | Comparador de boosting para interacciones y patrones no lineales. Puede ser costoso con millones de filas; empezar con una búsqueda acotada y un protocolo escalable definido sobre train, sin tocar validation/test. |

Estos cinco son **candidatos**, no un ranking de calidad. La disponibilidad de 21 M filas no hace viable automáticamente cualquier algoritmo: KNN, árboles y ensembles requieren controlar memoria, características de alta cardinalidad y coste de GridSearch. `UserID`/`WineID` son claves categóricas, nunca magnitudes; `RatingID` no es predictor.

Antes del ajuste, incluir baselines no contados entre los cinco modelos: media global, media/popularidad de vino y promedio regularizado usuario-vino. Características posibles: atributos de catálogo y agregados de historial del usuario calculados solo con interacciones anteriores. El pipeline debe encapsular imputación, codificación y escalado donde aplique. La búsqueda de hiperparámetros será `GridSearchCV` con splits temporales predefinidos, no CV aleatoria estándar.

## 8. Separación temporal y prevención de data leakage

1. Ordenar interacciones por `Date` ascendente dentro de cada usuario; usar `RatingID` como desempate estable si dos eventos tienen la misma marca temporal.
2. **Evaluación temporal principal:** definir dos cortes globales cronológicos `T1` y `T2` a partir de la cobertura y de la cantidad de usuarios que conserva historial suficiente. Entrenar con eventos hasta `T1`, validar en `(T1,T2]` y evaluar en `(T2, fecha_final]`. Dentro de cada usuario, solo usar como contexto eventos anteriores a la interacción objetivo. Usuarios sin historial previo en el corte se reportan como cold start y se evalúan con fallback, no se filtran silenciosamente.
3. Como diagnóstico complementario de usuarios conocidos, aplicar leave-last-two-out por usuario: último evento para test, penúltimo para validation y el resto para train. Todos tienen al menos cinco ratings, así que quedan al menos tres en train. En este protocolo, las estadísticas globales, popularidad y similitudes también deben estar disponibles a la fecha del evento objetivo; no usar interacciones futuras de otros usuarios.
4. Dentro del periodo de train, usar ventanas temporales expansivas para seleccionar hiperparámetros. Congelar test hasta la evaluación final y reportar por cohortes de historial (p. ej. 5–9, 10–19, 20–49, ≥50).
5. Para ranking top-K, evaluar ítems relevantes futuros que el usuario no había visto en el contexto; medir `NDCG@K`, `Recall@K`, `Precision@K` y cobertura, promediando por usuario. Para predicción de ratings, reportar MAE y RMSE como métricas secundarias.

**Fugas a prevenir:** calcular medias/popularidad, codificación target, similitudes usuario-usuario/ítem-ítem, normalización, selección de variables o perfiles de gusto con todo el dataset; permitir que un rating posterior del usuario entre en features de train; incluir la fila objetivo en su propio agregado; hacer CV aleatoria sobre eventos correlacionados; ajustar umbral de “like” sobre test; incluir `RatingID`; usar información futura de `Date`; o recomendar en test vinos ya consumidos sin declararlo. Todas las transformaciones y agregados aprendidos deben ajustarse únicamente con train y aplicarse después a validation/test.

## Conclusión

El historial completo **sí permite** estudiar recomendación personalizada y comparar modelos supervisados; la premisa de ratings de usuarios distintos se descarta. La siguiente etapa debería fijar primero qué es un ítem (vino o vino+añada), validar el soporte de usuarios/vinos por split y comparar los cinco modelos con baselines bajo partición temporal. El enfoque recomendado es híbrido, con evaluación de filtrado colaborativo para usuarios con solapamiento suficiente y contenido como fallback. La secuencia queda como experimento posterior, no como punto de partida.

Antes de una integración real, será necesario sustituir o complementar X-Wines con interacciones propias consentidas de MySumiller y confirmar condiciones de licencia/uso comercial del dataset externo.
