# MySumiller Wine Recommender

Proyecto académico que estima qué puntuación podría dar una persona a un vino, usando sus ratings anteriores y las características del catálogo.

## Datos

Se usa [X-Wines](https://github.com/rogerioxavier/X-Wines/tree/main/Dataset) como fuente externa de ejemplo; sus usuarios no son clientes de MySumiller. Los CSV originales permanecen locales y no se modifican. Para reducir el tiempo, DuckDB selecciona de forma reproducible aproximadamente uno de cada 211 usuarios y conserva todas sus valoraciones. El catálogo completo se limpia con `data-pipeline`.

Para reproducir el experimento, descarga la versión **Full** de X-Wines y coloca `XWines_Full_100K_wines.csv` y `XWines_Full_21M_ratings.csv` en `../data-pipeline/data/raw`, o configura `MYSUMILLER_RAW_DIR`. Los datos preparados no se incluyen en el repositorio. La referencia de la fuente y las comprobaciones de integridad están en el [README del pipeline](../data-pipeline/README.md).

## Modelos y evaluación

Se comparan Ridge, Decision Tree, Random Forest, Extra Trees e HistGradientBoosting. La métrica principal es MAE: indica cuántas estrellas se desvía, en promedio, la predicción. También se reportan RMSE y métricas de ranking.

## Ejecución

Desde esta carpeta, crea un entorno e instala las dependencias:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

Ejecuta los notebooks en orden. Los CSV pueden estar en `../data-pipeline/data/raw` o en la ruta indicada por `MYSUMILLER_RAW_DIR`. Se lee el archivo completo una vez para seleccionar usuarios; después se trabaja con la muestra. Por defecto se ajusta con hasta 5.000 filas, se evalúa con hasta 2.000 filas por partición y se usan dos particiones temporales en GridSearch. El tiempo depende del equipo.

Los modelos entregados se generaron con scikit-learn 1.9.1. Si una versión distinta impide cargarlos, usa esa versión o vuelve a entrenar el proyecto. Solo se deben abrir archivos `joblib` de fuentes confiables.

Esta muestra conserva el historial de los usuarios elegidos, pero no todas las valoraciones de cada vino. Los promedios históricos de vinos y las métricas describen la muestra, no el conjunto completo; además, las submuestras de ajuste y evaluación limitan la comparación.

## Demostración web

Después de preparar los datos y entrenar el modelo, desde esta carpeta ejecuta:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app_streamlit\app.py
```

Selecciona un usuario de X-Wines y pulsa **Predecir y comparar**. La aplicación ordena vinos que ese usuario valoró en 2021 y compara las predicciones con sus valoraciones reales. Es una prueba retrospectiva: los candidatos y la añada proceden de eventos conocidos, las predicciones corresponden a fechas diferentes y no son recomendaciones sobre todo el catálogo. Las métricas individuales no sustituyen a la evaluación global.

## Resultado

En una ejecución local, la muestra contenía 97.491 valoraciones de 5.065 usuarios. Se seleccionó HistGradientBoosting por su MAE en validación: 0,455; en la muestra de test obtuvo 0,438. Estas cifras son exploratorias y dependen de las submuestras usadas. La preparación tomó 46 segundos y el entrenamiento y evaluación 277 segundos en ese equipo; no son tiempos garantizados.

La [memoria](docs/memoria.md) explica las decisiones y limitaciones, y la [presentación](docs/presentacion.pptx) resume el caso de negocio y los resultados.

El generador permite recrear la versión inicial de la presentación con los informes, muestras y modelos locales:

```powershell
.\.venv\Scripts\python.exe -m pip install python-pptx
.\.venv\Scripts\python.exe docs\generar_presentacion_visual.py
```

El script crea `docs/presentacion_visual.pptx`; no incluye las ediciones posteriores realizadas en `docs/presentacion.pptx`. Comprueba sus métricas de test. Las animaciones se muestran en el modo presentación de PowerPoint.
