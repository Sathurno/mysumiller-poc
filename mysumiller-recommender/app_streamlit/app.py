from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from mysumiller_recommender.config import DATA_DIR, MODELS_DIR
from mysumiller_recommender.demo import historical_candidates, score_candidates


st.set_page_config(page_title="MySumiller | Prueba del recomendador", layout="wide")
st.title("MySumiller: prueba del recomendador")
st.caption("Demostración retrospectiva con usuarios anónimos de X-Wines, no clientes reales.")

required = [
    MODELS_DIR / "final_model.joblib",
    DATA_DIR / "train" / "part-000.parquet",
    DATA_DIR / "validation" / "part-000.parquet",
    DATA_DIR / "test" / "part-000.parquet",
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    st.error(
        "Faltan datos preparados o el modelo entrenado. Ejecuta primero el notebook "
        "03 o el comando de entrenamiento indicado en el README."
    )
    st.code("\n".join(missing))
    st.stop()


@st.cache_resource
def load_model(path: Path, modified_ns: int):
    return joblib.load(path)


@st.cache_data
def load_data(paths: tuple[Path, ...], modified_ns: tuple[int, ...]):
    train = pd.read_parquet(paths[0])
    validation = pd.read_parquet(paths[1])
    test = pd.read_parquet(paths[2])
    return pd.concat([train, validation], ignore_index=True), test


model = load_model(required[0], required[0].stat().st_mtime_ns)
paths = tuple(required[1:])
history, test = load_data(paths, tuple(path.stat().st_mtime_ns for path in paths))

st.info(
    "Los candidatos son únicamente vinos que este usuario valoró en 2021. "
    "Las predicciones usan el perfil disponible antes del día de cada valoración; "
    "por eso pueden corresponder a fechas distintas. No es una lista generada "
    "a partir de todo el catálogo en una única fecha."
)
user_counts = test.groupby("UserID").size().sort_values(ascending=False)
user_id = st.selectbox(
    "Usuario de X-Wines",
    options=user_counts.index.tolist(),
    format_func=lambda value: f"{value} · {user_counts[value]} valoraciones en test",
)
candidates = historical_candidates(history, test, int(user_id))
if candidates.empty:
    st.warning("Este usuario no tiene vinos nuevos evaluables en test.")
    st.stop()

first_day = pd.to_datetime(candidates["Date"]).dt.normalize().min()
prior = pd.concat(
    [history.loc[history["UserID"] == user_id], test.loc[test["UserID"] == user_id]],
    ignore_index=True,
)
prior = prior[pd.to_datetime(prior["Date"]).dt.normalize() < first_day]
col1, col2, col3 = st.columns(3)
col1.metric("Valoraciones previas al primer candidato", len(prior))
col2.metric("Vinos nuevos evaluables", len(candidates))
col3.metric("Fecha del primer candidato", first_day.strftime("%d/%m/%Y"))
if not prior.empty:
    st.subheader("Perfil anterior al primer candidato")
    st.write(f"Puntuación media histórica: **{prior['Rating'].mean():.2f} / 5**")
    top_types = prior["Type"].value_counts().head(3)
    if not top_types.empty:
        st.write("Tipos más frecuentes en su historial: " + ", ".join(top_types.index.astype(str)))
    with st.expander("Ver puntuaciones por tipo, cuerpo y acidez"):
        for column, title in (
            ("Type", "Tipo"),
            ("Body", "Cuerpo"),
            ("Acidity", "Acidez"),
        ):
            preferences = (
                prior.groupby(column)["Rating"]
                .agg(["count", "mean"])
                .rename(columns={"count": "Valoraciones", "mean": "Media"})
                .round(2)
            )
            st.write(title)
            st.dataframe(preferences, width="stretch")
    st.dataframe(
        prior.sort_values("Date", ascending=False)[
            ["Date", "WineName", "Type", "Rating"]
        ].head(10).rename(
            columns={"Date": "Fecha", "WineName": "Vino", "Type": "Tipo", "Rating": "Valoración"}
        ),
        hide_index=True,
        width="stretch",
    )
else:
    st.warning("No hay historial anterior disponible: el modelo usa valores imputados.")

if st.button("Predecir y comparar", type="primary"):
    scored = score_candidates(model, candidates)
    st.subheader("Vinos ordenados por puntuación estimada")
    st.caption(
        "La columna real se muestra solo para comprobar el resultado; "
        "no se usa como entrada de la predicción."
    )
    st.dataframe(
        scored[["Date", "WineName", "Type", "Prediccion", "Rating", "ErrorAbsoluto"]]
        .rename(
            columns={
                "Date": "Fecha histórica",
                "WineName": "Vino",
                "Type": "Tipo",
                "Prediccion": "Predicción",
                "Rating": "Valoración real",
                "ErrorAbsoluto": "Error absoluto",
            }
        )
        .head(20)
        .round({"Predicción": 2, "Error absoluto": 2}),
        hide_index=True,
        width="stretch",
    )
    st.metric("Error absoluto medio en estos candidatos", f"{scored['ErrorAbsoluto'].mean():.2f}")
    st.caption(
        "Este error individual no sustituye al MAE global. La añada y el catálogo "
        "proceden del registro histórico; la selección de candidatos usa vinos "
        "que sabemos que fueron valorados después."
    )
