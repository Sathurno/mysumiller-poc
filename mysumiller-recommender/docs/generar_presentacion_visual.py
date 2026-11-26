from pathlib import Path
import json
import tempfile
import zipfile

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from sklearn.metrics import mean_absolute_error

from mysumiller_recommender.training import _model_features


ROOT = Path(__file__).resolve().parent.parent
TEMP_DIR = tempfile.TemporaryDirectory(prefix="mysumiller-visual-")
STATE = Path(TEMP_DIR.name)
OUT = ROOT / "docs" / "presentacion_visual.pptx"
EDA_PATH = ROOT.parent / "data-pipeline" / "reports" / "recommender_feasibility" / "metrics.json"
REPORT_PATH = ROOT / "reports" / "model_comparison.json"
EDA = json.loads(EDA_PATH.read_text(encoding="utf-8"))
REPORT = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
SAMPLE = pd.read_parquet(ROOT / "data" / "interim" / "test_sample.parquet")
FEATURES = _model_features(SAMPLE)
TARGET = SAMPLE["Rating"].to_numpy()
PREDICTIONS = {}
for name, filename in [
    ("Ridge", "trained_model_1.joblib"),
    ("DecisionTree", "trained_model_2.joblib"),
    ("RandomForest", "trained_model_3.joblib"),
    ("ExtraTrees", "trained_model_4.joblib"),
    ("HistGradientBoosting", "trained_model_5.joblib"),
]:
    pipeline = joblib.load(ROOT / "models" / filename)
    prediction = pipeline.predict(FEATURES)
    observed = mean_absolute_error(TARGET, prediction)
    expected = REPORT["test_metrics"][name]["mae"]
    if not np.isclose(observed, expected, rtol=0, atol=1e-10):
        raise ValueError(f"{name}: MAE reproducido {observed} no coincide con {expected}")
    print(f"{name}: MAE test verificado = {observed:.8f}")
    PREDICTIONS[name] = prediction

diff = np.abs(TARGET - PREDICTIONS["HistGradientBoosting"]) - np.abs(
    TARGET - PREDICTIONS["RandomForest"]
)
grouped = pd.DataFrame({"user": SAMPLE["UserID"].to_numpy(), "difference": diff}).groupby(
    "user"
).agg(total=("difference", "sum"), count=("difference", "size"))
sums, counts = grouped["total"].to_numpy(), grouped["count"].to_numpy()
rng = np.random.default_rng(42)
bootstrap = np.empty(10000)
for i in range(len(bootstrap)):
    idx = rng.integers(0, len(sums), size=len(sums))
    bootstrap[i] = sums[idx].sum() / counts[idx].sum()
ci_low, ci_high = np.percentile(bootstrap, [2.5, 97.5])
observed_diff = float(np.mean(diff))
if len(SAMPLE) != REPORT["sample_rows"]["test"]:
    raise ValueError("La muestra test no coincide con el informe.")

TREE = joblib.load(ROOT / "models" / "trained_model_2.joblib")
tree = TREE.named_steps["model"].tree_
tree_features = TREE.named_steps["preprocess"].get_feature_names_out()
tree_split = str(tree_features[tree.feature[0]])
if tree_split != "numeric__UserHistoryMean":
    raise ValueError(f"El árbol raíz cambió: {tree_split}")
root_threshold = float(tree.threshold[0])

WINE = "#702b42"
BURGUNDY = "#4a2032"
INK = "#242331"
MUTED = "#656575"
PAPER = "#f8f6f2"
WHITE = "#ffffff"
PALE = "#f1e7e5"
GOLD = "#d4ad6a"
GREEN = "#3e796a"
BLUE = "#49758a"
GRID = "#dedde1"
CHART = {"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID,
         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
         "ytick.color": INK, "figure.facecolor": WHITE, "axes.facecolor": WHITE}
plt.rcParams.update(CHART)


def save_fig(name):
    p = STATE / name
    plt.savefig(p, dpi=190, bbox_inches="tight", facecolor=WHITE)
    plt.close()
    return p


def create_charts():
    thresholds = EDA["users"]["users_with_at_least_n_ratings"]
    keys = ["5", "10", "20", "30", "50", "100"]
    values = [thresholds[k]["percent_users"] for k in keys]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bars = ax.barh([f"≥ {k}" for k in keys][::-1], values[::-1],
                   color=[WINE, WINE, WINE, WINE, GREEN, GREEN][::-1], height=.64)
    ax.set_xlim(0, 115)
    ax.set_xlabel("% de usuarios")
    ax.xaxis.grid(True, color=GRID, alpha=.7)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, values[::-1]):
        ax.text(val + 1.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f} %".replace(".", ","), va="center", fontsize=12, weight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    paths = {"threshold": save_fig("visual_eda_threshold.png")}

    years = EDA["ratings"]["ratings_by_year"]
    fig, ax = plt.subplots(figsize=(8, 2.85))
    vals = [v / 1e6 for v in years.values()]
    ax.fill_between(list(years), vals, alpha=.15, color=WINE)
    ax.plot(list(years), vals, color=WINE, linewidth=3, marker="o", markersize=5)
    ax.set_ylabel("Millones de ratings")
    ax.set_ylim(0, 4.3)
    ax.yaxis.grid(True, color=GRID, alpha=.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    paths["years"] = save_fig("visual_eda_years.png")

    names = [("Media global", "GlobalMean"), ("Ridge", "Ridge"),
             ("Árbol", "DecisionTree"), ("Random Forest", "RandomForest"),
             ("Extra Trees", "ExtraTrees"), ("HistGradientBoosting", "HistGradientBoosting")]
    scores = [REPORT["validation_metrics"][key]["mae"] for _, key in names]
    order = np.argsort(scores)
    fig, ax = plt.subplots(figsize=(7.1, 3.2))
    sorted_labels = [names[i][0] for i in order][::-1]
    sorted_vals = [scores[i] for i in order][::-1]
    colors = [GREEN if name == "HistGradientBoosting" else
              ("#aaa7aa" if name == "Media global" else WINE) for name in sorted_labels]
    bars = ax.barh(sorted_labels, sorted_vals, height=.65, color=colors)
    ax.set_xlim(0, .62)
    ax.set_xlabel("MAE · estrellas de error (menor es mejor)")
    ax.xaxis.grid(True, color=GRID, alpha=.7)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, sorted_vals):
        ax.text(val + .01, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}".replace(".", ","), va="center", fontsize=11, weight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    paths["scores"] = save_fig("visual_validation_mae.png")

    fig, ax = plt.subplots(figsize=(7.4, 3.1))
    ax.hist(bootstrap, bins=55, color="#b3818d", edgecolor="none")
    ax.axvline(0, color=INK, linewidth=2, linestyle="--", label="Sin diferencia")
    ax.axvline(ci_low, color=GREEN, linewidth=2)
    ax.axvline(ci_high, color=GREEN, linewidth=2)
    ax.axvspan(ci_low, ci_high, color=GREEN, alpha=.12)
    ax.set_xlabel("MAE HistGradientBoosting − MAE Random Forest")
    ax.set_xticks([-.01, -.005, 0, .005, .01],
                  ["−0,010", "−0,005", "0", "0,005", "0,010"])
    ax.set_yticks([])
    ax.xaxis.grid(True, color=GRID, alpha=.7)
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    paths["bootstrap"] = save_fig("visual_uncertainty.png")
    return paths


def animated_flow(name, labels):
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 22)
    bold = ImageFont.truetype(
        font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold")), 22
    )
    frames = []
    for active in range(len(labels)):
        im = Image.new("RGB", (1100, 110), WHITE)
        draw = ImageDraw.Draw(im)
        for i, label in enumerate(labels):
            x = 10 + i * (1080 // len(labels))
            w = (1080 // len(labels)) - 28
            fill = WINE if i == active else PALE
            color = WHITE if i == active else INK
            draw.rounded_rectangle((x, 14, x+w, 88), radius=16, fill=fill)
            box = draw.textbbox((0, 0), label, font=bold if i == active else font)
            tx = x + (w - (box[2] - box[0])) / 2
            draw.text((tx, 37), label, font=bold if i == active else font, fill=color)
            if i < len(labels)-1:
                draw.polygon([(x+w+5, 43), (x+w+18, 51), (x+w+5, 59)], fill=GOLD)
        frames.append(im)
    path = STATE / name
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=900, loop=0,
                   optimize=False)
    return path


paths = create_charts()
paths["flow"] = animated_flow("visual_pipeline.gif", ["Datos", "Preparación", "Modelos", "Predicción"])
paths["search"] = animated_flow("visual_gridsearch.gif", ["Parámetros", "Ventana 1", "Ventana 2", "Menor MAE"])
paths["demo"] = animated_flow("visual_demo.gif", ["Usuario", "Historial", "Predicción", "Comparación"])


def color(hexvalue):
    return RGBColor.from_string(hexvalue.lstrip("#").upper())


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def shape(slide, x, y, w, h, fill, rounded=True, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                               Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color(fill)
    if line:
        s.line.color.rgb = color(line)
    else:
        s.line.fill.background()
    if rounded:
        s.adjustments[0] = 0.12
    return s


def txt(slide, value, x, y, w, h, size=17, fill=INK, bold=False,
        align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(.025)
    frame.margin_top = frame.margin_bottom = Inches(.025)
    frame.vertical_anchor = valign
    for idx, line in enumerate(value.split("\n")):
        p = frame.paragraphs[0] if idx == 0 else frame.add_paragraph()
        p.text = line
        p.alignment = align
        p.font.name = "Aptos"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color(fill)
        p.space_after = Pt(3)
    return box


def pic(slide, path, x, y, w, h=None, description=""):
    kwargs = {"left": Inches(x), "top": Inches(y), "width": Inches(w)}
    if h is not None:
        kwargs["height"] = Inches(h)
    obj = slide.shapes.add_picture(str(path), **kwargs)
    if description:
        obj._element._nvXxPr.cNvPr.set("descr", description)
    return obj


def heading(title, section, n, notes, source=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = color(PAPER)
    shape(s, 0, 0, 13.333, .14, WINE, rounded=False)
    txt(s, section.upper(), .62, .32, 11.6, .32, 11, WINE, True)
    txt(s, title, .62, .78, 12.1, .68, 29, INK, True)
    txt(s, "MYSUMILLER  /  X-WINES", .65, 7.13, 4.2, .22, 9, MUTED, True)
    if source:
        txt(s, source, 4.2, 7.11, 8.15, .26, 9, MUTED, align=PP_ALIGN.RIGHT)
    txt(s, f"{n:02}", 12.54, 7.1, .25, .25, 10, WINE, True, PP_ALIGN.RIGHT)
    duration = "0:49" if 8 <= n <= 12 else "0:57"
    s.notes_slide.notes_text_frame.text = f"Tiempo orientativo: {duration}. Ensayar antes de la exposición.\n\n{notes}"
    return s


def card(slide, x, y, w, h, number, title, body, tint=WHITE):
    shape(slide, x, y, w, h, tint)
    if number and h < 1.6:
        txt(slide, number, x+.2, y+.1, w-.4, .42, 23, WINE, True)
        txt(slide, title, x+.2, y+.6, w-.4, .3, 14, INK, True)
        txt(slide, body, x+.2, y+.96, w-.4, .28, 12, MUTED)
        return
    if number:
        txt(slide, number, x+.2, y+.18, w-.4, .45, 24, WINE, True)
        top = y+.77
    else:
        top = y+.23
    txt(slide, title, x+.2, top, w-.4, .52, 18, INK, True)
    txt(slide, body, x+.2, top+.59, w-.4, h-(top-y)-.73, 15, MUTED)


def chip(slide, x, y, w, label, fill=PALE, textcolor=WINE, size=14):
    shape(slide, x, y, w, .46, fill)
    txt(slide, label, x+.06, y+.065, w-.12, .32, size, textcolor, True, PP_ALIGN.CENTER)


def arrow(slide, x, y, w=.36, h=.36):
    shape(slide, x, y, w, h, GOLD, rounded=False)
    s = slide.shapes[-1]
    s._element.getparent().remove(s._element)
    ar = slide.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(x), Inches(y), Inches(w), Inches(h))
    ar.fill.solid()
    ar.fill.fore_color.rgb = color(GOLD)
    ar.line.fill.background()


def line(slide, x1, y1, x2, y2, fill=WINE, width=1.5):
    connector = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                           Inches(x2), Inches(y2))
    connector.line.color.rgb = color(fill)
    connector.line.width = Pt(width)


def dot(slide, x, y, diameter=.10, fill=WINE):
    node = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x-diameter/2), Inches(y-diameter/2),
                                  Inches(diameter), Inches(diameter))
    node.fill.solid()
    node.fill.fore_color.rgb = color(fill)
    node.line.fill.background()


def mini_tree(slide, x, y, w, h, branches=True, fill=WINE):
    root = (x+w/2, y+.1)
    left = (x+w*.23, y+h*.56)
    right = (x+w*.77, y+h*.56)
    for child in (left, right):
        line(slide, *root, *child, fill=fill)
    if branches:
        for parent, delta in ((left, -.12), (left, .12), (right, -.12), (right, .12)):
            end = (parent[0]+delta, y+h*.92)
            line(slide, *parent, *end, fill=fill)
            dot(slide, *end, diameter=.075, fill=fill)
    for point in (root, left, right):
        dot(slide, *point, diameter=.1, fill=fill)


def source_fmt(number):
    return f"{number:,}".replace(",", ".")


# 1. Cover
s = heading("Un vino más cercano a cada gusto", "Proyecto · negocio", 1,
            "Negocio. Presento MySumiller como un prototipo académico de predicción de gustos. La meta es ayudar a descubrir vinos; aún no he medido ventas, satisfacción ni impacto comercial.",
            "Fuente: proyecto MySumiller + X-Wines")
shape(s, .65, 1.75, 7.55, 4.55, BURGUNDY)
txt(s, "Del catálogo\nal gusto personal", 1.05, 2.25, 6.7, 1.55, 39, WHITE, True)
txt(s, "Un recomendador que aprende de valoraciones\nanteriores y de las características del vino.", 1.07, 4.43, 6.4, .82, 19, "#e8dadd")
card(s, 8.55, 1.8, 3.95, 1.28, "", "Problema", "Elegir entre muchas opciones")
card(s, 8.55, 3.25, 3.95, 1.28, "", "Propuesta", "Estimar gustos, no imponerlos")
chip(s, 8.55, 5.06, 3.95, "PROTOTIPO ACADÉMICO", WHITE, WINE)

# 2. Business problem
s = heading("La elección se complica con un catálogo amplio", "El problema", 2,
            "Negocio. Una persona puede no saber cómo comparar cientos de etiquetas. La idea es reducir el esfuerzo de descubrimiento usando preferencias observadas. No se ha medido todavía una mejora en conversión.")
for x, label, value, body in [(0.7,"PERSONA","¿Cuál me gustará?","Demasiadas opciones y poca orientación."),
                              (4.78,"MYSUMILLER","¿Qué mostrar?","Una lista igual para todos puede ser poco relevante."),
                              (8.85,"OPORTUNIDAD","Ordenar mejor","Usar señales de gustos para facilitar el descubrimiento.")]:
    card(s, x, 1.82, 3.75, 2.65, "", label, value + "\n" + body)
arrow(s, 4.5, 2.95, .25, .35)
arrow(s, 8.56, 2.95, .25, .35)
shape(s, .7, 5.22, 11.9, .88, PALE)
txt(s, "Hipótesis de negocio: una selección más relevante podría mejorar la experiencia.", 1.0, 5.47, 11.2, .4, 19, WINE, True, PP_ALIGN.CENTER)

# 3. Personalized journey
s = heading("De gustos observados a una sugerencia", "Propuesta", 3,
            "Negocio. El sistema toma las valoraciones previas, las combina con características del vino y estima una puntuación. Ordenar por esa estimación es una propuesta de recomendación, no una garantía de que el vino vaya a gustar.")
for x, n, title, body in [(.72,"01","Historial","¿Qué puntuó antes?"),
                           (3.85,"02","Vino","Uvas, cuerpo, acidez y origen"),
                           (6.98,"03","Estimación","Una nota esperada de 1 a 5"),
                           (10.11,"04","Selección","Ordenar opciones relevantes")]:
    card(s, x, 2.1, 2.5, 2.58, n, title, body)
for x in [3.37, 6.5, 9.63]:
    arrow(s, x, 3.15, .29, .45)
chip(s, 2.45, 5.35, 8.5, "PREDICCIÓN ≠ GUSTO CONFIRMADO", PALE, WINE, 17)

# 4. Inputs and join
r = EDA["ratings"]
s = heading("La base: un catálogo conectado a valoraciones", "Datos y confianza", 4,
            "Negocio. X-Wines proporciona un catálogo de 100.646 vinos y más de 21 millones de valoraciones. Todos los WineID de ratings coinciden con el catálogo. Son datos externos y anónimos; no representan clientes de MySumiller.",
            "Fuente: análisis completo X-Wines")
card(s, .8, 1.92, 3.45, 2.55, source_fmt(EDA["catalog"]["rows"]), "VINOS", "17 campos: tipo, uvas, acidez, cuerpo y origen.")
card(s, 4.95, 1.92, 3.45, 2.55, source_fmt(r["rows"]), "VALORACIONES", "Usuario anónimo, vino, nota, añada y fecha.")
card(s, 9.1, 1.92, 3.45, 2.55, "100 %", "UNIÓN WineID", "Todos los ratings enlazan con el catálogo.")
for x in [4.42, 8.57]:
    arrow(s, x, 3.0, .28, .4)
txt(s, "Usuarios de X-Wines ≠ clientes de MySumiller", 1.0, 5.2, 11.4, .5, 22, WINE, True, PP_ALIGN.CENTER)
txt(s, "Cobertura histórica: 2012–2021  ·  uso comercial: revisar licencia", 1.0, 5.8, 11.4, .4, 16, MUTED, False, PP_ALIGN.CENTER)

# 5. User histories
u = EDA["users"]["ratings_per_user"]
s = heading("¿Hay historial suficiente para personalizar?", "Viabilidad", 5,
            "Negocio. Analicé el archivo completo, no solo la muestra. Todos los usuarios tienen al menos cinco valoraciones; el 59,72 por ciento tiene diez o más. La mediana es once, pero las repeticiones de vino implican que cinco ratings no siempre son cinco vinos distintos.",
            "Fuente: censo X-Wines · usuarios")
shape(s, .72, 1.7, 7.8, 4.75, WHITE)
pic(s, paths["threshold"], .94, 1.91, 7.23, description="Porcentaje de usuarios con al menos 5, 10, 20, 30, 50 y 100 valoraciones.")
card(s, 8.8, 1.7, 3.75, 1.34, f"{u['median']:.0f}", "MEDIANA", "ratings por usuario")
card(s, 8.8, 3.23, 3.75, 1.34, f"{u['p90']:.0f}", "PERCENTIL 90", "ratings o menos")
shape(s, 8.8, 4.85, 3.75, 1.15, PALE)
txt(s, "Sí: hay historial.\nPero su cantidad es desigual.", 9.0, 5.03, 3.36, .86, 15, WINE, True)

# 6. Sparsity and chronology
s = heading("Hay fechas; compartir gustos es más difícil", "Viabilidad", 6,
            "Negocio. Las fechas cubren 2012 a 2021 y permiten validar cronológicamente. Sin embargo, solo existe el 0,01937 por ciento de combinaciones usuario-vino posibles, lo que dificulta encontrar solapamientos suficientes para vecinos. Los datos no son actuales.",
            "Fuente: censo X-Wines · fechas y pares")
shape(s, .72, 1.77, 7.75, 4.55, WHITE)
txt(s, "Valoraciones por año", 1.0, 2.03, 6.8, .4, 18, INK, True)
pic(s, paths["years"], .92, 2.51, 7.2, description="Serie de valoraciones por año de 2012 a 2021.")
shape(s, 8.77, 1.77, 3.8, 4.55, BURGUNDY)
txt(s, f"{r['user_wine_matrix_density_percent']:.3f} %".replace(".", ","), 9.03, 2.12, 3.3, .7, 36, WHITE, True)
txt(s, "densidad usuario–vino", 9.04, 2.9, 3.3, .6, 18, "#e8dadd")
txt(s, "Pocos vinos compartidos\n→ colaboración difícil\n→ usar también contenido", 9.04, 4.0, 3.2, 1.3, 17, WHITE, True)

# 7. Why sampling
s = heading("Una muestra pequeña, historiales completos", "Decisión", 7,
            "Negocio. Intenté construir perfiles con los 21 millones de ratings, pero se agotaron memoria y espacio temporal. Una muestra fija de las primeras 100 mil filas perdía demasiado historial de cada persona. Por eso seleccioné aproximadamente uno de cada 211 usuarios y conservé sus valoraciones; las estadísticas de vino describen esa muestra.",
            "Fuente: memoria y ejecución local")
card(s, .72, 1.95, 3.6, 2.8, "21 M", "ANÁLISIS COMPLETO", "Historial viable, pero entrenamiento completo limitado por recursos.")
card(s, 4.86, 1.95, 3.6, 2.8, "1 de 211", "MUESTREO", "Elegir usuarios y conservar todas sus valoraciones.")
card(s, 9.0, 1.95, 3.6, 2.8, "97.491", "RATINGS EN MUESTRA", "5.065 usuarios · 35.153 vinos distintos.")
for x in [4.43, 8.57]:
    arrow(s, x, 3.05, .26, .4)
shape(s, 1.05, 5.22, 11.2, .78, PALE)
txt(s, "Menos volumen; no es una muestra completa de las opiniones sobre cada vino.", 1.25, 5.44, 10.8, .35, 17, WINE, True, PP_ALIGN.CENTER)

# 8. Features + split
s = heading("Datos de modelado: características y tiempo", "Datos · técnica", 8,
            "Técnica. Cada fila combina contenido del catálogo con perfiles de usuario y vino calculados con días anteriores. Los ratings del mismo día no entran en el historial. Las particiones completas tienen 63.837, 17.027 y 16.627 filas; las muestras efectivas son 5.000, 2.000 y 2.000. El catálogo es una fotografía y su disponibilidad histórica no se ha demostrado.",
            "Fuente: parquet de particiones y memoria")
shape(s, .72, 1.7, 11.88, 1.35, WHITE)
txt(s, "CONTENIDO DEL VINO", 1.0, 1.92, 4.6, .35, 14, WINE, True)
txt(s, "Tipo · uvas · cuerpo · acidez · ABV · región", 1.0, 2.35, 5.7, .39, 16, INK)
txt(s, "PERFIL ANTERIOR", 7.1, 1.92, 4.5, .35, 14, GREEN, True)
txt(s, "Media usuario/vino · preferencias previas", 7.1, 2.35, 5.0, .4, 16, INK)
for x, label, years, total, used, fill in [
    (.8,"TRAIN","2012–2019","63.837","5.000",WINE),
    (4.84,"VALIDATION","2020","17.027","2.000",BLUE),
    (8.88,"TEST","2021","16.627","2.000",GREEN),
]:
    shape(s, x, 3.49, 3.6, 2.0, fill)
    txt(s, f"{label}  ·  {years}", x+.18, 3.72, 3.25, .35, 15, WHITE, True)
    txt(s, f"{total} filas", x+.18, 4.2, 3.2, .42, 21, WHITE, True)
    txt(s, f"Usadas: {used}", x+.18, 4.75, 3.2, .35, 15, WHITE)
txt(s, "Perfiles: solo días anteriores · catálogo histórico: disponibilidad pendiente de comprobar", .95, 5.85, 11.5, .45, 16, MUTED, False, PP_ALIGN.CENTER)

# 9. Pipeline / CV
s = heading("Pipeline y GridSearch sin mirar al futuro", "Método · técnica", 9,
            "Técnica. Un pipeline aplica imputación y codificación dentro del ajuste de cada modelo. GridSearchCV compara combinaciones usando dos ventanas temporales expansivas dentro de train. Después elijo el modelo por MAE de validation y reajusto los cinco sobre train más validation para observar test.",
            "Fuente: training.py y model_comparison.json")
pic(s, paths["flow"], 1.0, 1.76, 11.35, .9, "Animación: datos, preparación, modelos y predicción.")
for x, label, body in [(1.02,"PREPARAR","Imputar + codificar"),
                       (4.2,"AJUSTAR","2 ventanas temporales"),
                       (7.38,"ELEGIR","Menor MAE en 2020"),
                       (10.36,"COMPROBAR","Test 2021, después")]:
    txt(s, label, x, 3.02, 2.75, .4, 16, WINE, True)
    txt(s, body, x, 3.51, 2.7, .65, 16, INK)
shape(s, .95, 4.52, 11.45, 1.13, WHITE)
pic(s, paths["search"], 1.14, 4.62, 11.03, .89, "Animación de la búsqueda: parámetros, dos ventanas y menor MAE.")
txt(s, "Cada modelo comparte el objetivo; cada búsqueda se ajusta solo con train.", 1.0, 6.03, 11.4, .48, 16, MUTED, False, PP_ALIGN.CENTER)

# 10. Five models, real root
s = heading("Cinco maneras de estimar una puntuación", "Modelos · técnica", 10,
            f"Técnica. Ridge modela una relación lineal regularizada; un árbol divide con reglas; Random Forest promedia árboles; Extra Trees aumenta la aleatoriedad en los cortes; HistGradientBoosting construye árboles secuenciales. El recuadro muestra la primera división real del árbol entrenado sobre siete mil filas: media histórica de usuario menor o igual a {root_threshold:.3f}. Es una rama del árbol, no el modelo completo.",
            "Fuente: pipelines y árbol entrenado · diagramas conceptuales")
model_cards = [
    ("RIDGE","Relación lineal"),
    ("ÁRBOL","Reglas sucesivas"),
    ("RANDOM FOREST","Promedia árboles"),
    ("EXTRA TREES","Cortes más aleatorios"),
    ("HIST GRADIENT","Árboles secuenciales"),
]
for i, (name, subtitle) in enumerate(model_cards):
    x = .72+i*2.52
    shape(s, x, 1.82, 2.35, 2.15, WHITE)
    txt(s, name, x+.12, 2.03, 2.1, .48, 14, WINE, True, PP_ALIGN.CENTER)
    if i == 0:
        line(s, x+.38, 3.23, x+1.98, 3.23, fill=MUTED, width=1)
        line(s, x+.38, 3.23, x+.38, 2.52, fill=MUTED, width=1)
        line(s, x+.48, 3.13, x+1.91, 2.58, fill=GREEN, width=2)
        for dx, dy in [(0.57,3.04),(.83,2.88),(1.2,2.99),(1.45,2.69),(1.75,2.73)]:
            dot(s, x+dx, dy, diameter=.09)
    elif i == 1:
        mini_tree(s, x+.58, 2.52, 1.2, .72)
    elif i in (2, 3):
        for j in range(3):
            mini_tree(s, x+.14+j*.72, 2.58+(.09*j if i == 3 else 0), .62, .5,
                      branches=False, fill=GREEN if i == 3 and j == 1 else WINE)
    else:
        for j in range(3):
            mini_tree(s, x+.12+j*.74, 2.59, .54, .52, branches=False)
            if j < 2:
                arrow(s, x+.68+j*.74, 2.81, .12, .14)
    txt(s, subtitle, x+.1, 3.47, 2.15, .4, 13, MUTED, False, PP_ALIGN.CENTER)
shape(s, 1.35, 4.34, 10.65, 1.45, PALE)
txt(s, "Ejemplo real · primera regla del árbol de decisión", 1.65, 4.55, 9.9, .4, 17, WINE, True, PP_ALIGN.CENTER)
txt(s, f"Media histórica del usuario ≤ {root_threshold:.3f}".replace(".", ",") + "   →   ramas diferentes",
    1.65, 5.12, 9.9, .45, 18, INK, True, PP_ALIGN.CENTER)
txt(s, "Esquemas simplificados; la regla es una división real, no el árbol completo.", 1.0, 6.15, 11.3, .4, 15, MUTED, False, PP_ALIGN.CENTER)

# 11. Measured performance
s = heading("Seleccioné el menor error en validación", "Resultados · técnica", 11,
            "Técnica. MAE es la diferencia absoluta media entre la nota real y la estimada. En validation, HistGradientBoosting obtuvo 0,4553, apenas inferior a Random Forest con 0,4562; la media global obtuvo 0,5314. La tabla muestra además resultados en test, tras reajustar con train y validation; test no decide el ganador.",
            "Fuente: model_comparison.json · muestras de 2.000")
shape(s, .72, 1.65, 7.15, 4.96, WHITE)
pic(s, paths["scores"], .87, 1.85, 6.9, description="MAE de validación para cinco modelos y media global; menor es mejor.")
shape(s, 8.05, 1.65, 4.56, 4.96, WHITE)
txt(s, "MAE / RMSE", 8.31, 1.91, 4.0, .35, 16, WINE, True)
txt(s, "Modelo", 8.3, 2.37, 1.5, .35, 12, MUTED, True)
for xx, label in [(9.9, "Val."), (10.75, "Test"), (11.55, "RMSE")]:
    txt(s, label, xx, 2.37, .8, .35, 12, MUTED, True)
rows = [("Ridge","Ridge"),("Árbol","DecisionTree"),("Random F.","RandomForest"),
        ("Extra Trees","ExtraTrees"),("HistGradient","HistGradientBoosting")]
for i, (label, key) in enumerate(rows):
    v=REPORT["validation_metrics"][key]["mae"]
    t=REPORT["test_metrics"][key]["mae"]
    rmse=REPORT["test_metrics"][key]["rmse"]
    y=2.84+i*.55
    txt(s, label, 8.3, y, 1.55, .35, 13, GREEN if key=="HistGradientBoosting" else INK, key=="HistGradientBoosting")
    for xx,value in [(9.9,v),(10.75,t),(11.55,rmse)]:
        txt(s, f"{value:.3f}".replace(".", ","), xx, y, .75, .35, 13, INK)
txt(s, "Test: modelos reajustados con train + validation.", 8.3, 5.9, 3.9, .5, 12, MUTED)

# 12. Test + uncertainty
s = heading("En test, la diferencia es muy pequeña", "Incertidumbre · técnica", 12,
            f"Técnica. En las mismas dos mil filas de {len(grouped)} usuarios, tras reajustar, ambos modelos rondan 0,438 estrellas de MAE. Un bootstrap pareado exploratorio por usuario, con diez mil remuestreos y semilla 42, da un intervalo del 95 por ciento para HistGradientBoosting menos Random Forest de {ci_low:.4f} a {ci_high:.4f}; incluye cero. Es condicionado a esta muestra y no prueba equivalencia ni superioridad; test no cambia la elección.",
            "Fuente: .joblib + muestra test · bootstrap por usuario")
shape(s, .72, 1.7, 7.5, 4.85, WHITE)
pic(s, paths["bootstrap"], .95, 1.93, 7.1, description="Distribución bootstrap de la diferencia pareada de MAE. El intervalo incluye cero.")
shape(s, 8.47, 1.7, 4.15, 4.85, PALE)
txt(s, "MAE TEST", 8.75, 2.0, 3.55, .35, 15, WINE, True)
txt(s, "HistGradientBoosting", 8.75, 2.52, 3.5, .4, 15, INK)
txt(s, f"{REPORT['test_metrics']['HistGradientBoosting']['mae']:.4f}".replace(".", ","), 8.75, 2.93, 3.3, .5, 26, WINE, True)
txt(s, "Random Forest", 8.75, 3.7, 3.4, .4, 15, INK)
txt(s, f"{REPORT['test_metrics']['RandomForest']['mae']:.4f}".replace(".", ","), 8.75, 4.1, 3.3, .5, 26, WINE, True)
txt(s, f"IC 95 % de la diferencia:\n[{ci_low:.4f}, {ci_high:.4f}]".replace(".", ","), 8.75, 4.91, 3.5, .85, 15, INK, True)
txt(s, "Exploratorio; incluye cero y no cambia la selección.", 1.0, 6.62, 11.4, .35, 14, MUTED, False, PP_ALIGN.CENTER)

# 13. Demo
s = heading("Una demo para contrastar predicción y realidad", "Experiencia", 13,
            "Negocio. La aplicación permite elegir una persona anónima, mirar su historial y comparar notas estimadas con valoraciones reales de 2021. Es una demostración retrospectiva: los vinos candidatos son conocidos por eventos posteriores y las predicciones se refieren a fechas diferentes.",
            "Fuente: app Streamlit · prueba retrospectiva")
pic(s, paths["demo"], 1.03, 1.92, 11.27, .92, "Animación: usuario, historial, predicción y comparación.")
for x, t, b in [(1.03,"1. Persona","Selecciona un usuario anónimo."),
                (4.2,"2. Preferencias","Consulta su historial y atributos."),
                (7.37,"3. Modelo","Ordena puntuaciones estimadas."),
                (10.26,"4. Contraste","Muestra nota real y error.")]:
    txt(s,t,x,3.28,2.4,.4,16,WINE,True)
    txt(s,b,x,3.78,2.42,.8,15,INK)
shape(s, 1.0, 5.15, 11.3, .94, PALE)
txt(s, "No es una recomendación simultánea sobre todo el catálogo.", 1.22, 5.43, 10.85, .4, 19, WINE, True, PP_ALIGN.CENTER)

# 14. Business outcomes
s = heading("Del prototipo al valor: hipótesis que hay que medir", "Negocio", 14,
            "Negocio. Una reducción del error puede ayudar al descubrimiento, pero no demuestra satisfacción ni ventas. Un piloto debería comparar con una lista de popularidad y medir interacción, satisfacción, conversión, coste e integración. El retorno no se ha medido.")
for x,n,t,b in [(.75,"01","Descubrimiento","¿La persona explora recomendaciones?"),
                 (4.85,"02","Experiencia","¿Son relevantes y comprensibles?"),
                 (8.95,"03","Viabilidad","¿Compensa el coste de integrarlas?")]:
    card(s,x,2.0,3.62,2.75,n,t,b)
chip(s,1.15,5.25,10.95,"INTERACCIÓN  ·  SATISFACCIÓN  ·  CONVERSIÓN  ·  COSTE",PALE,WINE,15)
txt(s,"Sin piloto no hay impacto comercial ni ROI demostrados.",1.0,6.12,11.3,.4,17,MUTED,False,PP_ALIGN.CENTER)

# 15. Conclusions and roadmap
s = heading("Conclusión: viable como prototipo, no como producto", "Decisión y próximos pasos", 15,
            "Negocio. Hay historial suficiente para estudiar personalización y el modelo supera la media global en esta muestra. El siguiente paso es recoger datos propios con consentimiento, evaluar usuarios y vinos nuevos, comparar ranking con una referencia y medir un piloto real. Debemos revisar licencia, disponibilidad histórica y costes antes de desplegar.")
shape(s, .75, 1.8, 5.05, 4.65, BURGUNDY)
txt(s, "Lo que sabemos", 1.05, 2.1, 4.35, .45, 20, WHITE, True)
txt(s, "✓ Hay historial\n✓ El MAE mejora frente a la media\n✓ Existe una demo comprobable", 1.05, 2.84, 4.2, 1.9, 19, WHITE)
txt(s, "Aún no sabemos el impacto real.", 1.05, 5.52, 4.2, .55, 17, "#e8dadd", True)
for i,(n,title,body) in enumerate([("1","Datos propios","Actuales y con consentimiento."),
                                  ("2","Evaluación realista","Catálogo disponible y usuarios nuevos."),
                                  ("3","Piloto controlado","Medir experiencia, conversión y coste.")]):
    y=1.86+i*1.48
    shape(s,6.08,y,6.45,1.25,WHITE)
    txt(s,n,6.32,y+.24,.45,.5,23,WINE,True)
    txt(s,title,6.9,y+.2,5.2,.35,17,INK,True)
    txt(s,body,6.9,y+.65,5.2,.35,14,MUTED)

prs.core_properties.title = "MySumiller: de los datos al gusto personal"
prs.core_properties.subject = "Presentación visual de un prototipo académico de recomendación"
prs.save(OUT)
with zipfile.ZipFile(OUT) as z:
    gifs = [n for n in z.namelist() if n.startswith("ppt/media/") and n.endswith(".gif")]
if len(prs.slides) != 15 or len(gifs) != 3:
    raise RuntimeError(f"Entrega incompleta: {len(prs.slides)} diapositivas, {len(gifs)} GIF")
print("Presentación:", OUT)
print("Diapositivas:", len(prs.slides), "| GIF incrustados:", len(gifs))
print("Test:", len(SAMPLE), "ratings,", len(grouped), "usuarios")
print(f"Diferencia MAE HistGradientBoosting-RandomForest: {observed_diff:.8f}")
print(f"Bootstrap por usuario, 10.000 réplicas, IC 95%: [{ci_low:.8f}, {ci_high:.8f}]")
TEMP_DIR.cleanup()
