import base64
import io
import json
import pickle
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent

st.set_page_config(page_title="Pumpsight", page_icon=str(APP_DIR / "favicon.png"), layout="wide")

# Model class -> label, colour, plain-language meaning
STATUS = {
    1: ("Functional", "#4DB6D0", "This pump is most likely working."),
    2: ("Needs repair", "#F2B705", "This pump most likely works but needs repair."),
    0: ("Not functional", "#E5735A", "This pump is most likely out of service."),
}
QUANTITY = {
    "enough": "Enough",
    "insufficient": "Insufficient",
    "seasonal": "Seasonal",
    "dry": "Dry",
    "unknown": "Unknown",
}
SOURCE_LABELS = {"machine dbh": "Machine-drilled borehole", "hand dtw": "Hand-drilled tube well"}
TEAM = [
    ("Muhammad Arsyan Rahmani", "00000106462", "arsyan.png"),
    ("Quenessa Salamintargo", "00000089201", "quenessa.png"),
    ("Lucky Bima Bahari Guslau", "00000107738", "lucky.png"),
    ("Kenneth Edbert Aliwarga", "00000080925", "kenneth.png"),
    ("Muhammad Faiq Hakim Ulinnuha", "00000110782", "hakim.png"),
]


@st.cache_resource(show_spinner="Loading the model…")
def load_model():
    model = joblib.load(ROOT / "notebooks/random_forest_model.pkl")
    model.n_jobs = 1  # faster than starting threads for a handful of rows
    preprocessor = pickle.loads((ROOT / "notebooks/preprocessor.pkl").read_bytes())
    return model, preprocessor


@st.cache_data
def load_lookup():
    return json.loads((APP_DIR / "lookup.json").read_text(encoding="utf-8"))


@st.cache_data
def load_background():
    return base64.b64encode((APP_DIR / "contours.svg").read_bytes()).decode()


@st.cache_data
def load_photo(filename):
    img = ImageOps.exif_transpose(Image.open(ROOT / "photos" / filename)).convert("RGB")
    img = ImageOps.fit(img, (192, 192), centering=(0.5, 0.2))
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode()


try:
    model, preprocessor = load_model()
    lookup = load_lookup()
except Exception as e:
    st.error(f"The model could not be loaded: {e}")
    st.stop()

districts = lookup["districts"]


def predict(rows):
    """Return class probabilities, one row per input dict."""
    df = pd.DataFrame(rows)[preprocessor["used_columns"]]
    for col in preprocessor["categorical_cols"]:
        mapping = preprocessor["label_mappings"][col]
        df[col] = [mapping.get(v, -1) for v in df[col]]
    num = preprocessor["numerical_cols"]
    df[num] = preprocessor["scaler"].transform(df[num])
    return model.predict_proba(df)


def label(value):
    return SOURCE_LABELS.get(value, value[:1].upper() + value[1:])


# ---------- Form state ----------
def apply_district():
    info = districts[st.session_state.lga]
    st.session_state.basin = info["basins"][0]
    st.session_state.gps_height = info["gps_height"]


def apply_region():
    st.session_state.lga = min(d for d, i in districts.items() if i["region"] == st.session_state.region)
    apply_district()


def apply_example(name):
    row = lookup["examples"][name]
    for key in ("region", "lga", "basin", "gps_height", "quantity", "source", "extraction_type_class",
                "waterpoint_type", "installer", "payment_type"):
        st.session_state[key] = row[key]
    st.session_state.amount_tsh = int(row["amount_tsh"])
    st.session_state.year_unknown = row["construction_year"] == 0
    if row["construction_year"]:
        st.session_state.construction_year = row["construction_year"]


if "region" not in st.session_state:
    apply_example("functional")

# ---------- Styles ----------
st.html("""
<style>
.stMainBlockContainer { max-width: 1180px; padding-top: 3.5rem; }
.ps-title { font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: 0; letter-spacing: -.01em; }
.ps-lead { font-size: 1.1rem; line-height: 1.5; max-width: 60ch; margin: .5rem 0 0; color: #41606B; }
.st-key-form h3 { font-size: 1.2rem; font-weight: 600; padding: 0 0 .6rem; }
.st-key-form [class*="st-key-card_"] { background: #fff; }
.stButton button { background: #fff; }
.st-key-result { background: #12303B; border-radius: 10px; padding: 1.6rem; }
.ps-result { color: #fff; }
.ps-verdict { font-size: 2.3rem; font-weight: 700; line-height: 1.1; margin: 0; }
.ps-meaning { margin: .5rem 0 1.4rem; color: #C6D9DF; line-height: 1.45; }
.ps-row { display: flex; justify-content: space-between; font-weight: 500; margin-bottom: .3rem; }
.ps-row span:last-child { font-variant-numeric: tabular-nums; }
.ps-track { height: 12px; border-radius: 3px; background: #2A4B57; margin-bottom: .95rem; overflow: hidden; }
.ps-fill { height: 100%; transition: width .35s ease; }
.ps-sub { font-weight: 600; margin: 1.3rem 0 .2rem; padding-top: 1.2rem; border-top: 1px solid #2F525F; }
.ps-note { color: #C6D9DF; font-size: .92rem; line-height: 1.45; margin: 0 0 .7rem; }
.ps-table { width: 100%; border-collapse: collapse; }
.ps-table td { padding: .32rem 0; border: 0; color: #C6D9DF; }
.ps-table td:last-child { text-align: right; font-variant-numeric: tabular-nums; }
.ps-table tr.on td { color: #fff; font-weight: 600; }
.stHeader { background: transparent; }
.ps-side { font-size: 1.2rem; font-weight: 600; padding: 0; margin: 0 0 .6rem; }
.stSidebar p { line-height: 1.5; margin: 0 0 .7rem; }
.ps-team > div { display: flex; align-items: center; gap: .8rem; margin-bottom: .9rem; }
.ps-team img { width: 52px; height: 52px; border-radius: 6px; flex: none; }
.ps-team p { margin: 0; line-height: 1.3; }
.ps-team strong { display: block; font-weight: 600; }
.ps-team span { color: #41606B; font-size: .9rem; }
@media (min-width: 900px) {
  .stColumn:has(.st-key-result):not(:has(.st-key-form)) { position: sticky; top: 4rem; align-self: flex-start; }
}
@media (max-width: 640px) { .ps-title { font-size: 2rem; } }
@media (prefers-reduced-motion: reduce) { .ps-fill { transition: none; } }
</style>
""")

st.html(f"""
<style>
.stApp {{ background: #F3F7F8 url("data:image/svg+xml;base64,{load_background()}") center / cover no-repeat; }}
</style>
""")

# ---------- Sidebar ----------
with st.sidebar:
    st.html("""
    <h2 class="ps-side">About the model</h2>
    <p>Pumpsight uses a random forest trained on 59,400 water points in Tanzania, using 15 features.</p>
    <p>It reached 81% accuracy on a test set where the three statuses were balanced with synthetic
    examples (SMOTE), so accuracy on real pumps may be lower.</p>
    <p>Use the result to decide which pumps to inspect first, not as a replacement for an inspection.</p>
    """)
    st.html('<h2 class="ps-side">Team</h2><div class="ps-team">' + "".join(
        f'<div><img src="data:image/jpeg;base64,{load_photo(photo)}" alt="">'
        f"<p><strong>{member}</strong><span>{student_id}</span></p></div>"
        for member, student_id, photo in TEAM
    ) + "</div>")

# ---------- Header ----------
st.html("""
<h1 class="ps-title">Pumpsight</h1>
<p class="ps-lead">Describe a water pump in Tanzania and see whether it is likely to be working,
in need of repair, or out of service.</p>
""")

with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown("Try a real pump:", width="content")
    for name, text in (("functional", "Working"), ("functional needs repair", "Needs repair"),
                       ("non functional", "Out of service")):
        st.button(text, key=f"example_{name}", on_click=apply_example, args=(name,))

form_col, result_col = st.columns([1.55, 1], gap="large")

# ---------- Form ----------
with form_col, st.container(key="form", gap="medium"):
    with st.container(border=True, key="card_water"):
        st.subheader("Water", anchor=False)
        st.segmented_control("Water quantity", list(QUANTITY), format_func=QUANTITY.get, key="quantity")
        a, b = st.columns(2)
        a.selectbox("Water source", sorted(preprocessor["label_mappings"]["source"]), format_func=label, key="source")
        b.number_input("Water head (TSH)", 0, 350000, step=5, key="amount_tsh",
                       help="Total static head: the amount of water available to the pump. "
                            "Use 0 if it was not recorded, as in 70% of the training data.")

    with st.container(border=True, key="card_location"):
        st.subheader("Location", anchor=False)
        a, b = st.columns(2)
        a.selectbox("Region", sorted({i["region"] for i in districts.values()}), key="region", on_change=apply_region)
        b.selectbox("District", sorted(d for d, i in districts.items() if i["region"] == st.session_state.region),
                    key="lga", on_change=apply_district)
        a, b = st.columns(2)
        a.selectbox("Water basin", districts[st.session_state.lga]["basins"], key="basin")
        b.number_input("Altitude (m)", -90, 2800, step=10, key="gps_height",
                       help="Filled in with the typical value for the district. Change it if you know the exact altitude.")

    with st.container(border=True, key="card_pump"):
        st.subheader("Pump", anchor=False)
        a, b = st.columns(2)
        a.selectbox("How water is extracted", sorted(preprocessor["label_mappings"]["extraction_type_class"]),
                    format_func=label, key="extraction_type_class")
        b.selectbox("Water point type", sorted(lookup["waterpoint_groups"]), format_func=label, key="waterpoint_type")
        year_unknown = st.session_state.get("year_unknown", False)
        st.slider("Construction year", 1960, 2013, key="construction_year", disabled=year_unknown)
        st.checkbox("I don't know the construction year", key="year_unknown")

    with st.container(border=True, key="card_management"):
        st.subheader("Management", anchor=False)
        a, b = st.columns(2)
        a.selectbox("Installer", lookup["installers"], key="installer", help="Most common first. Type to search.")
        b.selectbox("How users pay", sorted(preprocessor["label_mappings"]["payment_type"]),
                    format_func=label, key="payment_type")

# ---------- Result ----------
s = st.session_state
quantity = s.quantity or "unknown"  # the control can be deselected
pump = {
    "quantity": quantity,
    "quantity_group": quantity,
    "source": s.source,
    "amount_tsh": s.amount_tsh,
    "lga": s.lga,
    "region": s.region,
    "region_code": districts[s.lga]["region_code"],
    "basin": s.basin,
    "gps_height": s.gps_height,
    "construction_year": 0 if s.year_unknown else s.construction_year,
    "extraction_type_class": s.extraction_type_class,
    "waterpoint_type": s.waterpoint_type,
    "waterpoint_type_group": lookup["waterpoint_groups"][s.waterpoint_type],
    "installer": s.installer,
    "payment_type": s.payment_type,
}
# Row 0 is the pump itself; the rest are the same pump with another water quantity.
options = [q for q in QUANTITY if q != "unknown"]
proba = predict([pump] + [{**pump, "quantity": q, "quantity_group": q} for q in options])
order = list(model.classes_)
chance = {k: float(proba[0][order.index(k)]) for k in STATUS}
verdict = max(chance, key=chance.get)
name, _, meaning = STATUS[verdict]
if chance[verdict] < 0.5:
    meaning = "No status is clearly ahead, so treat this as uncertain."

bars = "".join(
    f'<div class="ps-row"><span>{n}</span><span>{chance[k]:.0%}</span></div>'
    f'<div class="ps-track"><div class="ps-fill" style="width:{chance[k]:.1%};background:{color}"></div></div>'
    for k, (n, color, _) in STATUS.items()
)
rows = "".join(
    f'<tr class="{"on" if q == quantity else ""}"><td>{QUANTITY[q]}{" (selected)" if q == quantity else ""}</td>'
    f"<td>{proba[i + 1][order.index(1)]:.0%}</td></tr>"
    for i, q in enumerate(options)
)
with result_col, st.container(key="result"):
    st.html(f"""
    <div class="ps-result" role="status">
      <p class="ps-verdict">{name}</p>
      <p class="ps-meaning">{meaning}</p>
      {bars}
      <p class="ps-sub">Chance of working by water quantity</p>
      <p class="ps-note">The model's estimate for this same pump if only the water quantity were different.</p>
      <table class="ps-table">{rows}</table>
    </div>
    """)
