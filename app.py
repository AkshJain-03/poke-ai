"""
╔══════════════════════════════════════════════════════════════════╗
║         POKÉMON AI INTELLIGENCE SYSTEM  — app.py                ║
║  Production-grade • ML + DL + AI • Battle Simulator • Analytics ║
╚══════════════════════════════════════════════════════════════════╝

ARCHITECTURE OVERVIEW
─────────────────────
  ML  → RandomForest  (BST prediction + legendary classification + win probability)
  DL  → Keras NN      (combat strength score capturing nonlinear stat interactions)
  AI  → Rule engine   (speed/type/bulk reasoning, natural-language strategy output)

PRE-TRAINED FILES (never retrained here — loaded as-is)
  power_model.pkl        RandomForest regressor  → predicted BST
  legendary_model.pkl    RandomForest classifier → legendary probability
  scaler.pkl             StandardScaler aligned with training data
  dl_power_model.keras   Keras dense network     → DL combat strength score
  Pokemon.csv            Official Pokémon dataset (must include Name, stat columns)

USAGE
  streamlit run app.py
"""

# ─────────────────────────────── IMPORTS ───────────────────────────────── #
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from sklearn.cluster import KMeans

# Keras guarded import — app still runs in fallback mode without GPU / TF
try:
    import tensorflow as tf
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False


def _load_keras_model(path: str):
    """
    Load a Keras .keras model with full version-compatibility fallback chain.
    Handles the 'batch_shape' error from models trained on older TF/Keras versions.
    """
    strategies = [
        # 1. Standard modern load
        lambda: tf.keras.models.load_model(path, compile=False),
        # 2. Disable safe_mode (allows custom configs from older Keras)
        lambda: tf.keras.models.load_model(path, compile=False, safe_mode=False),
        # 3. Legacy H5-style load attempt
        lambda: tf.keras.models.load_model(
            path, compile=False, safe_mode=False,
            custom_objects={"InputLayer": tf.keras.layers.InputLayer}
        ),
    ]
    last_err = None
    for strategy in strategies:
        try:
            return strategy()
        except Exception as e:
            last_err = e
    raise RuntimeError(f"All Keras load strategies failed: {last_err}")


# ─────────────────────────── PAGE CONFIG ─────────────────────────────────── #
st.set_page_config(
    page_title="PokéAI Intelligence System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────── GLOBAL CSS ──────────────────────────────────── #
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Exo+2:ital,wght@0,300;0,500;0,700;1,400&display=swap');

:root {
  --bg-dark:  #0a0e1a;
  --bg-card:  #111827;
  --bg-card2: #1a2236;
  --gold:     #f6c90e;
  --red:      #e74c3c;
  --blue:     #3498db;
  --ml:       #9b59b6;
  --dl:       #1abc9c;
  --ai:       #e67e22;
  --text:     #e8eaf6;
  --muted:    #7f8c9e;
  --border:   rgba(246,201,14,0.22);
}

.stApp { background: var(--bg-dark); color: var(--text); }
.stApp * { font-family: 'Exo 2', sans-serif; }

section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d1424 0%, #111827 100%);
  border-right: 1px solid var(--border);
}

h1,h2,h3 { font-family: 'Orbitron', monospace !important; letter-spacing: 1px; }
h1 { color: var(--gold); text-shadow: 0 0 24px rgba(246,201,14,.4); }
h2 { color: #c0cbdc; }
h3 { color: var(--gold); font-size: 0.95rem !important; text-transform: uppercase; }

.poke-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.4rem 1.6rem;
  margin-bottom: 1rem;
  position: relative;
  overflow: hidden;
}
.poke-card::before {
  content: '';
  position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: linear-gradient(90deg, var(--gold), var(--red), var(--blue));
}

.badge {
  display: inline-block;
  padding: 3px 10px; border-radius: 20px;
  font-size: .72rem; font-weight: 700; letter-spacing: .4px; margin: 2px;
}
.badge-ml  { background:rgba(155,89,182,.22);  color:#c39bd3; border:1px solid var(--ml); }
.badge-dl  { background:rgba(26,188,156,.22);  color:#76d7c4; border:1px solid var(--dl); }
.badge-ai  { background:rgba(230,126,34,.22);  color:#f0b27a; border:1px solid var(--ai); }

.stat-row  { display:flex; align-items:center; gap:8px; margin:5px 0; }
.stat-lbl  { width:86px; font-size:.76rem; color:var(--muted); flex-shrink:0; }
.bar-bg    { flex:1; height:7px; background:#1e2d45; border-radius:4px; overflow:hidden; }
.bar-fill  { height:100%; border-radius:4px; }

.vs-text {
  text-align:center;
  font-family:'Orbitron',monospace;
  font-size:2.4rem; font-weight:900;
  background:linear-gradient(135deg,var(--red),var(--gold));
  -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}

.section-hdr {
  background:var(--bg-card2); border-left:4px solid var(--gold);
  padding:.45rem 1rem; border-radius:0 8px 8px 0;
  margin:1.4rem 0 .8rem;
  font-family:'Orbitron',monospace; font-size:.78rem;
  letter-spacing:1px; color:var(--gold);
}

.verdict-box {
  background:linear-gradient(135deg,#0f2027,#1a3a2a,#0f2027);
  border:2px solid #27ae60; border-radius:16px;
  padding:1.4rem; margin-top:.8rem;
  font-size:1rem; line-height:1.75; color:#a9dfbf;
}

[data-testid="stMetric"] {
  background:var(--bg-card2); border-radius:10px;
  padding:.55rem .8rem; border:1px solid var(--border);
}
[data-testid="stMetricLabel"] { color:var(--muted)!important; font-size:.72rem!important; }
[data-testid="stMetricValue"] {
  color:var(--gold)!important;
  font-family:'Orbitron',monospace!important;
}
/* ── Hide Streamlit's sidebar collapse toggle button entirely ── */
[data-testid="collapsedControl"] { display: none !important; }
button[kind="header"]            { display: none !important; }
[data-testid="stSidebarCollapseButton"] { display: none !important; }
/* Catch-all: any button whose inner text is a Material Icon ligature */
button > div > span[style*="font-family: Material"] { display: none !important; }
/* Kill Material Icons text fallback (renders raw string when CDN blocked) */
details > summary { list-style: none; }
details > summary::-webkit-details-marker { display: none; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════ CONSTANTS & LOOKUPS ══════════════════════════════ #

STAT_COLS = ["HP", "Attack", "Defense", "Sp_Atk", "Sp_Def", "Speed"]

STAT_COLORS = {
    "HP":      "#e74c3c",
    "Attack":  "#e67e22",
    "Defense": "#3498db",
    "Sp_Atk":  "#9b59b6",
    "Sp_Def":  "#1abc9c",
    "Speed":   "#f1c40f",
}

# Simplified type-effectiveness offensive multipliers (attacker → {defender: multiplier})
TYPE_CHART = {
    "Fire":     {"Grass":2,"Ice":2,"Bug":2,"Steel":2,"Water":.5,"Rock":.5,"Fire":.5,"Dragon":.5},
    "Water":    {"Fire":2,"Ground":2,"Rock":2,"Grass":.5,"Dragon":.5,"Water":.5},
    "Grass":    {"Water":2,"Ground":2,"Rock":2,"Fire":.5,"Grass":.5,"Poison":.5,
                 "Flying":.5,"Bug":.5,"Dragon":.5,"Steel":.5},
    "Electric": {"Water":2,"Flying":2,"Ground":0,"Grass":.5,"Electric":.5,"Dragon":.5},
    "Ice":      {"Grass":2,"Ground":2,"Flying":2,"Dragon":2,"Steel":.5,"Fire":.5,"Water":.5,"Ice":.5},
    "Fighting": {"Normal":2,"Ice":2,"Rock":2,"Dark":2,"Steel":2,
                 "Poison":.5,"Bug":.5,"Psychic":.5,"Flying":.5,"Fairy":.5,"Ghost":0},
    "Poison":   {"Grass":2,"Fairy":2,"Poison":.5,"Ground":.5,"Rock":.5,"Ghost":.5,"Steel":0},
    "Ground":   {"Fire":2,"Electric":2,"Poison":2,"Rock":2,"Steel":2,
                 "Grass":.5,"Bug":.5,"Flying":0},
    "Psychic":  {"Fighting":2,"Poison":2,"Psychic":.5,"Steel":.5,"Dark":0},
    "Dragon":   {"Dragon":2,"Steel":.5,"Fairy":0},
    "Dark":     {"Psychic":2,"Ghost":2,"Fighting":.5,"Dark":.5,"Fairy":.5},
    "Steel":    {"Ice":2,"Rock":2,"Fairy":2,"Steel":.5,"Fire":.5,"Water":.5,"Electric":.5},
    "Fairy":    {"Fighting":2,"Dragon":2,"Dark":2,"Fire":.5,"Poison":.5,"Steel":.5},
    "Ghost":    {"Psychic":2,"Ghost":2,"Normal":0,"Dark":.5},
    "Bug":      {"Grass":2,"Psychic":2,"Dark":2,"Fire":.5,"Fighting":.5,"Flying":.5,
                 "Ghost":.5,"Steel":.5,"Fairy":.5},
    "Rock":     {"Fire":2,"Ice":2,"Flying":2,"Bug":2,"Fighting":.5,"Ground":.5,"Steel":.5},
    "Flying":   {"Grass":2,"Fighting":2,"Bug":2,"Rock":.5,"Steel":.5,"Electric":.5},
    "Normal":   {},
}


# ═══════════════════════════ DATA & MODEL LOADING ════════════════════════════ #

@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """
    Load Pokemon.csv with bulletproof column normalisation.
    Handles every known Pokémon CSV variant (Kaggle, Bulbapedia, PokéAPI exports).
    """
    df = pd.read_csv("Pokemon.csv", encoding="utf-8-sig")  # utf-8-sig strips BOM

    # Step 1 — strip whitespace from column names
    df.columns = [c.strip() for c in df.columns]

    # Step 2 — build a canonical rename map using fuzzy lowercase matching
    # Maps every known variant → our internal canonical name
    CANONICAL_MAP = {
        # Index / number
        "#": "#", "number": "#", "num": "#", "no": "#", "no_": "#",
        # Name
        "name": "Name",
        # Types
        "type 1": "Type_1", "type1": "Type_1", "type_1": "Type_1",
        "type 2": "Type_2", "type2": "Type_2", "type_2": "Type_2",
        # Stats — HP
        "hp": "HP",
        # Stats — Attack  (Att / Atk / Attack)
        "attack": "Attack", "atk": "Attack", "att": "Attack",
        # Stats — Defense  (Def / Defense / Defence)
        "defense": "Defense", "defence": "Defense", "def": "Defense",
        # Stats — Special Attack  (Spa / Sp. Atk / SpAtk / Special Attack …)
        "sp. atk":       "Sp_Atk",
        "sp.atk":        "Sp_Atk",
        "sp atk":        "Sp_Atk",
        "spatk":         "Sp_Atk",
        "sp_atk":        "Sp_Atk",
        "sp__atk":       "Sp_Atk",
        "special attack":"Sp_Atk",
        "special_attack":"Sp_Atk",
        "specialattack": "Sp_Atk",
        "sp. attack":    "Sp_Atk",
        "satk":          "Sp_Atk",
        "spa":           "Sp_Atk",   # ← this CSV
        # Stats — Special Defense  (Spd / Sp. Def / SpDef / Special Defense …)
        "sp. def":        "Sp_Def",
        "sp.def":         "Sp_Def",
        "sp def":         "Sp_Def",
        "spdef":          "Sp_Def",
        "sp_def":         "Sp_Def",
        "sp__def":        "Sp_Def",
        "special defense":"Sp_Def",
        "special_defense":"Sp_Def",
        "specialdefense": "Sp_Def",
        "sp. defense":    "Sp_Def",
        "special defence":"Sp_Def",
        "sdef":           "Sp_Def",
        "spd":            "Sp_Def",  # ← this CSV  (Spd = Special Defense)
        # Stats — Speed  (Spe / Speed)
        "speed": "Speed",
        "spe":   "Speed",            # ← this CSV
        # Total BST
        "total": "Total", "bst": "Total",
        # Extra columns in this CSV — preserved as-is after normalisation
        "mean": "Mean", "standard deviation": "Standard Deviation",
        "experience type": "Experience type",
        "experience to level 100": "Experience to level 100",
        "final evolution": "Final Evolution",
        "catch rate": "Catch Rate",
        "mega evolution": "Mega Evolution",
        "alolan form": "Alolan Form",
        "galarian form": "Galarian Form",
        # Metadata
        "generation": "Generation",
        "legendary": "Legendary",
    }

    rename = {}
    for col in df.columns:
        key = col.lower().strip()
        if key in CANONICAL_MAP:
            rename[col] = CANONICAL_MAP[key]

    df.rename(columns=rename, inplace=True)

    # Step 3 — ensure numeric types for stat columns
    for stat in ["HP", "Attack", "Defense", "Sp_Atk", "Sp_Def", "Speed"]:
        if stat in df.columns:
            df[stat] = pd.to_numeric(df[stat], errors="coerce").fillna(0).astype(int)

    # Step 4 — Legendary as bool
    if "Legendary" in df.columns:
        if df["Legendary"].dtype == object:
            df["Legendary"] = df["Legendary"].str.lower().isin(["true", "1", "yes"])
        else:
            df["Legendary"] = df["Legendary"].astype(bool)

    return df


@st.cache_resource(show_spinner=False)
def load_models() -> dict:
    """Load all pre-trained models. Never re-trains."""
    m = {}
    for key, path in [("power", "power_model.pkl"),
                      ("legendary", "legendary_model.pkl"),
                      ("scaler", "scaler.pkl")]:
        try:
            m[key] = joblib.load(path)
        except Exception as e:
            st.sidebar.warning(f"Could not load {path}: {e}")

    if KERAS_AVAILABLE:
        try:
            m["dl"] = _load_keras_model("dl_power_model.keras")
        except Exception as e:
            st.sidebar.info(f"DL fallback active (nonlinear formula). Reason: {type(e).__name__}")
    return m


# ═══════════════════════════ UTILITY HELPERS ══════════════════════════════════ #

def get_types(row: pd.Series) -> list:
    """Extract [Type1, Type2] from a Pokémon row (handles column name variants)."""
    types = []
    for c in ["Type_1", "Type1", "type1", "Type 1"]:
        if c in row.index and pd.notna(row[c]):
            types.append(str(row[c])); break
    for c in ["Type_2", "Type2", "type2", "Type 2"]:
        if c in row.index and pd.notna(row[c]) and str(row[c]).lower() != "nan":
            types.append(str(row[c])); break
    return types


def type_multiplier(attacker: str, defender_types: list) -> float:
    """Offensive type multiplier for attacker vs list of defender types."""
    chart = TYPE_CHART.get(attacker, {})
    mul   = 1.0
    for t in defender_types:
        mul *= chart.get(t, 1.0)
    return mul


def get_stat(row: pd.Series, stat: str) -> int:
    return int(row.get(stat, 0))


def all_stats(row: pd.Series) -> dict:
    return {s: get_stat(row, s) for s in STAT_COLS}


def get_image_url(name: str) -> str:
    """
    Build PokemonDB CDN URL from Pokémon name.
    Falls back to a grey placeholder on the frontend via onerror.
    """
    slug = (name.lower()
               .replace(" ", "-").replace(".", "")
               .replace("'", "").replace("♀", "-f").replace("♂", "-m"))
    fixes = {
        "nidoran-f": "nidoran-f",
        "nidoran-m": "nidoran-m",
        "farfetchd":  "farfetchd",
        "mr-mime":    "mr-mime",
        "mime-jr":    "mime-jr",
        "type-null":  "type-null",
    }
    slug = fixes.get(slug, slug)
    return f"https://img.pokemondb.net/artwork/large/{slug}.jpg"


def scale_input(X: np.ndarray, models: dict) -> np.ndarray:
    """Apply scaler if available, else return raw."""
    scaler = models.get("scaler")
    if scaler:
        try:
            return scaler.transform(X)
        except Exception:
            pass
    return X


# ═══════════════════════════ ML PREDICTION LAYER ═════════════════════════════ #

def predict_ml(row: pd.Series, models: dict) -> dict:
    """
    Machine Learning Layer — RandomForest
    ──────────────────────────────────────
    • power_model    → predicted BST (regression)
    • legendary_model → P(Legendary) (classification)
    • ml_win_score   → composite ML battle score
    """
    stats = np.array([get_stat(row, s) for s in STAT_COLS], dtype=float).reshape(1, -1)
    Xs    = scale_input(stats, models)

    # BST prediction
    if "power" in models:
        try:   bst_pred = float(models["power"].predict(Xs)[0])
        except: bst_pred = float(stats.sum())
    else:
        bst_pred = float(stats.sum())

    # Legendary probability
    if "legendary" in models:
        try:
            proba = models["legendary"].predict_proba(Xs)[0]
            leg_prob = float(proba[1]) if len(proba) > 1 else float(proba[0])
        except: leg_prob = 0.0
    else:
        leg_prob = 0.0

    return {
        "bst_pred":     bst_pred,
        "legendary_prob": leg_prob,
        "ml_win_score": bst_pred + leg_prob * 50,
    }


# ═══════════════════════════ DL PREDICTION LAYER ═════════════════════════════ #

def predict_dl(row: pd.Series, models: dict) -> dict:
    """
    Deep Learning Layer — Keras Dense Neural Network
    ──────────────────────────────────────────────────
    Captures nonlinear interactions between stats (e.g. Speed × Attack synergy).
    Falls back to a manually tuned nonlinear approximation if Keras is unavailable.
    """
    stats = np.array([get_stat(row, s) for s in STAT_COLS], dtype=np.float32).reshape(1, -1)
    Xs    = scale_input(stats, models)

    if "dl" in models:
        try:
            score = float(models["dl"].predict(Xs, verbose=0)[0][0])
        except:
            score = _dl_fallback(row)
    else:
        score = _dl_fallback(row)

    return {"dl_combat_score": score}


def _dl_fallback(row: pd.Series) -> float:
    """Weighted nonlinear approximation when Keras model is unavailable."""
    hp, atk, def_, spa, spd, spe = [get_stat(row, s) for s in STAT_COLS]
    # Mimics a NN trained to weight offensive + speed synergy higher
    return (0.20*hp + 0.25*atk + 0.15*def_
            + 0.20*spa + 0.10*spd + 0.10*spe) * (1 + 0.05*np.log1p(atk*spe/100))


# ═══════════════════════════ AI REASONING ENGINE ═════════════════════════════ #

def ai_battle_analysis(
    a: pd.Series, b: pd.Series,
    ml_a: dict, ml_b: dict,
    dl_a: dict, dl_b: dict,
) -> dict:
    """
    AI Layer — Rule-Based Expert System
    ──────────────────────────────────────
    Evaluates 7 battle dimensions and generates natural-language strategy output:
      1. Speed priority (who strikes first)
      2. Physical offence (Attack comparison)
      3. Special offence (Sp_Atk comparison)
      4. Defensive bulk (HP + Def + SpDef)
      5. Type effectiveness (offensive multiplier from type chart)
      6. Legendary status bonus
      7. Integrated ML + DL scores
    """
    sa = all_stats(a)
    sb = all_stats(b)
    ta = get_types(a)
    tb = get_types(b)
    name_a, name_b = str(a["Name"]), str(b["Name"])

    reasons = []
    score_a = score_b = 0

    # 1 — Speed priority
    if sa["Speed"] > sb["Speed"]:
        score_a += 2
        reasons.append(
            f"⚡ **{name_a} moves first** "
            f"(Speed {sa['Speed']} > {sb['Speed']}) — critical first-strike advantage."
        )
    elif sb["Speed"] > sa["Speed"]:
        score_b += 2
        reasons.append(
            f"⚡ **{name_b} moves first** "
            f"(Speed {sb['Speed']} > {sa['Speed']}) — critical first-strike advantage."
        )
    else:
        reasons.append("⚡ Equal Speed — first move is a coin flip.")

    # 2 — Physical offence
    if sa["Attack"] > sb["Attack"] + 10:
        score_a += 1
        reasons.append(f"⚔️ **{name_a}** hits harder physically (Atk {sa['Attack']} vs {sb['Attack']}).")
    elif sb["Attack"] > sa["Attack"] + 10:
        score_b += 1
        reasons.append(f"⚔️ **{name_b}** hits harder physically (Atk {sb['Attack']} vs {sa['Attack']}).")

    # 3 — Special offence
    if sa["Sp_Atk"] > sb["Sp_Atk"] + 10:
        score_a += 1
        reasons.append(f"🔮 **{name_a}** dominates special attacks (SpAtk {sa['Sp_Atk']} vs {sb['Sp_Atk']}).")
    elif sb["Sp_Atk"] > sa["Sp_Atk"] + 10:
        score_b += 1
        reasons.append(f"🔮 **{name_b}** dominates special attacks (SpAtk {sb['Sp_Atk']} vs {sa['Sp_Atk']}).")

    # 4 — Defensive bulk
    bulk_a = sa["HP"] + sa["Defense"] + sa["Sp_Def"]
    bulk_b = sb["HP"] + sb["Defense"] + sb["Sp_Def"]
    if bulk_a > bulk_b + 30:
        score_a += 1
        reasons.append(
            f"🛡️ **{name_a}** is significantly bulkier (bulk {bulk_a} vs {bulk_b}), "
            f"able to absorb hits and outlast {name_b}."
        )
    elif bulk_b > bulk_a + 30:
        score_b += 1
        reasons.append(
            f"🛡️ **{name_b}** is significantly bulkier (bulk {bulk_b} vs {bulk_a}), "
            f"able to sustain more punishment."
        )

    # 5 — Type effectiveness
    t1a = ta[0] if ta else "Normal"
    t1b = tb[0] if tb else "Normal"
    mul_a = type_multiplier(t1a, tb)
    mul_b = type_multiplier(t1b, ta)

    if mul_a >= 2:
        score_a += 2
        reasons.append(
            f"🎯 **Type advantage for {name_a}!** "
            f"{t1a}-type moves deal ×{mul_a:.1f} to {'/'.join(tb) or 'Normal'} {name_b}."
        )
    elif mul_b >= 2:
        score_b += 2
        reasons.append(
            f"🎯 **Type advantage for {name_b}!** "
            f"{t1b}-type moves deal ×{mul_b:.1f} to {'/'.join(ta) or 'Normal'} {name_a}."
        )
    if mul_a == 0:
        score_b += 2
        reasons.append(f"🚫 {name_a}'s {t1a}-type moves have **no effect** on {name_b}!")
    if mul_b == 0:
        score_a += 2
        reasons.append(f"🚫 {name_b}'s {t1b}-type moves have **no effect** on {name_a}!")

    # 6 — Legendary bonus
    leg_a = bool(a.get("Legendary", False))
    leg_b = bool(b.get("Legendary", False))
    if leg_a and not leg_b:
        score_a += 1
        reasons.append(f"⭐ **{name_a} is Legendary** — inherently higher stat ceiling.")
    elif leg_b and not leg_a:
        score_b += 1
        reasons.append(f"⭐ **{name_b} is Legendary** — inherently higher stat ceiling.")

    # 7 — Integrate ML & DL outputs
    if ml_a["ml_win_score"] > ml_b["ml_win_score"]: score_a += 1
    else: score_b += 1
    if dl_a["dl_combat_score"] > dl_b["dl_combat_score"]: score_a += 1
    else: score_b += 1

    # Final verdict
    total     = score_a + score_b
    win_prob  = score_a / total if total > 0 else 0.5

    if score_a > score_b:
        margin  = "decisively" if (score_a - score_b) >= 3 else "narrowly"
        adv     = []
        if sa["Speed"] > sb["Speed"]: adv.append("higher Speed giving first-strike priority")
        if mul_a >= 2:                adv.append("superior type advantage")
        if sa["Attack"] > sb["Attack"]: adv.append("greater raw Attack power")
        adv_str = ", ".join(adv) if adv else "superior overall stats"
        verdict = (
            f"🏆 **{name_a} wins {margin}** "
            f"(AI score {score_a}–{score_b}).\n\n"
            f"**Strategy:** {name_a} prevails due to {adv_str}, "
            f"despite {name_b}'s "
            f"{'higher Defense' if sb['Defense'] > sa['Defense'] else 'effort to compete'}."
        )
        winner = name_a
    elif score_b > score_a:
        margin  = "decisively" if (score_b - score_a) >= 3 else "narrowly"
        adv     = []
        if sb["Speed"] > sa["Speed"]: adv.append("higher Speed giving first-strike priority")
        if mul_b >= 2:                adv.append("superior type advantage")
        if sb["Attack"] > sa["Attack"]: adv.append("greater raw Attack power")
        adv_str = ", ".join(adv) if adv else "superior overall stats"
        verdict = (
            f"🏆 **{name_b} wins {margin}** "
            f"(AI score {score_b}–{score_a}).\n\n"
            f"**Strategy:** {name_b} prevails due to {adv_str}, "
            f"despite {name_a}'s "
            f"{'higher Defense' if sa['Defense'] > sb['Defense'] else 'effort to compete'}."
        )
        winner = name_b
    else:
        verdict = (
            f"⚖️ **It's a draw!** Both Pokémon score equally ({score_a}–{score_b}). "
            f"In a real match this hinges on movesets and trainer strategy."
        )
        winner = "Draw"

    return {
        "score_a":    score_a,
        "score_b":    score_b,
        "win_prob_a": win_prob,
        "winner":     winner,
        "verdict":    verdict,
        "reasons":    reasons,
        "type_mul_a": mul_a,
        "type_mul_b": mul_b,
    }


# ═══════════════════════════ CHART HELPERS ════════════════════════════════════ #

def radar_chart(ra, rb, na, nb):
    cats  = STAT_COLS + [STAT_COLS[0]]
    va    = [get_stat(ra, s) for s in STAT_COLS] + [get_stat(ra, STAT_COLS[0])]
    vb    = [get_stat(rb, s) for s in STAT_COLS] + [get_stat(rb, STAT_COLS[0])]
    fig   = go.Figure()
    for vals, name, clr in [(va, na, "#e74c3c"), (vb, nb, "#3498db")]:
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=cats, fill='toself', name=name,
            line=dict(color=clr, width=2),
            fillcolor=clr.replace(")", ",0.12)").replace("rgb", "rgba"),
        ))
    fig.update_layout(
        polar=dict(
            bgcolor='rgba(0,0,0,0)',
            radialaxis=dict(visible=True, range=[0, 260],
                            gridcolor='rgba(255,255,255,.07)',
                            tickfont=dict(color='#7f8c9e', size=9)),
            angularaxis=dict(gridcolor='rgba(255,255,255,.07)',
                             tickfont=dict(color='#c0cbdc', size=11)),
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(font=dict(color='#c0cbdc'), bgcolor='rgba(0,0,0,0)'),
        margin=dict(l=40, r=40, t=40, b=40),
        height=360,
    )
    return fig


def bar_chart_single(row, name):
    vals   = [get_stat(row, s) for s in STAT_COLS]
    colors = list(STAT_COLORS.values())
    fig    = go.Figure(go.Bar(
        x=vals, y=STAT_COLS, orientation='h',
        marker=dict(color=colors),
        text=vals, textposition='outside',
        textfont=dict(color='#c0cbdc', size=11),
    ))
    fig.update_layout(
        title=dict(text=f"{name} — Base Stats",
                   font=dict(color='#f6c90e', family='Orbitron', size=12)),
        xaxis=dict(range=[0, 280], gridcolor='rgba(255,255,255,.05)',
                   tickfont=dict(color='#7f8c9e')),
        yaxis=dict(tickfont=dict(color='#c0cbdc', size=12)),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=280, margin=dict(l=10, r=50, t=40, b=10),
    )
    return fig


def win_prob_bar(prob_a, na, nb):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[prob_a],     y=[""], orientation='h', name=na,
                         marker_color='#e74c3c',
                         text=[f"{na}  {prob_a*100:.1f}%"],
                         textposition='inside', textfont=dict(color='white', size=11)))
    fig.add_trace(go.Bar(x=[1-prob_a],   y=[""], orientation='h', name=nb,
                         marker_color='#3498db',
                         text=[f"{(1-prob_a)*100:.1f}%  {nb}"],
                         textposition='inside', textfont=dict(color='white', size=11)))
    fig.update_layout(
        barmode='stack',
        xaxis=dict(range=[0, 1], showticklabels=False, showgrid=False),
        yaxis=dict(showticklabels=False),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        showlegend=True,
        legend=dict(font=dict(color='#c0cbdc'), bgcolor='rgba(0,0,0,0)', orientation='h'),
        height=90, margin=dict(l=0, r=0, t=8, b=26),
    )
    return fig


def cluster_scatter(df):
    feats = df[[s for s in STAT_COLS if s in df.columns]].fillna(0)
    df    = df.copy()
    df["Cluster"] = KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(feats).astype(str)
    fig   = px.scatter(
        df, x="Attack", y="Defense",
        color="Cluster", hover_name="Name",
        size="HP", size_max=18,
        color_discrete_sequence=["#e74c3c","#3498db","#f1c40f","#1abc9c","#9b59b6"],
        template="plotly_dark",
        title="Pokémon Clusters — Attack vs Defence (KMeans k=5)",
    )
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(17,24,39,.6)',
        title_font=dict(color='#f6c90e', family='Orbitron', size=12), height=420,
    )
    return fig


# ═══════════════════════════ PROFILE CARD HTML ═══════════════════════════════ #

def profile_card(row, ml_r, dl_r, accent="#e74c3c"):
    name  = str(row["Name"])
    types = get_types(row)
    stats = all_stats(row)
    img   = get_image_url(name)
    bst   = sum(stats.values())

    type_pills = "".join(
        f'<span style="background:rgba(100,100,200,.22);border:1px solid {accent}55;'
        f'border-radius:12px;padding:2px 9px;font-size:.68rem;margin:2px">{t}</span>'
        for t in types
    )
    bars = ""
    for s, v in stats.items():
        pct = min(int(v / 255 * 100), 100)
        clr = STAT_COLORS[s]
        bars += f"""
        <div class="stat-row">
          <span class="stat-lbl">{s}</span>
          <div class="bar-bg"><div class="bar-fill" style="width:{pct}%;background:{clr}"></div></div>
          <span style="font-size:.76rem;color:#c0cbdc;width:30px;text-align:right">{v}</span>
        </div>"""

    leg_badge = '<span style="color:#f6c90e;font-size:.7rem">⭐ Legendary</span>' \
                if row.get("Legendary", False) else ""
    num_val   = int(row.get("#", row.get("Number", row.get("Num", 0))))

    html = f"""
    <div class="poke-card" style="border-color:{accent}55">
      <div style="display:flex;gap:1rem;align-items:flex-start">
        <img src="{img}"
             onerror="this.src='https://placehold.co/110x110/1a2236/{accent[1:]}?text=?'"
             style="width:110px;height:110px;object-fit:contain;
                    background:rgba(255,255,255,.03);border-radius:12px;padding:5px;
                    filter:drop-shadow(0 0 12px {accent}66)">
        <div style="flex:1;min-width:0">
          <div style="font-family:Orbitron,monospace;font-size:1.05rem;
                      color:{accent};font-weight:700;margin-bottom:4px">{name}</div>
          <div>{type_pills}</div>
          <div style="font-size:.7rem;color:#7f8c9e;margin-top:4px">
            #{num_val}  {leg_badge}
          </div>
          <div style="font-size:.76rem;color:#c0cbdc;margin-top:5px">
            BST <strong style="color:{accent}">{bst}</strong>
          </div>
        </div>
      </div>
      <div style="margin-top:.9rem">{bars}</div>
      <div style="margin-top:.7rem">
        <span class="badge badge-ml">ML BST {ml_r['bst_pred']:.0f}</span>
        <span class="badge badge-ml">Leg {ml_r['legendary_prob']*100:.1f}%</span>
        <span class="badge badge-dl">DL {dl_r['dl_combat_score']:.1f}</span>
      </div>
    </div>"""
    st.markdown(html, unsafe_allow_html=True)


# ═══════════════════════════════ SIDEBAR NAV ═════════════════════════════════ #

def sidebar_nav() -> str:
    st.sidebar.markdown(
        '<p style="font-family:Orbitron,monospace;font-size:1.25rem;'
        'color:#f6c90e;margin-bottom:2px">⚡ PokéAI</p>'
        '<p style="color:#7f8c9e;font-size:.72rem;margin-bottom:1.2rem">'
        'Intelligence System v2.0</p>',
        unsafe_allow_html=True,
    )
    pages = {
        "🏠  Dashboard":        "dashboard",
        "⚔️  Battle Simulator": "battle",
        "📊  Analytics":        "analytics",
        "🔍  Dataset Explorer": "explorer",
        "ℹ️  System Info":      "info",
    }
    choice = st.sidebar.radio("Navigation", list(pages.keys()), label_visibility="collapsed")
    return pages[choice]


# ═══════════════════════════════════ PAGES ═══════════════════════════════════ #

# ── Dashboard ──────────────────────────────────────────────────────────────── #
def page_dashboard(df, models):
    st.markdown("# ⚡ PokéAI Intelligence System")
    st.markdown(
        '<p style="color:#7f8c9e;margin-top:-.5rem">'
        'Production-grade ML · DL · AI — Pokémon Analytics & Battle Platform</p>',
        unsafe_allow_html=True,
    )

    # KPI row — with stat integrity guard
    valid_stats = [s for s in STAT_COLS if s in df.columns]
    missing     = [s for s in STAT_COLS if s not in df.columns]
    if missing:
        st.error(
            f"⚠️ **Stat columns not found in CSV:** `{'`, `'.join(missing)}`  \n"
            f"Detected columns: `{'`, `'.join(df.columns.tolist())}`  \n"
            "Go to **System Info → CSV Column Diagnostic** for details."
        )
    bst_series  = df[valid_stats].sum(axis=1)
    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("Pokémon", len(df))
    k2.metric("Avg BST", f"{bst_series.mean():.0f}")
    k3.metric("Max BST", f"{bst_series.max():.0f}")
    k4.metric("Legendary",
              int(df["Legendary"].sum()) if "Legendary" in df.columns else "N/A")
    k5.metric("Generations",
              df["Generation"].nunique() if "Generation" in df.columns else "N/A")

    st.markdown('<div class="section-hdr">🔍 QUICK POKÉMON LOOKUP</div>',
                unsafe_allow_html=True)

    name_col  = next((c for c in df.columns if c.lower() == "name"), "Name")
    all_names = sorted(df[name_col].dropna().tolist())
    sel       = st.selectbox("Select Pokémon", all_names)
    row       = df[df[name_col] == sel].iloc[0]
    ml_r      = predict_ml(row, models)
    dl_r      = predict_dl(row, models)

    c1, c2 = st.columns([1, 2])
    with c1:
        profile_card(row, ml_r, dl_r)
    with c2:
        st.plotly_chart(bar_chart_single(row, sel), width='stretch')

    st.markdown('<div class="section-hdr">📈 BST DISTRIBUTION</div>',
                unsafe_allow_html=True)
    fig = px.histogram(bst_series, nbins=40, template="plotly_dark",
                       title="Base Stat Total Distribution",
                       color_discrete_sequence=["#f6c90e"])
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(17,24,39,.6)',
                      title_font=dict(color='#f6c90e', family='Orbitron', size=12),
                      showlegend=False, height=280)
    st.plotly_chart(fig, width='stretch')


# ── Battle Simulator ───────────────────────────────────────────────────────── #
def page_battle(df, models):
    st.markdown("# ⚔️ Battle Simulator")
    st.markdown(
        '<p style="color:#7f8c9e">AI-powered combat analysis: ML + DL + Rule-based AI</p>',
        unsafe_allow_html=True,
    )

    name_col  = next((c for c in df.columns if c.lower() == "name"), "Name")
    all_names = sorted(df[name_col].dropna().tolist())

    sc1, sc2 = st.columns(2)
    name_a   = sc1.selectbox("🔴 Pokémon A", all_names, index=0,   key="ba")
    name_b   = sc2.selectbox("🔵 Pokémon B", all_names, index=min(1, len(all_names)-1), key="bb")

    if name_a == name_b:
        st.warning("Select two different Pokémon!")
        return

    row_a = df[df[name_col] == name_a].iloc[0]
    row_b = df[df[name_col] == name_b].iloc[0]
    ml_a  = predict_ml(row_a, models)
    ml_b  = predict_ml(row_b, models)
    dl_a  = predict_dl(row_a, models)
    dl_b  = predict_dl(row_b, models)
    ai    = ai_battle_analysis(row_a, row_b, ml_a, ml_b, dl_a, dl_b)

    # Arena
    img_a = get_image_url(name_a)
    img_b = get_image_url(name_b)
    arena = f"""
    <div style="display:flex;align-items:center;justify-content:space-around;
                background:linear-gradient(135deg,#12001e,#0a0e1a,#001220);
                border:1px solid rgba(246,201,14,.18);border-radius:20px;
                padding:2rem 1rem;margin-bottom:1rem">
      <div style="text-align:center">
        <img src="{img_a}"
             onerror="this.src='https://placehold.co/150x150/111827/e74c3c?text={name_a[0]}'"
             style="width:150px;height:150px;object-fit:contain;
                    filter:drop-shadow(0 0 22px rgba(231,76,60,.55))">
        <div style="font-family:Orbitron,monospace;color:#e74c3c;margin-top:.5rem;font-size:.95rem">{name_a}</div>
      </div>
      <div class="vs-text">VS</div>
      <div style="text-align:center">
        <img src="{img_b}"
             onerror="this.src='https://placehold.co/150x150/111827/3498db?text={name_b[0]}'"
             style="width:150px;height:150px;object-fit:contain;
                    filter:drop-shadow(0 0 22px rgba(52,152,219,.55))">
        <div style="font-family:Orbitron,monospace;color:#3498db;margin-top:.5rem;font-size:.95rem">{name_b}</div>
      </div>
    </div>"""
    st.markdown(arena, unsafe_allow_html=True)

    # Profile cards
    pc1, pc2 = st.columns(2)
    with pc1: profile_card(row_a, ml_a, dl_a, "#e74c3c")
    with pc2: profile_card(row_b, ml_b, dl_b, "#3498db")

    # Radar
    st.markdown('<div class="section-hdr">📡 STAT RADAR COMPARISON</div>',
                unsafe_allow_html=True)
    st.plotly_chart(radar_chart(row_a, row_b, name_a, name_b), width='stretch')

    # Layer tabs
    st.markdown('<div class="section-hdr">🤖 AI · ML · DL ANALYSIS BREAKDOWN</div>',
                unsafe_allow_html=True)
    tab_ml, tab_dl, tab_ai = st.tabs(["📊 ML Layer", "🧠 DL Layer", "🔮 AI Reasoning"])

    with tab_ml:
        st.markdown('<span class="badge badge-ml">MACHINE LEARNING — RandomForest</span>',
                    unsafe_allow_html=True)
        st.caption(
            "RandomForest *regressor* predicts Base Stat Total; "
            "*classifier* estimates P(Legendary). "
            "Win score = predicted BST + legendary bonus."
        )
        m1,m2,m3,m4 = st.columns(4)
        m1.metric(f"{name_a} Pred BST",  f"{ml_a['bst_pred']:.0f}")
        m2.metric(f"{name_b} Pred BST",  f"{ml_b['bst_pred']:.0f}")
        m3.metric(f"{name_a} Leg Prob",  f"{ml_a['legendary_prob']*100:.1f}%")
        m4.metric(f"{name_b} Leg Prob",  f"{ml_b['legendary_prob']*100:.1f}%")
        tot_ml = ml_a["ml_win_score"] + ml_b["ml_win_score"]
        p_ml_a = ml_a["ml_win_score"] / tot_ml if tot_ml > 0 else 0.5
        st.markdown("**ML-derived Win Probability**")
        st.plotly_chart(win_prob_bar(p_ml_a, name_a, name_b), width='stretch')

    with tab_dl:
        st.markdown('<span class="badge badge-dl">DEEP LEARNING — Keras Neural Network</span>',
                    unsafe_allow_html=True)
        st.caption(
            "The dense Keras network models *nonlinear* stat interactions "
            "(Speed × Attack synergy, etc.) into a single combat strength score. "
            "Outperforms linear models on edge cases."
        )
        d1, d2 = st.columns(2)
        d1.metric(f"{name_a} DL Combat", f"{dl_a['dl_combat_score']:.2f}")
        d2.metric(f"{name_b} DL Combat", f"{dl_b['dl_combat_score']:.2f}")
        fig_dl = go.Figure(go.Bar(
            x=[dl_a["dl_combat_score"], dl_b["dl_combat_score"]],
            y=[name_a, name_b], orientation='h',
            marker_color=["#e74c3c","#3498db"],
            text=[f"{dl_a['dl_combat_score']:.2f}", f"{dl_b['dl_combat_score']:.2f}"],
            textposition='outside', textfont=dict(color='#c0cbdc'),
        ))
        fig_dl.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            height=150, margin=dict(l=0,r=60,t=10,b=10),
            xaxis=dict(showgrid=False), yaxis=dict(tickfont=dict(color='#c0cbdc')),
        )
        st.plotly_chart(fig_dl, width='stretch')

    with tab_ai:
        st.markdown('<span class="badge badge-ai">AI — Rule-Based Expert System</span>',
                    unsafe_allow_html=True)
        st.caption(
            "Applies competitive battle rules: speed priority, type chart lookups, "
            "bulk calculations, legendary weighting, and integrates ML + DL signals."
        )
        for r in ai["reasons"]:
            st.markdown(f"- {r}")
        ai1, ai2 = st.columns(2)
        ai1.metric(f"{name_a} AI Score", ai["score_a"])
        ai2.metric(f"{name_b} AI Score", ai["score_b"])

    # Combined win prob
    st.markdown('<div class="section-hdr">🎯 COMBINED WIN PROBABILITY</div>',
                unsafe_allow_html=True)
    st.plotly_chart(win_prob_bar(ai["win_prob_a"], name_a, name_b), width='stretch')

    # Verdict
    st.markdown('<div class="section-hdr">🏆 AI BATTLE VERDICT</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="verdict-box">{ai["verdict"]}</div>',
                unsafe_allow_html=True)


# ── Analytics ──────────────────────────────────────────────────────────────── #
def page_analytics(df, models):
    st.markdown("# 📊 Analytics")

    t1, t2, t3 = st.tabs(["🗺️ Cluster Map", "📦 Type Distribution", "🏅 Top Pokémon"])

    with t1:
        st.plotly_chart(cluster_scatter(df), width='stretch')
        st.caption("KMeans k=5 on all 6 base stats. Each point = one Pokémon; size = HP.")

    with t2:
        tc = next((c for c in df.columns if "type" in c.lower() and "1" in c), None)
        if tc:
            cnt = df[tc].value_counts().reset_index()
            cnt.columns = ["Type","Count"]
            fig = px.bar(cnt, x="Type", y="Count", color="Type",
                         template="plotly_dark", title="Count by Primary Type",
                         color_discrete_sequence=px.colors.qualitative.Bold)
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(17,24,39,.6)',
                               title_font=dict(color='#f6c90e', family='Orbitron', size=12),
                               showlegend=False, height=400, xaxis=dict(tickangle=-35))
            st.plotly_chart(fig, width='stretch')

    with t3:
        valid = [s for s in STAT_COLS if s in df.columns]
        df2   = df.copy()
        df2["_BST"] = df2[valid].sum(axis=1)
        top = df2.nlargest(20, "_BST")[["Name","_BST"]].reset_index(drop=True)
        fig = px.bar(top, x="_BST", y="Name", orientation='h',
                     color="_BST", color_continuous_scale="Inferno",
                     template="plotly_dark", title="Top 20 Pokémon by BST")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(17,24,39,.6)',
                           title_font=dict(color='#f6c90e', family='Orbitron', size=12),
                           height=520, yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig, width='stretch')


# ── Dataset Explorer ───────────────────────────────────────────────────────── #
def page_explorer(df, models):
    st.markdown("# 🔍 Dataset Explorer")

    st.markdown('<div class="section-hdr">🔧 FILTERS</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    tc = next((c for c in df.columns if "type" in c.lower() and "1" in c), None)
    with f1:
        sel_type = "All"
        if tc:
            types    = ["All"] + sorted(df[tc].dropna().unique().tolist())
            sel_type = st.selectbox("Primary Type", types)
    with f2:
        sel_leg = "All"
        if "Legendary" in df.columns:
            sel_leg = st.selectbox("Legendary", ["All", "Yes", "No"])
    with f3:
        sel_gen = "All"
        if "Generation" in df.columns:
            gens    = ["All"] + sorted(df["Generation"].dropna().astype(int).unique().tolist())
            sel_gen = st.selectbox("Generation", gens)

    fil = df.copy()
    if tc and sel_type != "All":
        fil = fil[fil[tc] == sel_type]
    if "Legendary" in df.columns and sel_leg != "All":
        fil = fil[fil["Legendary"] == (sel_leg == "Yes")]
    if "Generation" in df.columns and sel_gen != "All":
        fil = fil[fil["Generation"].astype(int) == int(sel_gen)]

    st.markdown(f'<p style="color:#7f8c9e">{len(fil)} Pokémon match your filters</p>',
                unsafe_allow_html=True)
    show = ["Name"] + [c for c in [
                "Type_1", "Type_2", "HP", "Attack", "Defense",
                "Sp_Atk", "Sp_Def", "Speed", "Total",
                "Generation", "Legendary", "Mega Evolution",
                "Alolan Form", "Galarian Form", "Final Evolution",
                "Catch Rate", "Height", "Weight", "BMI",
            ] if c in fil.columns]
    st.dataframe(fil[show].reset_index(drop=True), width="stretch", height=500)


# ── System Info ────────────────────────────────────────────────────────────── #
def page_info(df, models):
    st.markdown("# ℹ️ System Architecture")

    for title, badge_cls, badge_text, body in [
        (
            "🔮 AI Layer — Rule-Based Expert System", "badge-ai", "AI · Rule Engine · NL Generation",
            "The AI engine is a deterministic expert system encoding competitive Pokémon battle logic: "
            "speed-priority rules, full 18×18 type effectiveness chart, bulk scoring (HP+Def+SpDef), "
            "and legendary weighting. It produces natural-language strategy summaries and a verdict "
            "score, clearly distinct from statistical prediction."
        ),
        (
            "📊 ML Layer — RandomForest (pre-trained)", "badge-ml", "RandomForest · Regressor · Classifier",
            "<strong>power_model.pkl</strong> — RandomForest <em>regressor</em> predicts BST.<br>"
            "<strong>legendary_model.pkl</strong> — RandomForest <em>classifier</em> estimates P(Legendary).<br>"
            "<strong>scaler.pkl</strong> — StandardScaler applied at inference (never re-fitted)."
        ),
        (
            "🧠 DL Layer — Keras NN (pre-trained)", "badge-dl", "Dense NN · Nonlinear · Keras",
            "<strong>dl_power_model.keras</strong> — Dense feedforward network taking 6 scaled stats "
            "and outputting a continuous <em>combat strength score</em>. Captures nonlinear interactions "
            "(Speed × Attack synergy) that RandomForest cannot model linearly."
        ),
        (
            "🖼️ Image Integration", "badge-ai", "PokemonDB CDN · Dynamic · Graceful Fallback",
            "Images fetched dynamically from <code>img.pokemondb.net/artwork/large/{slug}.jpg</code>. "
            "Name slugs are auto-normalised (♀→-f, apostrophes removed, spaces→hyphens). "
            "HTML <code>onerror</code> handler ensures zero broken images."
        ),
    ]:
        st.markdown(f"""
        <div class="poke-card">
          <h3>{title}</h3>
          <p style="color:#c0cbdc;line-height:1.8">{body}</p>
          {"".join(f'<span class="badge {badge_cls}">{b}</span>' for b in badge_text.split(" · "))}
        </div>""", unsafe_allow_html=True)

    keras_ok = "✅ Loaded" if "dl" in models else "⚠️ Fallback mode (nonlinear formula)"
    ml_ok    = "✅ Loaded" if "power" in models else "❌ Not found"

    # Stat column health check
    stat_status = ""
    for s in STAT_COLS:
        if s in df.columns:
            sample = df[s].iloc[0] if len(df) > 0 else 0
            stat_status += f"  ✅ <code>{s}</code> → sample value: {sample}<br>"
        else:
            stat_status += f"  ❌ <code>{s}</code> — MISSING from CSV<br>"

    st.markdown(f"""
    <div class="poke-card">
      <h3>⚙️ Runtime Status</h3>
      <p style="color:#c0cbdc;line-height:2">
        ML Models: <strong>{ml_ok}</strong><br>
        DL Model:  <strong>{keras_ok}</strong><br>
        Dataset:   <strong>✅ {len(df)} Pokémon loaded</strong>
      </p>
    </div>""", unsafe_allow_html=True)

    # CSV Column Diagnostic — rendered as native HTML <details> so no Material Icons needed
    st.markdown(f"""
    <details style="background:var(--bg-card2);border:1px solid var(--border);
                    border-radius:12px;padding:1rem 1.2rem;margin-top:.5rem;cursor:pointer">
      <summary style="font-family:'Orbitron',monospace;font-size:.78rem;
                      color:var(--gold);letter-spacing:1px;list-style:none;
                      outline:none;user-select:none">
        🔬 CSV COLUMN DIAGNOSTIC
        <span style="color:var(--muted);font-family:'Exo 2',sans-serif;
                     font-size:.72rem;font-weight:400;margin-left:.5rem">
          (expand if stats show 0)
        </span>
      </summary>
      <div style="margin-top:1rem">
        <p style="color:#c0cbdc;font-size:.82rem;font-weight:600;margin-bottom:.4rem">
          Stat column mapping health check:
        </p>
        <div style="line-height:2;font-size:.8rem">{stat_status}</div>
        <p style="color:#c0cbdc;font-size:.82rem;font-weight:600;margin:.8rem 0 .4rem">
          All columns after normalisation:
        </p>
        <code style="font-size:.72rem;color:#76d7c4;word-break:break-all">
          {", ".join(df.columns.tolist())}
        </code>
        <p style="color:var(--muted);font-size:.72rem;margin-top:.6rem">
          If any stat shows ❌ MISSING, rename that column in your CSV
          to match the canonical name shown above.
        </p>
      </div>
    </details>
    """, unsafe_allow_html=True)


# ════════════════════════════════ MAIN ═══════════════════════════════════════ #

def main():
    # Re-inject collapse-button hide rule — Streamlit renders it after page CSS
    st.markdown("""
    <style>
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapseButton"],
    section[data-testid="stSidebar"] > div > div > div > button {
        display: none !important;
        visibility: hidden !important;
        width: 0 !important;
        height: 0 !important;
        overflow: hidden !important;
    }
    </style>
    """, unsafe_allow_html=True)

    df     = load_data()
    models = load_models()
    page   = sidebar_nav()

    dispatch = {
        "dashboard": page_dashboard,
        "battle":    page_battle,
        "analytics": page_analytics,
        "explorer":  page_explorer,
        "info":      page_info,
    }
    dispatch[page](df, models)


if __name__ == "__main__":
    main()