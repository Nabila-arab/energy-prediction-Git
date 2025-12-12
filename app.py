import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ---------------------------
# Chemins
# ---------------------------
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "df_hourly_features.csv"
REG_PATH = BASE_DIR / "models" / "model_reg.pkl"
CLF_PATH = BASE_DIR / "models" / "model_clf.pkl"

# ---------------------------
# Config et style
# ---------------------------
st.set_page_config(page_title="Prédiction Électrique ⚡", page_icon="⚡", layout="wide")

st.markdown("""
<style>
/* Palette et typographie */
:root {
  --primary:#4F8BF9;
  --accent:#E23E57;
  --success:#28A745;
  --bg:#F7F9FC;
  --card:#FFFFFF;
  --border:#E4E6EB;
  --text:#333333;
}
html, body, [class*="css"] {
  font-family: "Inter", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
.big-title {
    font-size: 32px;
    font-weight: 800;
    color: var(--primary);
    letter-spacing: .2px;
}
.sub {
    color: #6c757d;
    margin-bottom: 8px;
}
.card {
    padding: 20px;
    border-radius: 14px;
    background-color: var(--card);
    border: 1px solid var(--border);
    box-shadow: 0 1px 3px rgba(0,0,0,.04);
    margin-bottom: 16px;
}
.card-accent {
    border-left: 6px solid var(--primary);
}
.metric-val {
    font-size: 28px; font-weight: 800; color: var(--text);
}
.metric-label {
    font-size: 14px; color: #6c757d; margin-top: 2px;
}
.section-title {
    font-weight: 700; color: var(--text);
}
.stButton>button {
    background: var(--primary);
    color: white;
    border-radius: 8px;
    padding: 8px 14px;
    border: none;
    transition: transform .05s ease;
}
.stButton>button:hover { transform: translateY(-1px); }
hr { border: none; border-top: 1px solid var(--border); margin: 6px 0 16px 0; }
.highlight {
    font-weight: 800; color: var(--accent);
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='big-title'>⚡ Prédiction de consommation & Détection de pics</div>", unsafe_allow_html=True)
st.write("<div class='sub'>Prédisez la consommation d’une heure donnée, détectez les pics et visualisez votre journée cible.</div>", unsafe_allow_html=True)

# ---------------------------
# Vérifications et chargement
# ---------------------------
errors = []
if not DATA_PATH.exists():
    errors.append(f"Données manquantes: {DATA_PATH}")
if not REG_PATH.exists():
    errors.append(f"Modèle régression manquant: {REG_PATH}")
if not CLF_PATH.exists():
    errors.append(f"Modèle classification manquant: {CLF_PATH}")

if errors:
    st.error("Fichiers requis manquants:")
    for e in errors:
        st.write(f"• {e}")
    st.info("Solution: exécute build_features.py puis train_models.py avant de lancer l'application.")
    st.stop()

# Data et modèles
df = pd.read_csv(DATA_PATH, parse_dates=["Datetime"], index_col="Datetime")
reg = joblib.load(REG_PATH)
clf = joblib.load(CLF_PATH)

FEATURES = [
    "hour","dayofweek","month","weekend",
    "hour_sin","hour_cos",
    "lag_1","lag_2","lag_24","rolling_mean_3","rolling_mean_24"
]

def get_latest_history():
    """Historique réel pour construire lags et moyennes glissantes."""
    if len(df) < 24:
        raise ValueError("Dataset trop court (<24) pour lags/moyennes 24.")
    gap = df["Global_active_power"]
    return {
        "lag_1": gap.iloc[-1],
        "lag_2": gap.iloc[-2],
        "lag_24": gap.iloc[-24],
        "rolling_mean_3": gap.iloc[-3:].mean(),
        "rolling_mean_24": gap.iloc[-24:].mean(),
    }

# ---------------------------
# Sidebar
# ---------------------------
st.sidebar.header("📝 Paramètres d’entrée")
hour = st.sidebar.slider("Heure", 0, 23, 12)
dayofweek = st.sidebar.slider("Jour de la semaine (0=Lundi)", 0, 6, 2)
month = st.sidebar.slider("Mois", 1, 12, 6)
threshold = st.sidebar.slider("Seuil de détection de pic", 0.10, 0.80, 0.30, 0.05)

# Sélecteur de date pour la visualisation (si dispo dans le df)
min_date = df.index.min().date()
max_date = df.index.max().date()
sel_date = st.sidebar.date_input("📅 Journée à afficher", value=max_date, min_value=min_date, max_value=max_date)

predict_btn = st.sidebar.button("🚀 Lancer la prédiction")

# ---------------------------
# Onglets
# ---------------------------
tab1, tab2, tab3 = st.tabs(["🔍 Prédiction", "📊 Journée choisie", "📄 Données récentes"])

# -------------------------------------------------------
# ONGLET 1 : PREDICTION
# -------------------------------------------------------
with tab1:
    st.markdown("<div class='section-title'>🔍 Prédire une consommation</div><hr>", unsafe_allow_html=True)

    if predict_btn:
        # Construire input features
        try:
            hist = get_latest_history()
        except Exception as e:
            st.error(f"Construction des features historiques impossible: {e}")
            st.stop()

        weekend = 1 if dayofweek >= 5 else 0
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)

        X = pd.DataFrame([{
            "hour": hour,
            "dayofweek": dayofweek,
            "month": month,
            "weekend": weekend,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "lag_1": hist["lag_1"],
            "lag_2": hist["lag_2"],
            "lag_24": hist["lag_24"],
            "rolling_mean_3": hist["rolling_mean_3"],
            "rolling_mean_24": hist["rolling_mean_24"],
        }], columns=FEATURES)

        # Prédictions
        try:
            y_pred = float(reg.predict(X)[0])
            proba = float(clf.predict_proba(X)[0][1])
            pred_class = 1 if proba >= threshold else 0
        except Exception as e:
            st.error(f"Erreur d'inférence: {e}")
            st.stop()

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("<div class='card card-accent'>", unsafe_allow_html=True)
            st.subheader("🔌 Consommation prédite")
            st.markdown(f"<div class='metric-val'>{y_pred:.2f} kW</div>", unsafe_allow_html=True)
            st.markdown("<div class='metric-label'>Estimation LightGBM</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown("<div class='card card-accent'>", unsafe_allow_html=True)
            st.subheader("📈 Probabilité de pic")
            st.markdown(f"<div class='metric-val'>{proba*100:.1f}%</div>", unsafe_allow_html=True)
            if pred_class == 1:
                st.success("⚠️ Pic prévu ! Forte consommation attendue.")
            else:
                st.info("✅ Pas de pic prévu.")
            st.markdown(f"<div class='metric-label'>Seuil utilisé: {int(threshold*100)}%</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Contexte rapide (48h)
        st.markdown("<div class='section-title'>📊 Contexte — 48 dernières heures</div><hr>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(9,3))
        vals = df["Global_active_power"].tail(48)
        ax.plot(vals.index, vals.values, color="#4F8BF9", label="48h récentes", lw=2)
        ax.axhline(y_pred, color="#FF6B6B", linestyle="--", label="Niveau prédit")
        ax.set_ylabel("kW"); ax.set_title("Historique court")
        ax.legend(loc="upper left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %H:%M"))
        fig.autofmt_xdate()
        st.pyplot(fig)

        # Indicateur pics
        if "is_peak" in df.columns:
            last48 = int(df["is_peak"].tail(48).sum())
            total_pos = int(df["is_peak"].sum())
            st.caption(f"Pics dans les 48 dernières heures: {last48} • Total pics dans le dataset: {total_pos}")
    else:
        st.info("👉 Choisissez les paramètres dans la barre latérale et cliquez sur « Lancer la prédiction ».")

# -------------------------------------------------------
# ONGLET 2 : JOURNÉE CHOISIE (graphe dédié et pics mis en évidence)
# -------------------------------------------------------
with tab2:
    st.markdown("<div class='section-title'>📊 Visualisation de la journée choisie</div><hr>", unsafe_allow_html=True)
    # Filtrer la journée choisie
    day_mask = (df.index.date == pd.to_datetime(sel_date).date())
    day_df = df.loc[day_mask]

    if day_df.empty:
        st.warning("Aucune donnée pour la date sélectionnée. Choisissez une autre date.")
    else:
        # Figure principale de la journée
        fig2, ax2 = plt.subplots(figsize=(12,4))
        ax2.plot(day_df.index, day_df["Global_active_power"].values, color="#4F8BF9", lw=2, label="Consommation (kW)")

        # Mise en évidence des pics (zones et marqueurs)
        if "is_peak" in day_df.columns:
            peaks = day_df[day_df["is_peak"] == 1]
            if not peaks.empty:
                # Marqueurs en rouge
                ax2.scatter(peaks.index, peaks["Global_active_power"].values, color="#E23E57", s=40, zorder=5, label="Pic")
                # Surbrillance de la zone autour des heures de pic
                for ts, val in zip(peaks.index, peaks["Global_active_power"].values):
                    ax2.axvspan(ts - pd.Timedelta(minutes=30), ts + pd.Timedelta(minutes=30),
                                color="#E23E57", alpha=0.12)
            else:
                st.caption("Aucun pic détecté sur la journée choisie.")

        # Mise en forme
        ax2.set_title(f"Journée du {pd.to_datetime(sel_date).strftime('%d/%m/%Y')}")
        ax2.set_ylabel("kW")
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        fig2.autofmt_xdate()
        ax2.grid(True, alpha=0.2)
        ax2.legend(loc="upper left")
        st.pyplot(fig2)

        # Timeline heures avec mise en gras des pics (tableau stylisé)
        st.markdown("<div class='section-title'>🕒 Timeline — Heures de la journée</div>", unsafe_allow_html=True)
        timeline = day_df[["hour", "Global_active_power", "is_peak"]].copy() if "is_peak" in day_df.columns else day_df[["hour", "Global_active_power"]].copy()
        timeline = timeline.reset_index().rename(columns={"Datetime": "Time"})
        timeline["Heure"] = timeline["hour"].astype(int)
        timeline["Consommation (kW)"] = timeline["Global_active_power"].round(2)
        if "is_peak" in timeline.columns:
            timeline["Pic"] = timeline["is_peak"].map({1: "Oui", 0: "Non"})
        display_cols = ["Heure", "Consommation (kW)"] + (["Pic"] if "Pic" in timeline.columns else [])
        st.dataframe(timeline[display_cols], use_container_width=True)

# -------------------------------------------------------
# ONGLET 3 : DONNÉES
# -------------------------------------------------------
with tab3:
    st.markdown("<div class='section-title'>📄 Données récentes</div><hr>", unsafe_allow_html=True)
    st.write("Voici les 20 dernières lignes du dataset utilisé :")
    st.dataframe(df.tail(20), use_container_width=True)