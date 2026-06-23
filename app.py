"""
App de prediccion de marcadores de futbol con un modelo de Poisson
(Dixon-Coles ponderado).

Ejecutar con:  streamlit run app.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import poisson_model as pm

st.set_page_config(page_title="Predictor de Marcadores ⚽", page_icon="⚽", layout="wide")

st.title("⚽ Predictor de Marcadores — Modelo de Poisson (Dixon-Coles)")
st.caption(
    "Elige dos selecciones y calcula el marcador mas probable, las "
    "probabilidades 1X2, los goles esperados y mas. Basado en ~49,000 "
    "partidos internacionales (1872–2026)."
)


# --------------------------------------------------------------------------- #
# Funciones cacheadas
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def get_tournaments():
    return ["Todos"] + pm.available_tournaments()


@st.cache_data(show_spinner="Cargando y ajustando el modelo...")
def build_model(year_from, tournament, official_only, half_life_days):
    df = pm.load_data(year_from, tournament, official_only)
    model = pm.fit_dixon_coles(df, half_life_days=half_life_days)
    return model


# --------------------------------------------------------------------------- #
# Sidebar: filtros del modelo
# --------------------------------------------------------------------------- #
st.sidebar.header("⚙️ Datos del modelo")

year_from = st.sidebar.slider(
    "Usar partidos desde el año", 1990, 2025, 2014,
    help="Mas reciente = refleja mejor la forma actual; mas antiguo = mas datos.",
)
tournament = st.sidebar.selectbox(
    "Torneo", get_tournaments(),
    help="Filtra por competicion. 'Todos' usa todo el historico.",
)
official_only = st.sidebar.checkbox(
    "Solo partidos oficiales (excluir amistosos)", value=False
)
half_life_years = st.sidebar.slider(
    "Vida media del decaimiento (años)", 0.5, 8.0, 2.0, step=0.5,
    help="Cuanto pesa el pasado: un partido de hace 'X' años pesa la mitad.",
)

try:
    model = build_model(
        year_from, tournament, official_only, half_life_years * 365.25
    )
except ValueError as e:
    st.error(f"No se pudo ajustar el modelo: {e}")
    st.stop()

st.sidebar.success(
    f"Modelo ajustado con {model.n_matches:,} partidos y "
    f"{len(model.teams)} selecciones."
)
st.sidebar.metric("Ventaja de local (goles, escala log)", f"{model.home_adv:.3f}")


# --------------------------------------------------------------------------- #
# Seleccion de contrincantes
# --------------------------------------------------------------------------- #
teams = model.teams
col1, col2, col3 = st.columns([2, 2, 1])

def_home = teams.index("Argentina") if "Argentina" in teams else 0
def_away = teams.index("Brazil") if "Brazil" in teams else min(1, len(teams) - 1)

with col1:
    home = st.selectbox("🏠 Local", teams, index=def_home)
with col2:
    away = st.selectbox("✈️ Visitante", teams, index=def_away)
with col3:
    neutral = st.checkbox("Cancha neutral", value=False)

if home == away:
    st.warning("Elige dos selecciones distintas.")
    st.stop()

# --------------------------------------------------------------------------- #
# Prediccion
# --------------------------------------------------------------------------- #
MAX_GOALS = 10
lam, mu = pm.expected_goals(model, home, away, neutral)
matrix = pm.predict(model, home, away, neutral, max_goals=MAX_GOALS)
s = pm.summarize(matrix, lam, mu)

ml_h, ml_a, ml_p = s["most_likely"]

st.markdown("---")
st.subheader(f"Resultado: {home} vs {away}" + ("  (cancha neutral)" if neutral else ""))

# Marcador mas probable, grande.
st.markdown(
    f"<h1 style='text-align:center'>🥅 {home} <b>{ml_h} – {ml_a}</b> {away}</h1>"
    f"<p style='text-align:center;color:gray'>Marcador mas probable "
    f"({ml_p*100:.1f}% de probabilidad)</p>",
    unsafe_allow_html=True,
)

# 1X2.
c1, c2, c3 = st.columns(3)
c1.metric(f"Gana {home}", f"{s['home_win']*100:.1f}%")
c2.metric("Empate", f"{s['draw']*100:.1f}%")
c3.metric(f"Gana {away}", f"{s['away_win']*100:.1f}%")

# xG / over-under / btts.
c4, c5, c6, c7 = st.columns(4)
c4.metric(f"xG {home}", f"{s['xg_home']:.2f}")
c5.metric(f"xG {away}", f"{s['xg_away']:.2f}")
c6.metric("Mas de 2.5 goles", f"{s['over_25']*100:.1f}%")
c7.metric("Ambos anotan", f"{s['btts']*100:.1f}%")

st.markdown("---")

# Top marcadores + heatmap.
left, right = st.columns([1, 1.3])

with left:
    st.markdown("#### 🔢 Marcadores mas probables")
    top_df = pd.DataFrame(
        [
            {"Marcador": f"{a}–{b}", "Probabilidad": f"{p*100:.1f}%"}
            for (a, b), p in s["top_scores"]
        ]
    )
    st.dataframe(top_df, hide_index=True, use_container_width=True)

with right:
    st.markdown("#### 🗺️ Mapa de calor de marcadores")
    show = min(MAX_GOALS, 6)  # mostrar hasta 6-6 para legibilidad
    sub = matrix[: show + 1, : show + 1]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(sub, cmap="YlOrRd", origin="upper")
    ax.set_xticks(range(show + 1))
    ax.set_yticks(range(show + 1))
    ax.set_xlabel(f"Goles {away}")
    ax.set_ylabel(f"Goles {home}")
    for a in range(show + 1):
        for b in range(show + 1):
            ax.text(
                b, a, f"{sub[a, b]*100:.0f}",
                ha="center", va="center",
                color="black" if sub[a, b] < sub.max() * 0.6 else "white",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, label="Probabilidad")
    fig.tight_layout()
    st.pyplot(fig)

st.caption(
    "Nota: el modelo de Poisson asume que los goles ocurren de forma "
    "independiente. Para cruces muy desiguales (p. ej. vs San Marino) los "
    "goles esperados pueden estar sobreestimados. Ajusta los filtros de la "
    "barra lateral para cambiar el conjunto de datos."
)
