"""
Modelo predictivo de Poisson (Dixon-Coles ponderado) para partidos de futbol.

Basado en Dixon & Coles (1997): "Modelling Association Football Scores and
Inefficiencies in the Football Betting Market".

Cada equipo tiene una fuerza de ataque y de defensa. Los goles del local y del
visitante se modelan como variables de Poisson cuyas medias dependen de esas
fuerzas, mas una ventaja de local. Se aplica:
  - decaimiento temporal: los partidos antiguos pesan menos en el ajuste.
  - correccion de Dixon-Coles (rho) para los marcadores bajos (0-0,1-0,0-1,1-1).

El modulo no depende de Streamlit, asi que puede probarse de forma aislada.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

# Ruta del CSV de resultados (mismo directorio que este archivo).
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.csv")

# Half-life por defecto del decaimiento temporal, en dias (~2 anios).
DEFAULT_HALF_LIFE_DAYS = 730


# --------------------------------------------------------------------------- #
# Carga y filtrado de datos
# --------------------------------------------------------------------------- #
def load_data(
    year_from: int = 2014,
    tournament: str | None = None,
    official_only: bool = False,
    data_path: str = DATA_PATH,
) -> pd.DataFrame:
    """Lee results.csv y aplica los filtros pedidos.

    Parametros
    ----------
    year_from : usar partidos a partir de este anio (inclusive).
    tournament : si se da, filtra por ese torneo exacto. None = todos.
    official_only : si True, excluye los partidos "Friendly".
    """
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_score", "away_score"])
    df = df[df["date"].dt.year >= year_from]

    if tournament and tournament != "Todos":
        df = df[df["tournament"] == tournament]
    if official_only:
        df = df[df["tournament"] != "Friendly"]

    df = df.astype({"home_score": int, "away_score": int})
    return df.reset_index(drop=True)


def available_tournaments(data_path: str = DATA_PATH) -> list[str]:
    """Lista de torneos ordenada por frecuencia (mas comunes primero)."""
    df = pd.read_csv(data_path, usecols=["tournament"])
    return df["tournament"].value_counts().index.tolist()


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
@dataclass
class DixonColesModel:
    teams: list[str]
    attack: dict[str, float]
    defense: dict[str, float]
    home_adv: float
    rho: float
    intercept: float
    n_matches: int = 0
    team_counts: dict[str, int] = field(default_factory=dict)

    def has_team(self, team: str) -> bool:
        return team in self.attack


def _tau(x, y, lam, mu, rho):
    """Correccion de dependencia de Dixon-Coles para marcadores bajos."""
    x = np.asarray(x)
    y = np.asarray(y)
    out = np.ones(np.broadcast(x, y).shape, dtype=float)
    out = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, out)
    out = np.where((x == 0) & (y == 1), 1 + lam * rho, out)
    out = np.where((x == 1) & (y == 0), 1 + mu * rho, out)
    out = np.where((x == 1) & (y == 1), 1 - rho, out)
    return out


def fit_dixon_coles(
    df: pd.DataFrame,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    min_matches: int = 3,
) -> DixonColesModel:
    """Ajusta el modelo por maxima verosimilitud ponderada en el tiempo.

    Solo se incluyen equipos con al menos `min_matches` partidos en el filtro.
    """
    # Solo equipos con suficientes partidos.
    counts = pd.concat([df["home_team"], df["away_team"]]).value_counts()
    valid = set(counts[counts >= min_matches].index)
    df = df[df["home_team"].isin(valid) & df["away_team"].isin(valid)].reset_index(
        drop=True
    )
    if df.empty:
        raise ValueError("No hay partidos suficientes con los filtros elegidos.")

    teams = sorted(set(df["home_team"]) | set(df["away_team"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    # Pesos por antiguedad: w = 0.5 ** (dias_atras / half_life).
    most_recent = df["date"].max()
    days_back = (most_recent - df["date"]).dt.days.to_numpy(dtype=float)
    if half_life_days and half_life_days > 0:
        weights = 0.5 ** (days_back / half_life_days)
    else:
        weights = np.ones(len(df))

    hg = df["home_score"].to_numpy()
    ag = df["away_score"].to_numpy()
    hi = df["home_team"].map(idx).to_numpy()
    ai = df["away_team"].map(idx).to_numpy()
    neutral = (
        df["neutral"].astype(str).str.upper().eq("TRUE").to_numpy()
        if "neutral" in df.columns
        else np.zeros(len(df), dtype=bool)
    )

    # Vector de parametros: [attack(n), defense(n), home_adv, rho, intercept].
    # Identificabilidad: se penaliza que la media de ataques sea != 0.
    def unpack(p):
        atk = p[:n]
        dfn = p[n : 2 * n]
        home_adv = p[2 * n]
        rho = p[2 * n + 1]
        intercept = p[2 * n + 2]
        return atk, dfn, home_adv, rho, intercept

    def neg_log_lik(p):
        atk, dfn, home_adv, rho, intercept = unpack(p)
        ha = np.where(neutral, 0.0, home_adv)
        log_lam = intercept + atk[hi] + dfn[ai] + ha
        log_mu = intercept + atk[ai] + dfn[hi]
        lam = np.exp(log_lam)
        mu = np.exp(log_mu)

        # log-verosimilitud de Poisson para cada lado.
        ll = poisson.logpmf(hg, lam) + poisson.logpmf(ag, mu)
        # correccion Dixon-Coles (clip para evitar log de no positivos).
        tau = _tau(hg, ag, lam, mu, rho)
        tau = np.clip(tau, 1e-10, None)
        ll = ll + np.log(tau)

        wll = np.sum(weights * ll)
        # penalizacion suave de identificabilidad (media de ataques ~ 0).
        penalty = 1e3 * (atk.mean() ** 2)
        return -(wll) + penalty

    x0 = np.concatenate(
        [
            np.zeros(n),  # attack
            np.zeros(n),  # defense
            [0.25],       # home_adv inicial
            [0.0],        # rho inicial
            [0.0],        # intercept
        ]
    )
    # rho acotado para mantener tau positivo en marcadores bajos.
    bounds = (
        [(-3, 3)] * n
        + [(-3, 3)] * n
        + [(-1, 2)]   # home_adv
        + [(-0.2, 0.2)]  # rho
        + [(-2, 3)]   # intercept
    )

    res = minimize(
        neg_log_lik,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-9},
    )

    atk, dfn, home_adv, rho, intercept = unpack(res.x)
    # Centrar ataques exactamente y trasladar al intercepto.
    mean_atk = atk.mean()
    atk = atk - mean_atk
    intercept = intercept + mean_atk

    return DixonColesModel(
        teams=teams,
        attack={t: float(atk[idx[t]]) for t in teams},
        defense={t: float(dfn[idx[t]]) for t in teams},
        home_adv=float(home_adv),
        rho=float(rho),
        intercept=float(intercept),
        n_matches=len(df),
        team_counts={t: int(counts.get(t, 0)) for t in teams},
    )


# --------------------------------------------------------------------------- #
# Prediccion
# --------------------------------------------------------------------------- #
def expected_goals(
    model: DixonColesModel, home: str, away: str, neutral: bool = False
) -> tuple[float, float]:
    """Goles esperados (lambda, mu) para local y visitante."""
    ha = 0.0 if neutral else model.home_adv
    lam = np.exp(model.intercept + model.attack[home] + model.defense[away] + ha)
    mu = np.exp(model.intercept + model.attack[away] + model.defense[home])
    return float(lam), float(mu)


def predict(
    model: DixonColesModel,
    home: str,
    away: str,
    neutral: bool = False,
    max_goals: int = 10,
) -> np.ndarray:
    """Matriz P[i, j] = probabilidad de marcador local=i, visitante=j."""
    lam, mu = expected_goals(model, home, away, neutral)
    goals = np.arange(0, max_goals + 1)
    home_p = poisson.pmf(goals, lam)
    away_p = poisson.pmf(goals, mu)
    matrix = np.outer(home_p, away_p)

    # Aplicar correccion Dixon-Coles a la esquina baja.
    for x in (0, 1):
        for y in (0, 1):
            matrix[x, y] *= float(_tau(x, y, lam, mu, model.rho))

    # Renormalizar (la correccion y el truncamiento alteran la suma).
    matrix /= matrix.sum()
    return matrix


def summarize(matrix: np.ndarray, lam: float, mu: float, top_n: int = 10) -> dict:
    """Resume la matriz: marcador mas probable, 1X2, top-N, over/under, BTTS."""
    n = matrix.shape[0]
    i, j = np.unravel_index(np.argmax(matrix), matrix.shape)
    most_likely = (int(i), int(j), float(matrix[i, j]))

    home_win = float(np.tril(matrix, -1).sum())  # i > j
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, 1).sum())    # j > i

    # Top-N marcadores.
    flat = [
        ((a, b), float(matrix[a, b])) for a in range(n) for b in range(n)
    ]
    flat.sort(key=lambda kv: kv[1], reverse=True)
    top_scores = flat[:top_n]

    # Over/Under 2.5 y ambos anotan (BTTS).
    total_goals = np.add.outer(np.arange(n), np.arange(n))
    over_25 = float(matrix[total_goals >= 3].sum())
    under_25 = float(matrix[total_goals <= 2].sum())
    btts = float(matrix[1:, 1:].sum())  # ambos anotan al menos 1

    return {
        "most_likely": most_likely,
        "home_win": home_win,
        "draw": draw,
        "away_win": away_win,
        "top_scores": top_scores,
        "xg_home": lam,
        "xg_away": mu,
        "over_25": over_25,
        "under_25": under_25,
        "btts": btts,
    }
