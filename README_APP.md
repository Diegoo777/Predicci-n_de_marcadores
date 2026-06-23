# ⚽ Predictor de Marcadores — Modelo de Poisson (Dixon-Coles)

App interactiva para elegir dos selecciones y calcular el **marcador más
probable**, las probabilidades **1X2**, los **goles esperados (xG)** y más, a
partir del dataset de ~49,000 partidos internacionales (`results.csv`, 1872–2026).

---

## 🚀 Cómo ejecutarla

### Opción rápida (ya tienes todo instalado)

Abre una terminal **en esta carpeta** (`C:\Users\diego\Documents\PARTIDOS`) y ejecuta:

```powershell
streamlit run app.py
```

La app se abre sola en el navegador en **http://localhost:8501**.
Para detenerla: vuelve a la terminal y pulsa `Ctrl + C`.

### Si Streamlit no se reconoce como comando

Usa Python directamente (funciona siempre):

```powershell
python -m streamlit run app.py
```

### Primera vez / en otra computadora

Instala las dependencias una sola vez y luego lanza la app:

```powershell
pip install -r requirements.txt
python -m streamlit run app.py
```

### Cambiar el puerto (si el 8501 está ocupado)

```powershell
python -m streamlit run app.py --server.port 8600
```

---

## 🎮 Cómo usarla

1. **Barra lateral (⚙️ Datos del modelo)** — define con qué datos se entrena:
   - **Año desde**: usa partidos a partir de ese año (más reciente = refleja
     mejor la forma actual).
   - **Torneo**: filtra por competición o deja "Todos".
   - **Solo partidos oficiales**: excluye amistosos.
   - **Vida media del decaimiento**: cuánto pesa el pasado (un partido de hace
     "X" años pesa la mitad).
2. **Selecciona contrincantes**: equipo 🏠 Local y ✈️ Visitante (marca *cancha
   neutral* si no hay local).
3. **Lee los resultados**: marcador más probable, 1X2, xG, más/menos de 2.5
   goles, ambos anotan, top-10 de marcadores y mapa de calor.

> Cada vez que cambias un filtro, el modelo se reajusta (la primera vez tarda
> unos segundos; después queda en caché y es instantáneo).

---

## 🧠 El modelo

Dixon & Coles (1997). Para un partido entre local `i` y visitante `j`:

```
λ_local  = exp(intercepto + ataque_i + defensa_j + ventaja_local)
μ_visita = exp(intercepto + ataque_j + defensa_i)
P(x, y)  = τ(x, y, λ, μ, ρ) · Poisson(x; λ) · Poisson(y; μ)
```

- **Decaimiento temporal**: los partidos antiguos pesan menos en el ajuste.
- **Corrección ρ (Dixon-Coles)**: ajusta los marcadores bajos (0-0, 1-0, 0-1, 1-1).
- Ajuste por máxima verosimilitud ponderada (`scipy.optimize`).

---

## 📁 Archivos

| Archivo | Descripción |
|---|---|
| `app.py` | Interfaz Streamlit. |
| `poisson_model.py` | Lógica del modelo (carga, ajuste, predicción). Sin Streamlit, se puede importar y probar aparte. |
| `requirements.txt` | Dependencias de Python. |
| `results.csv` | Datos de entrada (partidos internacionales). |

---

## ⚠️ Nota

El modelo de Poisson asume que los goles ocurren de forma independiente. En
cruces muy desiguales (p. ej. vs San Marino) los goles esperados pueden estar
sobreestimados. Ajusta los filtros de la barra lateral para cambiar el conjunto
de datos.
