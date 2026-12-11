"""Paso 2 (viabilidad): respuestas promedio al inicio y al final de cada vídeo.

Para cada sujeto y cada señal:
  1. z-score con toda la sesión (para poder promediar entre sujetos);
  2. recorta ventanas alrededor de cada inicio (pantalla azul -> vídeo)
     y de cada final (vídeo -> pantalla azul);
  3. resta la línea base (media de los 30 s previos al escalón);
  4. promedia los 2 vídeos de cada categoría.
Después promedia los 30 sujetos con intervalo de confianza del 95 %.

Salidas en results/viabilidad/:
  fig_escalones.png / .pdf  curvas promedio (filas: señales; columnas: inicio y final)
  resumen.csv               pico, latencia del pico y si el IC excluye el 0
  epocas.npz                todas las ventanas, para ajustar modelos después

Uso:  python scripts/viabilidad_escalon.py
"""
import sys, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from senales import FS, VIDEOS_EMOCIONALES, ID_AZUL, categoria

plt.rcParams["font.family"] = "DejaVu Sans"

PROC = Path("data/proc")
SALIDA = Path("results/viabilidad")
SALIDA.mkdir(parents=True, exist_ok=True)

SENALES = ["eda", "hr", "pa", "bl", "skt", "arousal"]
NOMBRES = {"eda": "EDA", "hr": "HR", "pa": "Pulse amplitude", "bl": "Pulse baseline",
           "skt": "Skin temperature", "arousal": "Arousal (joystick)"}
CATEGORIAS = ["amusing", "boring", "relaxed", "scary"]
COLORES = {"amusing": "#E69F00", "boring": "#7F7F7F", "relaxed": "#009E73", "scary": "#D55E00"}

# Ventanas fijadas en el prerregistro (s respecto al escalón)
BASE = (-30, 0)
VENTANA = {"inicio": (-30, 115),   # el vídeo más corto dura 118,7 s
           "final": (-30, 115)}    # la pantalla azul dura 120 s
PICO = (0, 60)                     # dónde se busca el pico de la respuesta


def zscore(x):
    return (x - np.nanmean(x)) / np.nanstd(x)


def escalones(video):
    """Índices de inicio y final de los vídeos emocionales."""
    v = video
    ini = [i for i in range(1, len(v)) if v[i] in VIDEOS_EMOCIONALES and v[i - 1] == ID_AZUL]
    fin = [i for i in range(1, len(v)) if v[i] == ID_AZUL and v[i - 1] in VIDEOS_EMOCIONALES]
    return ini, fin


def recortar(x, i, ventana):
    a, b = int(ventana[0] * FS), int(ventana[1] * FS)
    if i + a < 0 or i + b > len(x):
        return None
    seg = x[i + a:i + b].copy()
    base = seg[: int((BASE[1] - BASE[0]) * FS)]
    if np.mean(np.isfinite(base)) < 0.5:
        return None
    return seg - np.nanmean(base)


filas = []          # metadatos de cada ventana
segs = {(tipo, s): [] for tipo in VENTANA for s in SENALES}
for n in range(1, 31):
    d = np.load(PROC / f"sub_{n}.npz")
    z = {s: zscore(d[s]) for s in SENALES}
    ini, fin = escalones(d["video"])
    for tipo, indices in (("inicio", ini), ("final", fin)):
        for orden, i in enumerate(indices, start=1):
            vid = d["video"][i] if tipo == "inicio" else d["video"][i - 1]
            cortes = {s: recortar(z[s], i, VENTANA[tipo]) for s in SENALES}
            if any(c is None for c in cortes.values()):
                continue
            for s in SENALES:
                segs[(tipo, s)].append(cortes[s])
            filas.append({"sujeto": n, "tipo": tipo, "video": int(vid),
                          "categoria": categoria(vid), "orden": orden})

meta = pd.DataFrame(filas)
print("Ventanas válidas:", meta.groupby(["tipo", "categoria"]).size().unstack().to_string(), sep="\n")

# Promedio por sujeto y categoría, luego media entre sujetos con IC 95 %
def promedio_grupo(tipo, s, cat=None):
    m = meta[meta.tipo == tipo].reset_index(drop=True)
    X = np.array(segs[(tipo, s)])
    por_sujeto = []
    for suj, g in m.groupby("sujeto"):
        if cat is not None:
            g = g[g.categoria == cat]
        if len(g):
            por_sujeto.append(np.nanmean(X[g.index], axis=0))
    P = np.array(por_sujeto)
    media = np.nanmean(P, axis=0)
    n_eff = np.sum(np.isfinite(P), axis=0)
    ic = stats.t.ppf(0.975, np.maximum(n_eff - 1, 1)) * np.nanstd(P, axis=0, ddof=1) / np.sqrt(n_eff)
    return media, ic, len(P)

resumen = []
fig, ejes = plt.subplots(len(SENALES), 2, figsize=(10, 13), sharex="col")
for c, tipo in enumerate(VENTANA):
    t = np.arange(int(VENTANA[tipo][0] * FS), int(VENTANA[tipo][1] * FS)) / FS
    for r, s in enumerate(SENALES):
        ax = ejes[r, c]
        for cat in CATEGORIAS + [None]:
            media, ic, n_suj = promedio_grupo(tipo, s, cat)
            if cat is None:
                ax.plot(t, media, color="k", lw=2, label="all")
                ax.fill_between(t, media - ic, media + ic, color="k", alpha=0.15)
            else:
                ax.plot(t, media, color=COLORES[cat], lw=1.2, label=cat)
            # pico en 0-60 s: máximo valor absoluto de la media
            sel = (t >= PICO[0]) & (t <= PICO[1])
            k = np.nanargmax(np.abs(media[sel]))
            resumen.append({"tipo": tipo, "senal": s, "categoria": cat or "all", "n_sujetos": n_suj,
                            "pico_z": media[sel][k], "latencia_pico_s": t[sel][k],
                            "ic_excluye_0": bool(abs(media[sel][k]) > ic[sel][k])})
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.axhline(0, color="k", lw=0.5)
        if c == 0:
            ax.set_ylabel(f"{NOMBRES[s]}\n(Δz)")
        if r == 0:
            ax.set_title("Video onset (blue screen → video)" if tipo == "inicio"
                         else "Video offset (video → blue screen)", fontweight="bold")
    ejes[-1, c].set_xlabel("Time from step (s)")
ejes[0, 1].legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(SALIDA / "fig_escalones.png", dpi=150)
fig.savefig(SALIDA / "fig_escalones.pdf")

res = pd.DataFrame(resumen)
res.to_csv(SALIDA / "resumen.csv", index=False)
np.savez_compressed(SALIDA / "epocas.npz", **{f"{tipo}_{s}": np.array(segs[(tipo, s)])
                                             for tipo in VENTANA for s in SENALES})
meta.to_csv(SALIDA / "epocas_meta.csv", index=False)

pd.set_option("display.width", 140)
print("\nRespuesta promedio de todos los sujetos (pico en 0-60 s):")
print(res[res.categoria == "all"].round(3).to_string(index=False))
print("\nPico por categoría, solo inicio:")
print(res[(res.tipo == "inicio") & (res.categoria != "all")]
      .pivot(index="senal", columns="categoria", values="pico_z").round(2).to_string())
print("\nFigura:", SALIDA / "fig_escalones.png")
