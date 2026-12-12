"""Enmienda 1, parte A: ¿las respuestas al cambio de pantalla son reales y no son movimiento?

1. Control con instantes al azar: se colocan pseudoescalones en momentos aleatorios
   de las pantallas azules (donde no cambia nada) y se repite el promedio 1000 veces.
   La respuesta real es significativa si su máximo |media| en 0-60 s supera el
   percentil 95 de los máximos al azar (corrige el problema de buscar el máximo).
2. Control de movimiento con el EMG del trapecio:
   a) ¿el EMG responde al cambio de pantalla?
   b) correlación, evento a evento, entre la respuesta del EMG (0-5 s) y la de cada
      señal del PPG, dentro de cada sujeto (Spearman; Wilcoxon de las 30 rho);
   c) sensibilidad: curvas del PPG usando solo los eventos con EMG por debajo de la
      mediana del sujeto.

Salidas en results/controles/: fig_controles.png/.pdf, significacion.csv, movimiento.csv
Uso:  python scripts/controles.py
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from senales import FS
from epocas import SENALES_PPG, zscore, escalones, rangos_azules, recortar, tiempo

plt.rcParams["font.family"] = "DejaVu Sans"
PROC, SALIDA = Path("data/proc"), Path("results/controles")
SALIDA.mkdir(parents=True, exist_ok=True)
SENALES = SENALES_PPG + ["mov"]
NOMBRES = {"hr": "HR", "pa": "Pulse amplitude", "bl": "Pulse baseline", "mov": "Trapezius EMG"}
N_AZAR, SEMILLA = 1000, 2027
VENT_RESP = {"hr": (0, 5), "pa": (5, 15), "bl": (3, 8), "mov": (0, 5)}   # s, respuesta por evento
t = tiempo()
sel_pico = (t >= 0) & (t <= 60)

# ---- carga y ventanas reales ----
datos = []
for n in range(1, 31):
    d = np.load(PROC / f"sub_{n}.npz")
    z = {s: zscore(d[s]) for s in SENALES}
    ini, fin = escalones(d["video"])
    ev = {}
    for tipo, idx in (("inicio", ini), ("final", fin)):
        segs = [{s: recortar(z[s], i) for s in SENALES} for i in idx]
        ev[tipo] = [sg for sg in segs if all(v is not None for v in sg.values())]
    datos.append({"z": z, "ev": ev, "azul": rangos_azules(d["video"])})

def curva_grupo(lista_por_sujeto, s):
    """Media por sujeto y luego media entre sujetos."""
    P = np.array([np.nanmean([e[s] for e in evs], axis=0) for evs in lista_por_sujeto if len(evs)])
    return np.nanmean(P, axis=0), P

# ---- 1. control con instantes al azar ----
rng = np.random.default_rng(SEMILLA)
nulos = {s: np.empty((N_AZAR, len(t))) for s in SENALES}
for k in range(N_AZAR):
    por_sujeto = []
    for D in datos:
        evs = []
        for a, b in D["azul"]:
            i = int(rng.integers(a, b))
            sg = {s: recortar(D["z"][s], i) for s in SENALES}
            if all(v is not None for v in sg.values()):
                evs.append(sg)
        por_sujeto.append(evs)
    for s in SENALES:
        nulos[s][k] = curva_grupo(por_sujeto, s)[0]

filas = []
for tipo in ("inicio", "final"):
    for s in SENALES:
        media, _ = curva_grupo([D["ev"][tipo] for D in datos], s)
        real = np.nanmax(np.abs(media[sel_pico]))
        nulo_max = np.nanmax(np.abs(nulos[s][:, sel_pico]), axis=1)
        k = np.nanargmax(np.abs(media[sel_pico]))
        filas.append({"tipo": tipo, "senal": s, "pico_z": media[sel_pico][k],
                      "latencia_s": t[sel_pico][k], "umbral_95_azar": np.percentile(nulo_max, 95),
                      "p_azar": (1 + np.sum(nulo_max >= real)) / (1 + N_AZAR)})
sig = pd.DataFrame(filas)
sig.to_csv(SALIDA / "significacion.csv", index=False)

# ---- 2. control de movimiento ----
def resp(seg, s):
    a, b = VENT_RESP[s]
    m = (t >= a) & (t < b)
    return np.nanmean(seg[s][m])

mov_filas = []
for s in SENALES_PPG:
    rhos = []
    for D in datos:
        evs = D["ev"]["inicio"] + D["ev"]["final"]
        x = np.array([resp(e, "mov") for e in evs]); y = np.array([resp(e, s) for e in evs])
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 6:
            rhos.append(stats.spearmanr(x[ok], y[ok])[0])
    rhos = np.array(rhos)
    w = stats.wilcoxon(rhos)
    mov_filas.append({"senal": s, "n_sujetos": len(rhos), "rho_mediana": np.median(rhos),
                      "rho_q25": np.percentile(rhos, 25), "rho_q75": np.percentile(rhos, 75),
                      "p_wilcoxon": w.pvalue})
movi = pd.DataFrame(mov_filas)
movi.to_csv(SALIDA / "movimiento.csv", index=False)

# sensibilidad: solo eventos con EMG bajo (por debajo de la mediana del sujeto)
def eventos_quietos(evs):
    if not evs:
        return evs
    m = np.array([resp(e, "mov") for e in evs])
    return [e for e, v in zip(evs, m) if v <= np.nanmedian(m)]

# ---- figura ----
fig, ejes = plt.subplots(len(SENALES), 2, figsize=(10, 10), sharex=True)
for c, tipo in enumerate(("inicio", "final")):
    for r, s in enumerate(SENALES):
        ax = ejes[r, c]
        lo, hi = np.nanpercentile(nulos[s], [2.5, 97.5], axis=0)
        ax.fill_between(t, lo, hi, color="tab:blue", alpha=0.2, label="random instants (95 %)")
        media, P = curva_grupo([D["ev"][tipo] for D in datos], s)
        ic = stats.t.ppf(0.975, len(P) - 1) * np.nanstd(P, axis=0, ddof=1) / np.sqrt(len(P))
        ax.plot(t, media, "k", lw=2, label="all events")
        ax.fill_between(t, media - ic, media + ic, color="k", alpha=0.12)
        if s != "mov":
            mq, _ = curva_grupo([eventos_quietos(D["ev"][tipo]) for D in datos], s)
            ax.plot(t, mq, color="tab:red", lw=1.2, ls="--", label="low-EMG events only")
        ax.axvline(0, color="k", lw=0.8, ls=":"); ax.axhline(0, color="k", lw=0.5)
        fila = sig[(sig.tipo == tipo) & (sig.senal == s)].iloc[0]
        ax.text(0.98, 0.95, f"p = {fila.p_azar:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=8)
        if c == 0:
            ax.set_ylabel(f"{NOMBRES[s]}\n(Δz)")
        if r == 0:
            ax.set_title("Video onset" if tipo == "inicio" else "Video offset", fontweight="bold")
    ejes[-1, c].set_xlabel("Time from step (s)")
ejes[0, 1].legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(SALIDA / "fig_controles.png", dpi=150); fig.savefig(SALIDA / "fig_controles.pdf")

pd.set_option("display.width", 140)
print("1. Significación frente a instantes al azar (máximo |media| en 0-60 s):")
print(sig.round(3).to_string(index=False))
print("\n2. Movimiento: Spearman entre respuesta del EMG y del PPG, evento a evento, por sujeto:")
print(movi.round(3).to_string(index=False))
print("\nFigura:", SALIDA / "fig_controles.png")
