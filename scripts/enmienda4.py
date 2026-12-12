"""Enmienda 4: (A) nivel sostenido frente al ruido y (B) diferencias entre categorías.

Solo inicio de vídeo; línea base −30 a −5 s; señales HR, PA y BL.

A. Nivel sostenido: media de Δz entre 30 y 60 s tras el inicio (ya pasado el
   transitorio). Media por sujeto de sus 8 inicios y media de grupo.
   Nulo: 1000 repeticiones con pseudoinicios al azar en las pantallas azules
   (misma medida). p bilateral; DE del nulo; mínimo efecto detectable con
   potencia 80 % (MDE = 2,8 × DE del nulo); cociente nivel sostenido / pico.

B. Categorías (amusing, boring, relaxed, scary; 2 vídeos por sujeto y categoría):
   respuesta transitoria (HR 0–5 s, BL 3–8 s, PA 5–15 s) y nivel sostenido (30–60 s).
   - Friedman entre las 4 categorías (30 sujetos).
   - Contraste principal: alta activación (scary + amusing) frente a baja
     (boring + relaxed), Wilcoxon pareado. Holm sobre los contrastes de PA y BL
     (respuesta transitoria): son los 2 contrastes principales.
   - Relación con el arousal anotado: Spearman, dentro de cada sujeto, entre el
     cambio de arousal (0–60 s) y la respuesta de cada vídeo; Wilcoxon de las rho.
   La HR se informa como exploratoria (enmienda 2: componente anticipatoria).

Salidas en results/enmienda4/
Uso:  python scripts/enmienda4.py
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
from senales import categoria
from epocas import SENALES_PPG, zscore, escalones, rangos_azules, recortar, tiempo

plt.rcParams["font.family"] = "DejaVu Sans"
PROC, SALIDA = Path("data/proc"), Path("results/enmienda4")
SALIDA.mkdir(parents=True, exist_ok=True)
BASE2 = (-30, -5)
SOST = (30, 60)
TRANS = {"hr": (0, 5), "pa": (5, 15), "bl": (3, 8)}
CATS = ["amusing", "boring", "relaxed", "scary"]
ALTA, BAJA = ["scary", "amusing"], ["boring", "relaxed"]
COLORES = {"amusing": "#E69F00", "boring": "#7F7F7F", "relaxed": "#009E73", "scary": "#D55E00"}
NOMBRES = {"hr": "HR", "pa": "Pulse amplitude", "bl": "Pulse baseline"}
N_AZAR, SEMILLA = 1000, 2027
t = tiempo()

def media_vent(seg, v):
    return np.nanmean(seg[(t >= v[0]) & (t < v[1])])

# ---------------- carga ----------------
eventos, azules = [], []
for n in range(1, 31):
    d = np.load(PROC / f"sub_{n}.npz")
    z = {s: zscore(d[s]) for s in SENALES_PPG + ["arousal"]}
    ini, _ = escalones(d["video"])
    for i in ini:
        segs = {s: recortar(z[s], i, BASE2) for s in z}
        if segs["arousal"] is None:                 # la anotación no excluye eventos
            segs["arousal"] = np.full(len(t), np.nan)
        if all(segs[s] is not None for s in SENALES_PPG):
            eventos.append({"sujeto": n, "categoria": categoria(d["video"][i]), **segs})
    azules.append((n, z, rangos_azules(d["video"])))
ev = pd.DataFrame(eventos)
for s in SENALES_PPG:
    ev[f"{s}_trans"] = [media_vent(x, TRANS[s]) for x in ev[s]]
    ev[f"{s}_sost"] = [media_vent(x, SOST) for x in ev[s]]
ev["arousal_cambio"] = [media_vent(x, (0, 60)) for x in ev["arousal"]]

# ---------------- A. nivel sostenido ----------------
rng = np.random.default_rng(SEMILLA)
nulo = {s: np.empty(N_AZAR) for s in SENALES_PPG}
for k in range(N_AZAR):
    por_suj = {s: [] for s in SENALES_PPG}
    for n, z, rangos in azules:
        vals = {s: [] for s in SENALES_PPG}
        for a, b in rangos:
            i = int(rng.integers(a, b))
            for s in SENALES_PPG:
                seg = recortar(z[s], i, BASE2)
                if seg is not None:
                    vals[s].append(media_vent(seg, SOST))
        for s in SENALES_PPG:
            if vals[s]:
                por_suj[s].append(np.nanmean(vals[s]))
    for s in SENALES_PPG:
        nulo[s][k] = np.nanmean(por_suj[s])

filasA = []
for s in SENALES_PPG:
    por_suj = ev.groupby("sujeto")[f"{s}_sost"].mean()
    trans = ev.groupby("sujeto")[f"{s}_trans"].mean()
    real = por_suj.mean()
    de = np.std(nulo[s], ddof=1)
    filasA.append({"senal": s, "nivel_sostenido": real, "media_nulo": nulo[s].mean(), "DE_nulo": de,
                   "p_azar": (1 + np.sum(np.abs(nulo[s] - nulo[s].mean()) >= abs(real - nulo[s].mean()))) / (1 + N_AZAR),
                   "MDE_80": 2.8 * de, "respuesta_transitoria": trans.mean(),
                   "cociente_sost/trans": real / trans.mean()})
A = pd.DataFrame(filasA)
A.to_csv(SALIDA / "nivel_sostenido.csv", index=False)

# ---------------- B. categorías ----------------
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.empty(m); acc = 0
    for r, i in enumerate(o):
        acc = max(acc, (m - r) * p[i]); adj[i] = min(1, acc)
    return adj

filasB = []
for s in SENALES_PPG:
    for medida in ("trans", "sost"):
        col = f"{s}_{medida}"
        M = ev.pivot_table(index="sujeto", columns="categoria", values=col, aggfunc="mean")[CATS].dropna()
        fr = stats.friedmanchisquare(*[M[c] for c in CATS])
        alta, baja = M[ALTA].mean(axis=1), M[BAJA].mean(axis=1)
        w = stats.wilcoxon(alta, baja)
        rhos = []
        for n, g in ev.groupby("sujeto"):
            x, y = g["arousal_cambio"].to_numpy(), g[col].to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 5 and np.std(x[ok]) > 0:
                rhos.append(stats.spearmanr(x[ok], y[ok])[0])
        rhos = np.array(rhos)
        p_rho = stats.wilcoxon(rhos).pvalue if len(rhos) >= 6 else np.nan
        fila = {"senal": s, "medida": medida, "n_sujetos": len(M),
                **{f"med_{c}": M[c].median() for c in CATS},
                "p_friedman": fr.pvalue, "alta_menos_baja_med": (alta - baja).median(),
                "p_alta_vs_baja": w.pvalue, "rho_arousal_med": np.median(rhos) if len(rhos) else np.nan,
                "p_rho_arousal": p_rho,
                "principal": (s in ("pa", "bl")) and medida == "trans"}
        filasB.append(fila)
B = pd.DataFrame(filasB)
B["p_alta_vs_baja_holm"] = np.nan
pr = B.principal.to_numpy()
B.loc[pr, "p_alta_vs_baja_holm"] = holm(B.loc[pr, "p_alta_vs_baja"])
B.to_csv(SALIDA / "categorias.csv", index=False)

# ---------------- figura ----------------
fig, ejes = plt.subplots(2, 3, figsize=(13, 7), gridspec_kw={"height_ratios": [1.4, 1]})
for c, s in enumerate(SENALES_PPG):
    ax = ejes[0, c]
    for cat in CATS:
        P = np.array([np.nanmean(np.stack(g[s].to_numpy()), axis=0)
                      for _, g in ev[ev.categoria == cat].groupby("sujeto")])
        m = np.nanmean(P, axis=0)
        ax.plot(t, m, color=COLORES[cat], lw=1.6, label=cat)
    lo, hi = np.percentile(nulo[s], [2.5, 97.5])
    ax.fill_between([SOST[0], SOST[1]], lo, hi, color="tab:blue", alpha=0.2, label="random, 30–60 s (95 %)")
    ax.axvspan(*TRANS[s], color="0.85", zorder=0)
    ax.axvline(0, color="k", ls=":", lw=0.8); ax.axhline(0, color="k", lw=0.5)
    ax.set_title(NOMBRES[s] + (" (exploratory)" if s == "hr" else ""), fontweight="bold")
    ax.set_xlabel("Time from video onset (s)")
    if c == 0: ax.set_ylabel("Δz"); ax.legend(fontsize=7)
    ax = ejes[1, c]
    M = ev.pivot_table(index="sujeto", columns="categoria", values=f"{s}_trans", aggfunc="mean")[CATS]
    for k, cat in enumerate(CATS):
        x = np.full(len(M), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(M))
        ax.scatter(x, M[cat], s=10, color=COLORES[cat], alpha=0.6)
        ax.plot([k - 0.3, k + 0.3], [M[cat].median()] * 2, "k", lw=2)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(CATS)
    f = B[(B.senal == s) & (B.medida == "trans")].iloc[0]
    ax.set_title(f"Transient response  (Friedman p = {f.p_friedman:.3f})", fontsize=9)
    if c == 0: ax.set_ylabel("Δz per subject")
fig.tight_layout(); fig.savefig(SALIDA / "fig_enmienda4.png", dpi=150); fig.savefig(SALIDA / "fig_enmienda4.pdf")

pd.set_option("display.width", 170)
print("A. Nivel sostenido (30-60 s) frente a instantes al azar:")
print(A.round(3).to_string(index=False))
print("\nB. Categorías (mediana por sujeto; trans = respuesta transitoria, sost = nivel 30-60 s):")
print(B.round(3).T.to_string())
print("\nFigura:", SALIDA / "fig_enmienda4.png")
