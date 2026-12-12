"""Enmienda 1, parte B: modelos de la respuesta al escalón de HR, PA y BL.

Entrada: u(t) = 1 durante el vídeo, 0 en la pantalla azul. Para cada sujeto se
promedian sus 8 inicios y sus 8 finales y se ajustan juntos (tramo -10 a 60 s).
Todos los modelos comparten un retardo θ.

  M1  lineal, primer orden:        K_s/(τ3 s+1)                      (3 parámetros)
  M2  lineal, dos ramas:           K_t·s/((τ1 s+1)(τ2 s+1)) + K_s/(τ3 s+1)
      la rama transitoria cambia de signo al final del vídeo           (6 parámetros)
  M3  no lineal, dos ramas:        igual que M2, pero la rama transitoria recibe
      |du/dt|: responde igual al inicio y al final                     (6 parámetros)

Comparación por BIC en cada sujeto. M2 frente a M3 es la prueba de no linealidad;
M1 frente a M2/M3 indica si hace falta la rama transitoria. ¿Existe rama sostenida?:
Wilcoxon de K_s frente a 0 con el mejor modelo de dos ramas.

Salidas en results/modelos/: parametros.csv, comparacion.csv, fig_modelos.png/.pdf
Uso:  python scripts/modelos_escalon.py
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epocas import SENALES_PPG, AJUSTE, zscore, escalones, recortar, tiempo

plt.rcParams["font.family"] = "DejaVu Sans"
PROC, SALIDA = Path("data/proc"), Path("results/modelos")
SALIDA.mkdir(parents=True, exist_ok=True)
NOMBRES = {"hr": "HR", "pa": "Pulse amplitude", "bl": "Pulse baseline"}
t_all = tiempo()
sel = (t_all >= AJUSTE[0]) & (t_all <= AJUSTE[1])
t = t_all[sel]


# ---------- respuestas de cada rama a un escalón en t = 0 ----------
def transitoria(t, theta, tau1, r):
    """Respuesta de s/((τ1 s+1)(τ2 s+1)) al escalón unitario, τ2 = r·τ1 (r < 1)."""
    tp = np.clip(t - theta, 0, None)
    tau2 = r * tau1
    return (np.exp(-tp / tau1) - np.exp(-tp / tau2)) / (tau1 - tau2)

def sostenida(t, theta, tau3):
    tp = np.clip(t - theta, 0, None)
    return 1 - np.exp(-tp / tau3)

def predecir(modelo, p, t):
    """Devuelve (respuesta al inicio, respuesta al final), ambas con línea base 0."""
    if modelo == "M1":
        theta, Ks, tau3 = p
        s = Ks * sostenida(t, theta, tau3)
        return s, -s
    theta, Kt, tau1, r, Ks, tau3 = p
    tr = Kt * transitoria(t, theta, tau1, r)
    s = Ks * sostenida(t, theta, tau3)
    signo_final = -1 if modelo == "M2" else +1
    return tr + s, signo_final * tr - s

PARAM = {"M1": ["theta", "K_s", "tau3"],
         "M2": ["theta", "K_t", "tau1", "r", "K_s", "tau3"],
         "M3": ["theta", "K_t", "tau1", "r", "K_s", "tau3"]}
LIM = {"theta": (0, 10), "K_s": (-5, 5), "tau3": (0.5, 60),
       "K_t": (-50, 50), "tau1": (0.5, 40), "r": (0.05, 0.9)}
INICIOS = [dict(theta=th, K_s=0.0, tau3=5.0, K_t=kt, tau1=t1, r=0.3)
           for th in (0.5, 3.0) for kt in (-3.0, 3.0) for t1 in (2.0, 8.0)]


def ajustar(modelo, y_ini, y_fin):
    nombres = PARAM[modelo]
    lo = [LIM[k][0] for k in nombres]; hi = [LIM[k][1] for k in nombres]
    ok_i, ok_f = np.isfinite(y_ini), np.isfinite(y_fin)
    def res(p):
        a, b = predecir(modelo, p, t)
        return np.r_[(a - y_ini)[ok_i], (b - y_fin)[ok_f]]
    mejor = None
    for ini in INICIOS:
        p0 = np.clip([ini[k] for k in nombres], lo, hi)
        try:
            sol = optimize.least_squares(res, p0, bounds=(lo, hi))
        except ValueError:
            continue
        if mejor is None or sol.cost < mejor.cost:
            mejor = sol
    n = ok_i.sum() + ok_f.sum()
    rss = 2 * mejor.cost
    yy = np.r_[y_ini[ok_i], y_fin[ok_f]]
    return {"params": dict(zip(nombres, mejor.x)), "rss": rss, "n": n,
            "bic": n * np.log(rss / n) + len(nombres) * np.log(n),
            "r2": 1 - rss / np.sum((yy - yy.mean()) ** 2)}


# ---------- curvas promedio por sujeto ----------
curvas = {s: [] for s in SENALES_PPG}
for n in range(1, 31):
    d = np.load(PROC / f"sub_{n}.npz")
    ini, fin = escalones(d["video"])
    for s in SENALES_PPG:
        z = zscore(d[s])
        a = [x for x in (recortar(z, i) for i in ini) if x is not None]
        b = [x for x in (recortar(z, i) for i in fin) if x is not None]
        curvas[s].append((n, np.nanmean(a, axis=0)[sel], np.nanmean(b, axis=0)[sel]))

filas = []
for s in SENALES_PPG:
    for n, y_i, y_f in curvas[s]:
        for m in PARAM:
            r = ajustar(m, y_i, y_f)
            filas.append({"senal": s, "sujeto": n, "modelo": m, "bic": r["bic"], "r2": r["r2"], **r["params"]})
par = pd.DataFrame(filas)
par.to_csv(SALIDA / "parametros.csv", index=False)

# ---------- comparación ----------
comp = []
for s in SENALES_PPG:
    B = par[par.senal == s].pivot(index="sujeto", columns="modelo", values="bic")
    R2 = par[par.senal == s].pivot(index="sujeto", columns="modelo", values="r2")
    gana = B.idxmin(axis=1).value_counts()
    d23 = B["M2"] - B["M3"]                 # > 0: gana el no lineal
    d12 = B["M1"] - B[["M2", "M3"]].min(axis=1)
    mejor2 = "M3" if d23.median() > 0 else "M2"
    Ks = par[(par.senal == s) & (par.modelo == mejor2)]["K_s"]
    P = par[(par.senal == s) & (par.modelo == mejor2)]
    comp.append({"senal": s,
                 "gana_M1": gana.get("M1", 0), "gana_M2": gana.get("M2", 0), "gana_M3": gana.get("M3", 0),
                 "r2_med_M1": R2["M1"].median(), "r2_med_M2": R2["M2"].median(), "r2_med_M3": R2["M3"].median(),
                 "dBIC_M2-M3_med": d23.median(), "p_no_lineal": stats.wilcoxon(d23).pvalue,
                 "dBIC_M1-dosramas_med": d12.median(), "p_transitoria": stats.wilcoxon(d12).pvalue,
                 "mejor_dos_ramas": mejor2,
                 "K_s_med": Ks.median(), "p_K_s": stats.wilcoxon(Ks).pvalue,
                 "theta_med": P.theta.median(), "tau1_med": P.tau1.median(),
                 "tau2_med": (P.tau1 * P.r).median(), "tau3_med": P.tau3.median()})
comp = pd.DataFrame(comp)
comp.to_csv(SALIDA / "comparacion.csv", index=False)

# ---------- figura: promedio de grupo con los modelos ajustados al promedio ----------
fig, ejes = plt.subplots(len(SENALES_PPG), 2, figsize=(10, 8), sharex=True)
for r_, s in enumerate(SENALES_PPG):
    Yi = np.array([c[1] for c in curvas[s]]); Yf = np.array([c[2] for c in curvas[s]])
    gi, gf = np.nanmean(Yi, axis=0), np.nanmean(Yf, axis=0)
    for c_, (y, nombre) in enumerate(((gi, "onset"), (gf, "offset"))):
        Y = Yi if c_ == 0 else Yf
        ic = stats.t.ppf(0.975, len(Y) - 1) * np.nanstd(Y, axis=0, ddof=1) / np.sqrt(len(Y))
        ax = ejes[r_, c_]
        ax.plot(t, y, "k", lw=2, label="data (mean of 30)")
        ax.fill_between(t, y - ic, y + ic, color="k", alpha=0.12)
        for m, col, ls in (("M1", "tab:green", ":"), ("M2", "tab:blue", "--"), ("M3", "tab:red", "-")):
            ra = ajustar(m, gi, gf)
            pred = predecir(m, list(ra["params"].values()), t)[c_]
            ax.plot(t, pred, color=col, ls=ls, lw=1.4, label=f"{m} (R²={ra['r2']:.2f})")
        ax.axvline(0, color="k", lw=0.8, ls=":"); ax.axhline(0, color="k", lw=0.5)
        if c_ == 0:
            ax.set_ylabel(f"{NOMBRES[s]}\n(Δz)")
        if r_ == 0:
            ax.set_title(f"Video {nombre}", fontweight="bold")
        ax.legend(fontsize=7, loc="best")
    ejes[-1, 0].set_xlabel("Time from step (s)"); ejes[-1, 1].set_xlabel("Time from step (s)")
fig.tight_layout()
fig.savefig(SALIDA / "fig_modelos.png", dpi=150); fig.savefig(SALIDA / "fig_modelos.pdf")

pd.set_option("display.width", 160)
print("Comparación de modelos por sujeto (30 sujetos):")
print(comp.round(3).T.to_string())
print("\nFigura:", SALIDA / "fig_modelos.png")
