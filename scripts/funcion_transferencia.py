"""Enmienda 3: función de transferencia de cada parámetro del PPG al inicio del vídeo,
ajustada a la curva promedio de los 30 sujetos, con IC 95 % por bootstrap de sujetos.

Modelo (rama transitoria; la rama sostenida no fue significativa en la enmienda 2):
    G(s) = K_t · s · e^{−θ s} / ((τ1 s + 1)(τ2 s + 1)),   τ2 < τ1
Como comprobación se ajusta también el modelo con rama sostenida K_s/(τ3 s + 1).

Línea base −30 a −5 s; ajuste de −10 a 60 s; solo inicio de vídeo; HR, PA y BL.
Bootstrap: 1000 remuestreos de sujetos con reemplazo; IC por percentiles.

Salidas en results/funcion_transferencia/: parametros.csv, fig_ft.png/.pdf
Uso:  python scripts/funcion_transferencia.py
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epocas import SENALES_PPG, AJUSTE, zscore, escalones, recortar, tiempo

plt.rcParams["font.family"] = "DejaVu Sans"
PROC, SALIDA = Path("data/proc"), Path("results/funcion_transferencia")
SALIDA.mkdir(parents=True, exist_ok=True)
BASE2 = (-30, -5)
N_BOOT, SEMILLA = 1000, 2027
NOMBRES = {"hr": "HR", "pa": "Pulse amplitude", "bl": "Pulse baseline"}
t = tiempo()
sel = (t >= AJUSTE[0]) & (t <= AJUSTE[1])
ta = t[sel]
fino = np.arange(-10, 60, 0.05)


def g(tt, theta, tau1, r):
    tp = np.clip(tt - theta, 0, None); tau2 = r * tau1
    return (np.exp(-tp / tau1) - np.exp(-tp / tau2)) / (tau1 - tau2)

def transitorio(p, tt):                       # p = θ, K_t, τ1, r
    return p[1] * g(tt, p[0], p[2], p[3])

def dos_ramas(p, tt):                         # p = θ, K_t, τ1, r, K_s, τ3
    tp = np.clip(tt - p[0], 0, None)
    return transitorio(p[:4], tt) + p[4] * (1 - np.exp(-tp / p[5]))

MOD = {"transitorio": (transitorio, [-5, -50, 0.5, 0.05], [10, 50, 40, 0.9]),
       "dos_ramas": (dos_ramas, [-5, -50, 0.5, 0.05, -5, 0.5], [10, 50, 40, 0.9, 5, 60])}

def ajustar(y, nombre, inicios):
    f, lo, hi = MOD[nombre]
    ok = np.isfinite(y)
    mejor = None
    for p0 in inicios:
        try:
            s = optimize.least_squares(lambda p: (f(p, ta) - y)[ok], np.clip(p0, lo, hi), bounds=(lo, hi))
        except ValueError:
            continue
        if mejor is None or s.cost < mejor.cost:
            mejor = s
    return mejor.x, 1 - 2 * mejor.cost / np.sum((y[ok] - y[ok].mean()) ** 2)

INICIOS = [[th, kt, t1, 0.3, 0.0, 10.0] for th in (-2.0, 1.0, 4.0) for kt in (-3.0, 3.0) for t1 in (2.0, 8.0)]

def derivados(p):
    tr = transitorio(p[:4], fino)
    k = np.argmax(np.abs(tr))
    return {"theta": p[0], "K_t": p[1], "tau1": p[2], "tau2": p[2] * p[3], "pico": tr[k], "t_pico": fino[k]}

# ---- curvas de inicio por sujeto ----
Y = {s: [] for s in SENALES_PPG}
for n in range(1, 31):
    d = np.load(PROC / f"sub_{n}.npz")
    ini, _ = escalones(d["video"])
    for s in SENALES_PPG:
        z = zscore(d[s])
        segs = [x for x in (recortar(z, i, BASE2) for i in ini) if x is not None]
        Y[s].append(np.nanmean(segs, axis=0)[sel])
Y = {s: np.array(v) for s, v in Y.items()}

rng = np.random.default_rng(SEMILLA)
filas, curvas = [], {}
for s in SENALES_PPG:
    y = np.nanmean(Y[s], axis=0)
    est = {}
    for m in MOD:
        p, r2 = ajustar(y, m, [p0[:len(MOD[m][1])] for p0 in INICIOS])
        est[m] = (p, r2)
    p_hat = est["transitorio"][0]
    boot, boot_Ks, banda = [], [], []
    for b in range(N_BOOT):
        yb = np.nanmean(Y[s][rng.integers(0, len(Y[s]), len(Y[s]))], axis=0)
        pb, _ = ajustar(yb, "transitorio", [p_hat, [p_hat[0], p_hat[1], 2.0, 0.3], [p_hat[0], p_hat[1], 8.0, 0.3]])
        boot.append(derivados(pb)); banda.append(transitorio(pb, ta))
        p2 = list(est["dos_ramas"][0])
        pb2, _ = ajustar(yb, "dos_ramas", [p2])
        boot_Ks.append(pb2[4])
    B = pd.DataFrame(boot)
    punto = derivados(p_hat)
    lo_, hi_ = MOD["transitorio"][1], MOD["transitorio"][2]
    en_limite = [n for n, v, a, b in zip(["theta", "K_t", "tau1", "r"], p_hat, lo_, hi_)
                 if np.isclose(v, a, rtol=1e-3) or np.isclose(v, b, rtol=1e-3)]
    fila = {"senal": s, "R2_transitorio": est["transitorio"][1], "R2_dos_ramas": est["dos_ramas"][1],
            "parametros_en_limite": ",".join(en_limite) or "ninguno"}
    for k, v in punto.items():
        fila[k] = v
        fila[f"{k}_IC"] = f"[{B[k].quantile(.025):.2f}, {B[k].quantile(.975):.2f}]"
    fila["K_s"] = est["dos_ramas"][0][4]
    fila["K_s_IC"] = f"[{np.quantile(boot_Ks, .025):.2f}, {np.quantile(boot_Ks, .975):.2f}]"
    filas.append(fila)
    curvas[s] = (y, transitorio(p_hat, ta), np.percentile(banda, [2.5, 97.5], axis=0), Y[s])
    print(f"{s}: listo", flush=True)

res = pd.DataFrame(filas)
res.to_csv(SALIDA / "parametros.csv", index=False)

# ---- figura ----
fig, ejes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, s in zip(ejes, SENALES_PPG):
    y, pred, (lo, hi), Ys = curvas[s]
    ic = 1.96 * np.nanstd(Ys, axis=0, ddof=1) / np.sqrt(len(Ys))
    ax.plot(ta, y, "k", lw=2, label="data (mean of 30)")
    ax.fill_between(ta, y - ic, y + ic, color="k", alpha=0.12)
    ax.plot(ta, pred, "tab:red", lw=1.6, label="fitted G(s)")
    ax.fill_between(ta, lo, hi, color="tab:red", alpha=0.2, label="model 95 % CI (bootstrap)")
    ax.axvline(0, color="k", lw=0.8, ls=":"); ax.axhline(0, color="k", lw=0.5)
    f = res[res.senal == s].iloc[0]
    ax.set_title(f"{NOMBRES[s]}  (R² = {f.R2_transitorio:.2f})", fontweight="bold")
    ax.set_xlabel("Time from video onset (s)")
ejes[0].set_ylabel("Δz"); ejes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(SALIDA / "fig_ft.png", dpi=150); fig.savefig(SALIDA / "fig_ft.pdf")

pd.set_option("display.width", 160)
print("\nFunción de transferencia al inicio del vídeo (curva promedio, IC 95 % bootstrap de sujetos):")
print(res.round(3).T.to_string())
print("\nG(s) = K_t·s·e^(−θs) / ((τ1·s + 1)(τ2·s + 1)):")
for _, f in res.iterrows():
    print(f"  {f.senal.upper():>2}: G(s) = {f.K_t:.2f}·s·e^({-f.theta:.2f}s) / (({f.tau1:.2f}s + 1)({f.tau2:.2f}s + 1))"
          f"   pico {f.pico:.2f} z a {f.t_pico:.1f} s")
print("\nFigura:", SALIDA / "fig_ft.png")
