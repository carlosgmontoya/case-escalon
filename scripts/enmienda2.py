"""Enmienda 2: movimiento con ventana corregida, retardo de la marca de vídeo y
modelos ajustados por separado al inicio y al final.

Cambio respecto a la enmienda 1: línea base de −30 a −5 s (la de −30 a 0 s
incluía el pico de movimiento previo al inicio).

1. Movimiento: respuesta del EMG del trapecio de −5 a +5 s. Para cada sujeto se
   separan sus eventos en EMG bajo y alto (mediana del sujeto) y se mide la
   respuesta del PPG en cada grupo (HR 0–5 s, BL 3–8 s, PA 5–15 s).
     - ¿Hay respuesta con EMG bajo?  Wilcoxon de la respuesta frente a 0.
     - ¿Depende del movimiento?      Wilcoxon pareado EMG bajo vs. alto.
   Regla: si con EMG bajo la respuesta no difiere de 0 (p ≥ 0,05), esa señal se
   declara dependiente del movimiento.
2. Marca de vídeo: instante del máximo del EMG entre −10 y +10 s en cada evento.
3. Modelos por separado: en cada sujeto, el inicio y el final se ajustan cada uno
   con  y = K_t·g(t−θ) + K_s·(1 − e^{−(t−θ)/τ3}),  θ ∈ [−5, 10] s (puede ser
   negativo si la marca llega tarde). Se calcula el pico (con signo) y el tiempo
   hasta el pico de la rama transitoria.
     - Linealidad: un sistema lineal da picos de signo opuesto al inicio y al
       final; se contrasta  pico_inicio + pico_final = 0  (Wilcoxon).
     - Rama sostenida: K_s frente a 0, por separado en inicio y final.

Salidas en results/enmienda2/
Uso:  python scripts/enmienda2.py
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
from epocas import SENALES_PPG, AJUSTE, zscore, escalones, rangos_azules, recortar, tiempo

plt.rcParams["font.family"] = "DejaVu Sans"
PROC, SALIDA = Path("data/proc"), Path("results/enmienda2")
SALIDA.mkdir(parents=True, exist_ok=True)
BASE2 = (-30, -5)
SENALES = SENALES_PPG + ["mov"]
NOMBRES = {"hr": "HR", "pa": "Pulse amplitude", "bl": "Pulse baseline", "mov": "Trapezius EMG"}
VENT_RESP = {"hr": (0, 5), "pa": (5, 15), "bl": (3, 8), "mov": (-5, 5)}
N_AZAR, SEMILLA = 1000, 2027
TIPOS = ("inicio", "final")
t = tiempo()

def resp(seg, s):
    a, b = VENT_RESP[s]
    return np.nanmean(seg[s][(t >= a) & (t < b)])

# ---------------- carga ----------------
datos = []
for n in range(1, 31):
    d = np.load(PROC / f"sub_{n}.npz")
    z = {s: zscore(d[s]) for s in SENALES}
    ini, fin = escalones(d["video"])
    ev = {}
    for tipo, idx in zip(TIPOS, (ini, fin)):
        segs = [{s: recortar(z[s], i, BASE2) for s in SENALES} for i in idx]
        ev[tipo] = [sg for sg in segs if all(v is not None for v in sg.values())]
    datos.append({"n": n, "z": z, "ev": ev, "azul": rangos_azules(d["video"])})

def curva(lista, s):
    P = np.array([np.nanmean([e[s] for e in evs], axis=0) for evs in lista if len(evs)])
    return np.nanmean(P, axis=0), P

def partir(evs):
    """Eventos de un sujeto con EMG (−5..5 s) por debajo / por encima de su mediana."""
    m = np.array([resp(e, "mov") for e in evs])
    med = np.nanmedian(m)
    return [e for e, v in zip(evs, m) if v <= med], [e for e, v in zip(evs, m) if v > med]

# ---------------- banda al azar (con la nueva línea base) ----------------
rng = np.random.default_rng(SEMILLA)
nulos = {s: np.empty((N_AZAR, len(t))) for s in SENALES}
for k in range(N_AZAR):
    lista = []
    for D in datos:
        evs = []
        for a, b in D["azul"]:
            i = int(rng.integers(a, b))
            sg = {s: recortar(D["z"][s], i, BASE2) for s in SENALES}
            if all(v is not None for v in sg.values()):
                evs.append(sg)
        lista.append(evs)
    for s in SENALES:
        nulos[s][k] = curva(lista, s)[0]

# ---------------- 1. movimiento ----------------
mov = []
for tipo in TIPOS:
    for s in SENALES_PPG:
        bajo, alto = [], []
        for D in datos:
            b_, a_ = partir(D["ev"][tipo])
            bajo.append(np.nanmean([resp(e, s) for e in b_]))
            alto.append(np.nanmean([resp(e, s) for e in a_]))
        bajo, alto = np.array(bajo), np.array(alto)
        mov.append({"tipo": tipo, "senal": s,
                    "resp_EMG_bajo_med": np.nanmedian(bajo), "p_bajo_vs_0": stats.wilcoxon(bajo, nan_policy="omit").pvalue,
                    "resp_EMG_alto_med": np.nanmedian(alto), "p_bajo_vs_alto": stats.wilcoxon(bajo, alto, nan_policy="omit").pvalue,
                    "dependiente_mov": bool(stats.wilcoxon(bajo, nan_policy="omit").pvalue >= 0.05)})
mov = pd.DataFrame(mov)
mov.to_csv(SALIDA / "movimiento.csv", index=False)

# ---------------- 2. retardo de la marca ----------------
marca = []
sel10 = (t >= -10) & (t <= 10)
for D in datos:
    for tipo in TIPOS:
        for e in D["ev"][tipo]:
            x = e["mov"][sel10]
            if np.any(np.isfinite(x)):
                marca.append({"sujeto": D["n"], "tipo": tipo, "t_max_emg": t[sel10][np.nanargmax(x)],
                              "max_emg": np.nanmax(x)})
marca = pd.DataFrame(marca)
marca.to_csv(SALIDA / "marca.csv", index=False)
res_marca = marca.groupby("tipo").agg(n=("t_max_emg", "size"), mediana_s=("t_max_emg", "median"),
                                      q25=("t_max_emg", lambda v: v.quantile(.25)),
                                      q75=("t_max_emg", lambda v: v.quantile(.75)),
                                      frac_entre_m3_y_0=("t_max_emg", lambda v: np.mean((v >= -3) & (v < 0))))

# ---------------- 3. modelos por separado ----------------
sel = (t >= AJUSTE[0]) & (t <= AJUSTE[1])
ta = t[sel]

def g(tt, theta, tau1, r):
    tp = np.clip(tt - theta, 0, None); tau2 = r * tau1
    return (np.exp(-tp / tau1) - np.exp(-tp / tau2)) / (tau1 - tau2)

def modelo(p, tt):
    theta, Kt, tau1, r, Ks, tau3 = p
    tp = np.clip(tt - theta, 0, None)
    return Kt * g(tt, theta, tau1, r) + Ks * (1 - np.exp(-tp / tau3))

LO = [-5, -50, 0.5, 0.05, -5, 0.5]; HI = [10, 50, 40, 0.9, 5, 60]
def ajustar(y):
    ok = np.isfinite(y)
    mejor = None
    for th in (-2.0, 1.0, 4.0):
        for kt in (-3.0, 3.0):
            for t1 in (2.0, 8.0):
                try:
                    s_ = optimize.least_squares(lambda p: (modelo(p, ta) - y)[ok], [th, kt, t1, 0.3, 0.0, 10.0],
                                                bounds=(LO, HI))
                except ValueError:
                    continue
                if mejor is None or s_.cost < mejor.cost:
                    mejor = s_
    p = mejor.x
    fino = np.arange(-10, 60, 0.05)
    tr = p[1] * g(fino, p[0], p[2], p[3])
    k = np.argmax(np.abs(tr))
    yy = y[ok]
    return {"theta": p[0], "K_t": p[1], "tau1": p[2], "tau2": p[2] * p[3], "K_s": p[4], "tau3": p[5],
            "pico": tr[k], "t_pico": fino[k], "r2": 1 - 2 * mejor.cost / np.sum((yy - yy.mean()) ** 2)}

filas = []
for D in datos:
    for s in SENALES_PPG:
        for tipo in TIPOS:
            y = np.nanmean([e[s] for e in D["ev"][tipo]], axis=0)[sel]
            filas.append({"sujeto": D["n"], "senal": s, "tipo": tipo, **ajustar(y)})
par = pd.DataFrame(filas)
par.to_csv(SALIDA / "parametros_separados.csv", index=False)

res = []
for s in SENALES_PPG:
    P = par[par.senal == s].pivot(index="sujeto", columns="tipo")
    pi, pf = P["pico"]["inicio"], P["pico"]["final"]
    fila = {"senal": s}
    for tipo in TIPOS:
        Q = par[(par.senal == s) & (par.tipo == tipo)]
        fila.update({f"pico_{tipo}_med": Q.pico.median(), f"p_pico_{tipo}": stats.wilcoxon(Q.pico).pvalue,
                     f"t_pico_{tipo}_med": Q.t_pico.median(),
                     f"t_pico_{tipo}_iqr": f"{Q.t_pico.quantile(.25):.1f}-{Q.t_pico.quantile(.75):.1f}",
                     f"theta_{tipo}_med": Q.theta.median(),
                     f"K_s_{tipo}_med": Q.K_s.median(), f"p_K_s_{tipo}": stats.wilcoxon(Q.K_s).pvalue,
                     f"r2_{tipo}_med": Q.r2.median()})
    fila.update({"suma_picos_med": (pi + pf).median(), "p_linealidad": stats.wilcoxon(pi + pf).pvalue,
                 "mismo_signo_n": int(np.sum(np.sign(pi) == np.sign(pf)))})
    res.append(fila)
res = pd.DataFrame(res)
res.to_csv(SALIDA / "resumen_modelos.csv", index=False)

# ---------------- figuras ----------------
fig, ejes = plt.subplots(4, 2, figsize=(10, 10), sharex=True)
for c, tipo in enumerate(TIPOS):
    for r_, s in enumerate(SENALES):
        ax = ejes[r_, c]
        lo, hi = np.nanpercentile(nulos[s], [2.5, 97.5], axis=0)
        ax.fill_between(t, lo, hi, color="tab:blue", alpha=0.2, label="random instants (95 %)")
        m, _ = curva([D["ev"][tipo] for D in datos], s)
        ax.plot(t, m, "k", lw=2, label="all events")
        if s != "mov":
            mb, _ = curva([partir(D["ev"][tipo])[0] for D in datos], s)
            ma, _ = curva([partir(D["ev"][tipo])[1] for D in datos], s)
            ax.plot(t, mb, color="tab:green", lw=1.3, label="low EMG (−5..5 s)")
            ax.plot(t, ma, color="tab:red", lw=1.3, ls="--", label="high EMG (−5..5 s)")
        ax.axvspan(*BASE2, color="0.9", zorder=0)
        ax.axvline(0, color="k", lw=0.8, ls=":"); ax.axhline(0, color="k", lw=0.5)
        if c == 0: ax.set_ylabel(f"{NOMBRES[s]}\n(Δz)")
        if r_ == 0: ax.set_title("Video onset" if tipo == "inicio" else "Video offset", fontweight="bold")
    ejes[-1, c].set_xlabel("Time from step (s)")
ejes[0, 1].legend(fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(SALIDA / "fig_movimiento.png", dpi=150); fig.savefig(SALIDA / "fig_movimiento.pdf")

fig, ax = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
for c, tipo in enumerate(TIPOS):
    ax[c].hist(marca[marca.tipo == tipo].t_max_emg, bins=np.arange(-10, 10.5, 0.5), color="0.4")
    ax[c].axvline(0, color="k", ls=":"); ax[c].set_xlabel("Time of EMG maximum (s)")
    ax[c].set_title("Video onset" if tipo == "inicio" else "Video offset", fontweight="bold")
ax[0].set_ylabel("Events")
fig.tight_layout(); fig.savefig(SALIDA / "fig_marca.png", dpi=150)

fig, ejes = plt.subplots(3, 2, figsize=(10, 8), sharex=True)
for r_, s in enumerate(SENALES_PPG):
    for c, tipo in enumerate(TIPOS):
        m, P = curva([D["ev"][tipo] for D in datos], s)
        y = m[sel]
        ic = stats.t.ppf(0.975, len(P) - 1) * np.nanstd(P, axis=0, ddof=1)[sel] / np.sqrt(len(P))
        f = ajustar(y)
        p = [f["theta"], f["K_t"], f["tau1"], f["tau2"] / f["tau1"], f["K_s"], f["tau3"]]
        ax = ejes[r_, c]
        ax.plot(ta, y, "k", lw=2, label="data (mean of 30)")
        ax.fill_between(ta, y - ic, y + ic, color="k", alpha=0.12)
        ax.plot(ta, modelo(p, ta), "tab:red", lw=1.5, label=f"two-branch fit (R²={f['r2']:.2f})")
        ax.axvline(0, color="k", lw=0.8, ls=":"); ax.axhline(0, color="k", lw=0.5)
        ax.legend(fontsize=7)
        if c == 0: ax.set_ylabel(f"{NOMBRES[s]}\n(Δz)")
        if r_ == 0: ax.set_title("Video onset" if tipo == "inicio" else "Video offset", fontweight="bold")
    ejes[-1, 0].set_xlabel("Time from step (s)"); ejes[-1, 1].set_xlabel("Time from step (s)")
fig.tight_layout(); fig.savefig(SALIDA / "fig_modelos_separados.png", dpi=150)
fig.savefig(SALIDA / "fig_modelos_separados.pdf")

pd.set_option("display.width", 160)
print("1. Movimiento (EMG de −5 a +5 s; respuesta del PPG por sujeto con EMG bajo y alto):")
print(mov.round(3).to_string(index=False))
print("\n2. Instante del máximo del EMG respecto a la marca de vídeo (s):")
print(res_marca.round(2).to_string())
print("\n3. Modelos ajustados por separado (30 sujetos):")
print(res.round(3).T.to_string())
print("\nFiguras en", SALIDA)
