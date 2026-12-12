"""Paso 1: procesa los 30 sujetos y guarda las señales a 4 Hz en data/proc/.

Uso:  python scripts/preprocesar.py
Tarda unos minutos (lee ~2,4 millones de filas por sujeto).
"""
import sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from senales import procesar_sujeto

RAIZ = Path("data/raw/CASE/CASE_full/data/interpolated")
SALIDA = Path("data/proc")
SALIDA.mkdir(parents=True, exist_ok=True)

for n in range(1, 31):
    t0 = time.time()
    d = procesar_sujeto(RAIZ, n)
    np.savez_compressed(SALIDA / f"sub_{n}.npz", **d)
    validos = {k: 100 * np.mean(np.isfinite(d[k])) for k in ("eda", "hr", "pa", "bl", "skt", "mov", "arousal")}
    print(f"sub_{n:>2}: {len(d['t']) / 4 / 60:5.1f} min | válido %: "
          + " ".join(f"{k}={v:5.1f}" for k, v in validos.items())
          + f" | latidos descartados {100 * d['descartados_pa']:4.1f}% | {time.time() - t0:4.1f} s",
          flush=True)
print("Listo:", SALIDA)
