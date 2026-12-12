"""Ventanas alrededor de los escalones (inicio y final de vídeo) y pseudoescalones al azar."""
import numpy as np
from senales import FS, VIDEOS_EMOCIONALES, ID_AZUL

SENALES_PPG = ["hr", "pa", "bl"]
VENTANA = (-30, 60)     # s respecto al escalón (enmienda 1)
BASE = (-30, 0)         # s, línea base que se resta
AJUSTE = (-10, 60)      # s, tramo que se usa para ajustar los modelos


def zscore(x):
    return (x - np.nanmean(x)) / np.nanstd(x)


def escalones(video):
    """Índices (muestras de 4 Hz) de inicio y final de los vídeos emocionales."""
    v = video
    ini = [i for i in range(1, len(v)) if v[i] in VIDEOS_EMOCIONALES and v[i - 1] == ID_AZUL]
    fin = [i for i in range(1, len(v)) if v[i] == ID_AZUL and v[i - 1] in VIDEOS_EMOCIONALES]
    return ini, fin


def rangos_azules(video):
    """Para cada pantalla azul, el rango de instantes donde cabe una ventana completa
    sin tocar ningún vídeo: [inicio_azul + 30 s, final_azul - 60 s]."""
    azul = (video == ID_AZUL).astype(int)
    d = np.diff(np.r_[0, azul, 0])
    ini, fin = np.where(d == 1)[0], np.where(d == -1)[0]       # fin = primera muestra no azul
    a, b = int(-VENTANA[0] * FS), int(VENTANA[1] * FS)
    return [(i + a, f - b) for i, f in zip(ini, fin) if f - b > i + a]


def recortar(x, i, base_s=BASE):
    """Ventana VENTANA alrededor de i, menos la media de la línea base base_s."""
    a, b = int(VENTANA[0] * FS), int(VENTANA[1] * FS)
    if i + a < 0 or i + b > len(x):
        return None
    seg = x[i + a:i + b].copy()
    base = seg[int((base_s[0] - VENTANA[0]) * FS): int((base_s[1] - VENTANA[0]) * FS)]
    if np.mean(np.isfinite(base)) < 0.5:
        return None
    return seg - np.nanmean(base)


def tiempo():
    return np.arange(int(VENTANA[0] * FS), int(VENTANA[1] * FS)) / FS
