"""Lectura de CASE y extracción de señales a 4 Hz.

Señales que devuelve, todas en una rejilla común de 4 Hz:
  eda   : actividad electrodérmica (µS), filtro de mediana 0,2 s + paso bajo 1 Hz
  hr    : frecuencia cardiaca latido a latido (lpm), del PPG
  pa    : amplitud de cada pulso del PPG (unidades del sensor)
  bl    : línea base del pulso (nivel medio de cada latido, sin filtro paso alto)
  skt   : temperatura de la piel (°C), paso bajo 0,5 Hz
  mov   : envolvente del EMG del trapecio (control de movimiento)
  arousal, valence : anotaciones del joystick (0,5 a 9,5)
  video : ID del vídeo en cada muestra
"""
import numpy as np
import pandas as pd
from scipy import signal, ndimage
import neurokit2 as nk

FS_RAW = 1000          # Hz, señales fisiológicas de CASE
FS = 4                 # Hz, rejilla común de trabajo
FS_PPG = 125           # Hz, para detectar latidos
HUECO_MAX_S = 3.0      # s, más de esto sin latidos válidos = dato no válido

VIDEOS_EMOCIONALES = {1: "amusing-1", 2: "amusing-2", 3: "boring-1", 4: "boring-2",
                      5: "relaxed-1", 6: "relaxed-2", 7: "scary-1", 8: "scary-2"}
ID_AZUL = 11           # pantalla azul entre vídeos


def categoria(id_video):
    return VIDEOS_EMOCIONALES[int(id_video)].split("-")[0]


def leer_sujeto(raiz, n):
    """raiz = carpeta 'interpolated'. Devuelve (fisiológicas, anotaciones)."""
    fis = pd.read_csv(f"{raiz}/physiological/sub_{n}.csv",
                      usecols=["daqtime", "bvp", "gsr", "skt", "emg_trap", "video"])
    ann = pd.read_csv(f"{raiz}/annotations/sub_{n}.csv")
    return fis, ann


def _paso_bajo(x, fc, fs, orden=4):
    sos = signal.butter(orden, fc, btype="low", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def hampel(x, ventana=11, k=3.0, suelo_rel=0.5):
    """Sustituye por NaN los latidos atípicos.

    Mediana móvil de `ventana` latidos; atípico si se aleja más de k·MAD.
    La MAD tiene un suelo (suelo_rel × MAD global) porque la cuantización
    de los intervalos entre latidos puede dar MAD = 0 y marcarlo todo.
    """
    s = pd.Series(x)
    med = s.rolling(ventana, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(ventana, center=True, min_periods=1).median()
    mad_global = np.nanmedian(np.abs(x - np.nanmedian(x)))
    mad = np.maximum(mad, suelo_rel * mad_global)
    malo = (s - med).abs() > k * 1.4826 * mad
    y = x.astype(float).copy()
    y[malo.to_numpy()] = np.nan
    return y


def latidos(bvp_1k):
    """Detecta latidos y mide HR, PA y BL de cada uno. Tiempos en s."""
    x_lp = _paso_bajo(bvp_1k, 8.0, FS_RAW)[::FS_RAW // FS_PPG]        # 125 Hz, conserva el nivel
    sos = signal.butter(2, 0.5, btype="high", fs=FS_PPG, output="sos")
    x_bp = signal.sosfiltfilt(sos, x_lp)                               # sin deriva, para picos
    picos = nk.ppg_findpeaks(x_bp, sampling_rate=FS_PPG)["PPG_Peaks"]
    picos = np.asarray(picos, dtype=int)
    t, hr, pa, bl = [], [], [], []
    for a, b in zip(picos[:-1], picos[1:]):
        valle = a + int(np.argmin(x_bp[a:b]))                          # valle antes del pico b
        t.append(b / FS_PPG)
        hr.append(60.0 / ((b - a) / FS_PPG))
        pa.append(x_bp[b] - x_bp[valle])
        bl.append(np.mean(x_lp[a:b]))
    t = np.array(t)
    out = {"hr": hampel(np.array(hr)), "pa": hampel(np.array(pa)), "bl": hampel(np.array(bl))}
    return t, out


def a_rejilla(t_lat, valores, t_rej):
    """Interpola valores latido a latido a la rejilla; NaN en huecos > HUECO_MAX_S."""
    ok = np.isfinite(valores)
    tv, v = t_lat[ok], valores[ok]
    y = np.interp(t_rej, tv, v, left=np.nan, right=np.nan)
    # distancia al latido válido más cercano por cada lado
    i = np.searchsorted(tv, t_rej)
    antes = np.where(i > 0, t_rej - tv[np.clip(i - 1, 0, len(tv) - 1)], np.inf)
    despues = np.where(i < len(tv), tv[np.clip(i, 0, len(tv) - 1)] - t_rej, np.inf)
    y[(antes + despues) > HUECO_MAX_S] = np.nan
    return y


def procesar_sujeto(raiz, n):
    """Devuelve un dict con todas las señales en la rejilla de 4 Hz."""
    fis, ann = leer_sujeto(raiz, n)
    t_ms = fis["daqtime"].to_numpy(float)
    t_s = (t_ms - t_ms[0]) / 1000.0
    t_rej = np.arange(0, t_s[-1], 1.0 / FS)

    # EDA: mediana 0,2 s (picos impulsivos) + paso bajo 1 Hz
    eda = ndimage.median_filter(fis["gsr"].to_numpy(float), size=int(0.2 * FS_RAW) + 1)
    eda = np.interp(t_rej, t_s, _paso_bajo(eda, 1.0, FS_RAW))

    # Temperatura: paso bajo 0,5 Hz
    skt = np.interp(t_rej, t_s, _paso_bajo(fis["skt"].to_numpy(float), 0.5, FS_RAW))

    # EMG del trapecio: banda 20-450 Hz, rectificado, paso bajo 1 Hz (envolvente)
    sos = signal.butter(4, [20, 450], btype="band", fs=FS_RAW, output="sos")
    emg = np.abs(signal.sosfiltfilt(sos, fis["emg_trap"].to_numpy(float)))
    mov = np.interp(t_rej, t_s, _paso_bajo(emg, 1.0, FS_RAW))

    # PPG: latidos -> HR, PA, BL
    t_lat, lat = latidos(fis["bvp"].to_numpy(float))
    ppg = {k: a_rejilla(t_lat, v, t_rej) for k, v in lat.items()}
    descartados = {k: float(np.mean(~np.isfinite(v))) for k, v in lat.items()}

    # Vídeo: valor de la muestra fisiológica más cercana
    idx = np.clip(np.searchsorted(t_s, t_rej), 0, len(t_s) - 1)
    video = fis["video"].to_numpy()[idx].astype(int)

    # Anotaciones: mismo reloj global (jstime = daqtime)
    t_ann = (ann["jstime"].to_numpy(float) - t_ms[0]) / 1000.0
    aro = np.interp(t_rej, t_ann, ann["arousal"].to_numpy(float), left=np.nan, right=np.nan)
    val = np.interp(t_rej, t_ann, ann["valence"].to_numpy(float), left=np.nan, right=np.nan)

    return {"t": t_rej, "eda": eda, "hr": ppg["hr"], "pa": ppg["pa"], "bl": ppg["bl"],
            "skt": skt, "mov": mov, "arousal": aro, "valence": val, "video": video,
            "descartados_hr": descartados["hr"], "descartados_pa": descartados["pa"],
            "descartados_bl": descartados["bl"]}
