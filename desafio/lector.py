"""Desafío: de una carpeta de archivos desconocidos a la tabla
Señal · Detectada · SNR · Modulación · Confianza (una fila por archivo).

Tres piezas, en el orden en que se usan:
    leer(ruta)            -> el arreglo tal como viene en el archivo
    a_observacion(x)      -> (obs de forma (2, 1024) float32 o None, aviso)
    tabla(carpeta, ...)   -> DataFrame con una fila por archivo

El sistema es el elegido en results/v2_seleccion_val.json:
«2D v1 + veto 1D v1» (cargar_sistema()). La temperatura y el umbral de
«desconocida» salen de results/calibracion.json (src/calibracion.py,
ajustados en val v1): «Modulación» es la mejor apuesta de la red y
«Con umbral» la cambia a «desconocida» si la confianza queda bajo el umbral.

Uso desde la raíz del repo:
    .venv/bin/python -m desafio.lector desafio/data/ciego
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.detection import N_SAMPLES  # 1024: la longitud con la que se entrenó todo
from src.models import ModulationCNN, ModulationCNN2D
from src.pipeline import DESCONOCIDA, analizar
from src.pre_procesamiento import CLASSES

MODELOS_V1 = RAIZ / "models" / "v1_-10dB"
CRUDOS = {".cfile", ".bin", ".dat", ".iq"}  # bytes complex64 sin encabezado (formato de GNU Radio)
CALIBRACION = RAIZ / "results" / "calibracion.json"
COLUMNAS = ["Señal", "Formato", "Aviso", "Detectada", "SNR (dB)", "Modulación", "Confianza",
            "Con umbral"]


# ---------------------------------------------------------------- 1. leer
def leer(ruta):
    """Devuelve el contenido del archivo como arreglo de NumPy, sin tocarlo.

    .npy  -> np.load: recupera el arreglo con la forma y el dtype con que se guardó.
    .cfile/.bin/.dat/.iq -> np.fromfile(dtype=complex64): lee los bytes de 8 en 8
             (4 de I + 4 de Q) y los vuelve complejos. 8192 bytes -> 1024 complejos.
    .mat  -> scipy.io.loadmat: un dict {nombre: arreglo}; se toma la primera
             variable que no empiece con "__" (esas son metadatos de MATLAB).
    """
    ruta = Path(ruta)
    ext = ruta.suffix.lower()
    if ext == ".npy":
        return np.load(ruta, allow_pickle=False)
    if ext in CRUDOS:
        return np.fromfile(ruta, dtype=np.complex64)
    if ext == ".mat":
        from scipy.io import loadmat
        datos = {k: v for k, v in loadmat(ruta).items() if not k.startswith("__")}
        if not datos:
            raise ValueError("el .mat no tiene variables")
        return np.asarray(next(iter(datos.values())))
    raise ValueError(f"extensión {ext} no soportada")


def describir(x):
    """Texto corto con forma y tipo, ej. '(2, 1024) float32'."""
    return f"{tuple(x.shape)} {x.dtype}"


# ------------------------------------------------- 2. llevar a (2, 1024)
def a_observacion(x):
    """Convierte lo leído a la forma que espera analizar(): (2, N_SAMPLES) float32.

    Devuelve (obs, aviso). aviso es "" si el archivo ya venía bien; si hubo
    que corregirlo, dice qué se hizo. obs es None si no se puede usar.

    Casos:
      complejo (N,) o (1, N)  -> filas [real, imag]
      real (2, N)             -> tal cual
      real (N, 2)             -> transpuesto (.T intercambia los ejes)
      N > 1024                -> solo la primera ventana de 1024, con aviso
      N < 1024 u otra forma   -> None (no se adivina)
    """
    avisos = []
    x = np.squeeze(x)  # quita ejes de tamaño 1: (1, 1024) -> (1024,)

    if np.iscomplexobj(x):
        if x.ndim != 1:
            return None, f"complejo con forma {x.shape}: no sé cuál es el eje del tiempo"
        x = np.stack([x.real, x.imag])  # (N,) complejo -> (2, N) real
        avisos.append("venía complejo: se separó en I y Q")
    elif x.ndim == 2 and x.shape[0] != 2 and x.shape[1] == 2:
        x = x.T
        avisos.append(f"venía ({x.shape[1]}, 2): se transpuso")

    if x.ndim != 2 or x.shape[0] != 2:
        return None, f"forma {x.shape}: se esperaba (2, {N_SAMPLES})"

    n = x.shape[1]
    if n < N_SAMPLES:
        return None, f"{n} muestras: faltan para {N_SAMPLES}"
    if n > N_SAMPLES:
        avisos.append(f"{n} muestras: se analizó solo la primera ventana de {N_SAMPLES} "
                      f"(caben {n // N_SAMPLES})")
        x = x[:, :N_SAMPLES]

    return np.ascontiguousarray(x, dtype=np.float32), "; ".join(avisos)


# --------------------------------------------------------- 3. el sistema
def _cargar(clase_red, ruta):
    red = clase_red(num_classes=len(CLASSES))
    # load_state_dict copia los pesos guardados en la red vacía;
    # eval() la pone en modo inferencia (sin dropout, BN con estadísticas fijas).
    red.load_state_dict(torch.load(ruta, map_location="cpu", weights_only=True))
    return red.eval()


def cargar_sistema(carpeta=MODELOS_V1):
    """«2D v1 + veto 1D v1»: la 2D elige la modulación, la 1D decide si es ruido."""
    carpeta = Path(carpeta)
    return _cargar(ModulationCNN2D, carpeta / "cnn2d.pt"), _cargar(ModulationCNN, carpeta / "cnn.pt")


def cargar_calibracion(ruta=CALIBRACION):
    """(temperatura, umbral) de results/calibracion.json, o (None, None) si no existe."""
    ruta = Path(ruta)
    if not ruta.exists():
        return None, None
    d = json.loads(ruta.read_text(encoding="utf-8"))
    return d["temperatura"], d["umbral_desconocida"]


# ------------------------------------------------------------ 4. la tabla
def archivos(carpeta):
    """Los archivos que se saben leer, en orden alfabético."""
    exts = {".npy", ".mat"} | CRUDOS
    return sorted(p for p in Path(carpeta).iterdir() if p.suffix.lower() in exts)


def tabla(carpeta, cnn2d, veto, temperatura=None, umbral=None):
    """Una fila por archivo. Si un archivo no se puede usar, la fila lo dice en Aviso.

    temperatura y umbral: ver cargar_calibracion(). Sin umbral, «Con umbral»
    repite «Modulación».
    """
    filas = []
    for ruta in archivos(carpeta):
        fila = dict.fromkeys(COLUMNAS)
        fila["Señal"] = ruta.name
        try:
            x = leer(ruta)
            fila["Formato"] = describir(x)
            obs, aviso = a_observacion(x)
        except Exception as e:  # archivo corrupto, extensión rara: se anota y se sigue
            obs, aviso = None, f"no se pudo leer: {e}"
        fila["Aviso"] = aviso
        if obs is not None:
            with torch.no_grad():  # inferencia: no hace falta guardar gradientes
                r = analizar(obs, cnn2d, veto=veto, temperatura=temperatura)
            fila["Detectada"] = "Sí" if r.hay_senal else "No"
            fila["SNR (dB)"] = None if r.snr_db is None else round(float(r.snr_db), 1)
            fila["Modulación"] = r.clase
            fila["Confianza"] = None if r.confianza is None else round(float(r.confianza), 3)
            # Solo una modulación (hay_senal True) puede pasar a «desconocida»;
            # «ruido» se queda como está.
            dudosa = r.hay_senal and umbral is not None and r.confianza < umbral
            fila["Con umbral"] = DESCONOCIDA if dudosa else r.clase
        filas.append(fila)
    return pd.DataFrame(filas, columns=COLUMNAS)


if __name__ == "__main__":
    carpeta = sys.argv[1] if len(sys.argv) > 1 else RAIZ / "desafio" / "data" / "ciego"
    cnn2d, veto = cargar_sistema()
    temperatura, umbral = cargar_calibracion()
    print(tabla(carpeta, cnn2d, veto, temperatura, umbral).to_string(index=False))
