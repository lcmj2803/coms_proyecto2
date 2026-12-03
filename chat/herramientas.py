"""Paso 1 del chat del desafío: las herramientas, sin LLM todavía.

Idea: correr analizar() (src/pipeline.py) UNA vez sobre cada observación
del conjunto y guardar la tabla. Después, las herramientas solo leen esa
tabla. Así el LLM nunca toca las muestras IQ: solo ve resultados.

Mientras no llegue la data del desafío, el conjunto es data/test.
Importante: aquí NO se lee meta.csv. En el desafío no habrá etiquetas,
así que el chat tampoco debe verlas con test (si no, haría trampa).

Uso, desde la raíz del repo:
    .venv/bin/python -m chat.herramientas            # data/test
    .venv/bin/python -m chat.herramientas data/otro  # otra carpeta
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch

from src.models import ModulationCNN2D
from src.pipeline import analizar
from src.pre_procesamiento import CLASSES

RAIZ = Path(__file__).resolve().parent.parent
COLUMNAS = ["indice", "hay_senal", "snr_db", "clase", "confianza"]


def cargar_cnn2d(ruta=RAIZ / "models" / "cnn2d.pt"):
    """La CNN 2D con los pesos de la mejor época, en modo evaluación."""
    red = ModulationCNN2D(num_classes=len(CLASSES))
    red.load_state_dict(torch.load(ruta, map_location="cpu", weights_only=True))
    red.eval()
    return red


def _texto(valor):
    """None -> "" en el CSV (la celda vacía significa 'no aplica')."""
    return "" if valor is None else valor


def analizar_conjunto(carpeta, red):
    """Corre analizar() sobre cada observación de carpeta/X.npy.

    Devuelve una lista de diccionarios, uno por observación:
        {"indice": 0, "hay_senal": True, "snr_db": 12.3,
         "clase": "QPSK", "confianza": 0.91}
    snr_db y confianza pueden ser None (ver el docstring de analizar()).
    """
    # mmap_mode="r": lee del disco a medida que se usa, sin copiar todo a RAM.
    X = np.load(Path(carpeta) / "X.npy", mmap_mode="r", allow_pickle=False)
    filas = []
    for i in range(len(X)):
        r = analizar(X[i], red)
        filas.append({
            "indice": i,
            "hay_senal": r.hay_senal,
            "snr_db": r.snr_db,
            "clase": r.clase,
            "confianza": r.confianza,
        })
    return filas


def guardar_tabla(filas, ruta):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
        escritor.writeheader()
        for fila in filas:
            escritor.writerow({k: _texto(fila[k]) for k in COLUMNAS})


def leer_tabla(ruta):
    """Inversa de guardar_tabla: el CSV vuelve a tipos de Python."""
    filas = []
    with open(ruta, newline="", encoding="utf-8") as f:
        for d in csv.DictReader(f):
            filas.append({
                "indice": int(d["indice"]),
                "hay_senal": d["hay_senal"] == "True",
                "snr_db": float(d["snr_db"]) if d["snr_db"] else None,
                "clase": d["clase"],
                "confianza": float(d["confianza"]) if d["confianza"] else None,
            })
    return filas


def tabla_de(carpeta):
    """La tabla del conjunto: la lee del caché o la calcula y la guarda.

    Caché: results/chat_<nombre de la carpeta>.csv
    """
    carpeta = Path(carpeta)
    cache = RAIZ / "results" / "chat_{}.csv".format(carpeta.name)
    if cache.exists():
        return leer_tabla(cache)
    filas = analizar_conjunto(carpeta, cargar_cnn2d())
    guardar_tabla(filas, cache)
    return filas


def tabla_desafio(carpeta):
    """La tabla de una carpeta del desafío (un archivo por señal), con el
    sistema elegido «2D v1 + veto 1D v1» de desafio/lector.py.

    Mismas claves que tabla_de() más archivo, formato y aviso. hay_senal es
    None cuando el archivo no se pudo usar (ver aviso). No hay caché: son
    pocos archivos y así la tabla nunca queda vieja.
    """
    import math
    from desafio.lector import cargar_calibracion, cargar_sistema, tabla

    cnn2d, veto = cargar_sistema()
    temperatura, umbral = cargar_calibracion()
    T = tabla(carpeta, cnn2d, veto, temperatura, umbral)

    def nada_si_nan(x):  # pandas guarda "no aplica" como NaN; el chat quiere None
        return None if x is None or (isinstance(x, float) and math.isnan(x)) else x

    filas = []
    for i, f in enumerate(T.to_dict("records")):
        detectada = nada_si_nan(f["Detectada"])
        filas.append({
            "indice": i,
            "archivo": f["Señal"],
            "formato": nada_si_nan(f["Formato"]),
            "aviso": f["Aviso"] or "",
            "hay_senal": None if detectada is None else detectada == "Sí",
            "snr_db": nada_si_nan(f["SNR (dB)"]),
            "clase": nada_si_nan(f["Modulación"]),
            "confianza": nada_si_nan(f["Confianza"]),
            "con_umbral": nada_si_nan(f["Con umbral"]),
        })
    return filas


if __name__ == "__main__":
    carpeta = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "data" / "test"
    filas = tabla_de(carpeta)
    print("Observaciones:", len(filas))
    print("Primera:", filas[0])
