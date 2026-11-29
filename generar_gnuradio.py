"""Pieza B del Exp. 6: genera el set de GNU Radio en data/gnuradio/.

Llama a radioml_tx.py (el flowgraph No GUI de radioml_tx.grc) UNA VEZ POR
PAREJA (modulación, Es/N0), cada una en su propio proceso, y corta su salida
en observaciones de 1024 muestras con el mismo formato que dataset.py:
X.npy (N, 2, 1024) float32 + meta.csv con las mismas columnas.

Correr desde la raíz del proyecto con el Python del sistema (el que tiene
GNU Radio):

    python3 generar_gnuradio.py

Por qué un proceso por pareja: con la misma semilla, dos corridas en procesos
distintos dan exactamente los mismos bits; varios flowgraphs creados dentro de
un mismo proceso, no (comprobado el 2026-11-28).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.dataset import ESN0_DB_VALUES, MODS, N_SAMPLES, SPS, save_split

ROOT = Path(__file__).resolve().parent
TX_SCRIPT = ROOT / "radioml_tx.py"
TX_FILE = ROOT / "data" / "gnuradio" / "tx.cfile"   # ruta fija del File Sink

SPLIT = "gnuradio"
OBS_PER_PAIR = 100        # igual que val, test, exp6 e ideal
SPLIT_SEED = 6            # train 1, val 2, test 3, exp6 4, ideal 5
GR_SEED_BASE = 1000       # semilla de cada corrida: 1000, 1001, ...

# Transitorio del RRC al arrancar: 11 símbolos x 8 muestras = 88, con margen.
DESCARTE = 200
# Cada observación ocupa 1024 + 8 muestras del flujo: las 8 extra permiten
# empezar en cualquiera de las 8 fases de muestreo, como RANDOM_TIMING en train.
PASO = N_SAMPLES + SPS

# El ruido se genera con la señal multiplicada por ~0: a -300 dB,
# Multiply Const = sqrt(1e-30 / 8) ≈ 3.5e-16. (eng_float no acepta -inf.)
ESN0_RUIDO_DB = -300.0


def correr_flowgraph(mod, esn0_db, seed, n_muestras):
    """Corre radioml_tx.py en un proceso nuevo y devuelve sus muestras complejas."""
    comando = [
        "python3", str(TX_SCRIPT),
        "--mod", mod,
        "--esn0-db", repr(float(esn0_db)),
        "--seed", str(seed),
        "--n-muestras", str(n_muestras),
    ]
    # check=True: si el flowgraph falla, se detiene todo en vez de guardar basura.
    subprocess.run(comando, cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    x = np.fromfile(TX_FILE, dtype=np.complex64)
    if x.size != n_muestras:
        raise RuntimeError("{} {} dB: {} muestras en vez de {}".format(
            mod, esn0_db, x.size, n_muestras))
    return x


def cortar(x, rng):
    """Corta OBS_PER_PAIR observaciones (2, 1024) con fase de muestreo al azar."""
    obs = []
    for k in range(OBS_PER_PAIR):
        inicio = DESCARTE + k * PASO + int(rng.integers(0, SPS))
        tramo = x[inicio:inicio + N_SAMPLES]
        # Fila 0 = I (parte real), fila 1 = Q (parte imaginaria).
        obs.append(np.stack([tramo.real, tramo.imag]).astype(np.float32))
    return obs


def main():
    rng = np.random.default_rng(SPLIT_SEED)
    n_muestras = DESCARTE + OBS_PER_PAIR * PASO

    # Lista de corridas: (clase, Es/N0 que se pide, Es/N0 que va a meta.csv).
    corridas = [(mod, float(e), float(e)) for mod in MODS for e in ESN0_DB_VALUES]
    # El ruido: tantas corridas como niveles de Es/N0, para tener 1600 como en val.
    corridas += [("ruido", ESN0_RUIDO_DB, float("nan")) for _ in ESN0_DB_VALUES]

    X, meta = [], []
    for i, (clase, esn0_pedido, esn0_meta) in enumerate(corridas):
        seed = GR_SEED_BASE + i
        # Para el ruido da igual qué constelación use el flowgraph: sale multiplicada por ~0.
        mod_gr = "QPSK" if clase == "ruido" else clase
        x = correr_flowgraph(mod_gr, esn0_pedido, seed, n_muestras)
        for o in cortar(x, rng):
            X.append(o)
            meta.append({
                "mod": clase,
                "snr_db": esn0_meta,
                # Sin fading, el SNR instantáneo es el nominal.
                "snr_inst_db": esn0_meta,
                # GNU Radio sin CFO, con la constelación en su orientación de
                # referencia (fase 0) y sin ganancia: valores dentro del rango de train.
                "cfo": 0.0 if clase != "ruido" else float("nan"),
                "phase": 0.0 if clase != "ruido" else float("nan"),
                "amp": 1.0,
                "channel": "gnuradio" if clase != "ruido" else "noise_only",
                "seed": seed,
            })
        print("{:3d}/{} {:7s} {:>7} dB  seed {}".format(
            i + 1, len(corridas), clase,
            "ruido" if clase == "ruido" else "{:+.0f}".format(esn0_pedido), seed),
            flush=True)

    save_split(SPLIT, np.stack(X), meta)


if __name__ == "__main__":
    sys.exit(main())
