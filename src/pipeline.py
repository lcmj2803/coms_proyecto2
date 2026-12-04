"""Integración: ¿hay señal? -> SNR -> modulación -> confianza."""

from collections import namedtuple

import numpy as np
import torch

from src.detection import (
    N_SAMPLES,
    SNR_PISO_DB,
    detectar_senal,
    estimar_snr_espectral,
)

DESCONOCIDA = "desconocida"

from src.pre_procesamiento import CLASSES, normalize_iq_batch
from src.constelacion import imagen_constelacion
from src.entrenar_cnn2d import ESCALA
from src.models import ModulationCNN2D

# Posiciones en CLASSES: la del ruido y las de las 6 modulaciones.
I_RUIDO = CLASSES.index("ruido")
I_MODS = [i for i in range(len(CLASSES)) if i != I_RUIDO]
MODULACIONES = tuple(CLASSES[i] for i in I_MODS)

Resultado = namedtuple(
    "Resultado",
    ["hay_senal", "snr_db", "clase", "confianza"],
)


def iq_a_complejo(obs):
    """Convierte una observación (2, N_SAMPLES) real en (N_SAMPLES,) compleja.

    Fila 0 = I (parte real), fila 1 = Q (parte imaginaria).
    """
    obs = np.asarray(obs)
    if obs.shape != (2, N_SAMPLES):
        raise ValueError(
            "Se esperaba forma (2, {}), llegó {}.".format(N_SAMPLES, obs.shape)
        )
    return obs[0] + 1j * obs[1]


def medir_snr(complejo):
    """Es/N0 espectral en dB, o None si el estimador quedó en el piso.

    SNR_PISO_DB (-20) es el recorte cuando T <= 1, o cuando la cuenta
    cae por debajo. No es una medición de -20 dB.
    """
    snr_db = float(estimar_snr_espectral(complejo))
    if snr_db <= SNR_PISO_DB:
        return None
    return snr_db


def entrada_red(obs, cnn):
    """Tensor de entrada que espera cada red, para una observación (2, N_SAMPLES).

    CNN 2D (ModulationCNN2D): imagen de la constelación recuperada, por
    ESCALA (la misma del entrenamiento) -> (1, 1, 32, 32) float32.
    CNN 1D (cualquier otra): I/Q normalizado -> (1, 2, N_SAMPLES) float32.
    """
    if isinstance(cnn, ModulationCNN2D):
        imagen = imagen_constelacion(np.asarray(obs)) * ESCALA
        # [None, None] agrega los ejes de lote y canal: (32, 32) -> (1, 1, 32, 32).
        return torch.from_numpy(np.ascontiguousarray(imagen, dtype=np.float32))[None, None]
    lote = normalize_iq_batch(np.asarray(obs)[None, ...])
    return torch.from_numpy(np.ascontiguousarray(lote))


def logits(obs, red):
    """Puntuaciones crudas (antes del softmax) de una red: arreglo (7,) en el orden de CLASSES."""
    red.eval()
    with torch.no_grad():
        return red(entrada_red(obs, red))[0].numpy().astype(np.float64)


def softmax(z, temperatura=1.0):
    """softmax(z / T). Restar el máximo no cambia el resultado y evita que exp desborde.

    Entrada: z = [2, 1, 0], T = 1 -> [0.665 0.245 0.090]; T = 2 -> [0.506 0.307 0.186].
    """
    a = np.asarray(z, dtype=np.float64) / temperatura
    e = np.exp(a - a.max())
    return e / e.sum()


def probabilidades(obs, red):
    """Softmax de una red para una observación: arreglo (7,) en el orden de CLASSES."""
    return softmax(logits(obs, red))


def analizar(obs, cnn, umbral=None, veto=None, temperatura=None):
    """Encadena detección, SNR y la CNN.

    obs tiene forma (2, N_SAMPLES). cnn es la red ya cargada: CNN 1D
    (ModulationCNN, I/Q crudo) o CNN 2D (ModulationCNN2D, constelación).
    entrada_red() arma la entrada que corresponde a cada una.

    hay_senal queda en True solo si el detector ve energía y la CNN
    elige una modulación. Si la red elige "ruido", hay_senal pasa a
    False y la confianza es la de esa clase. Si el detector no ve
    señal, no se llama a la red: clase "ruido" y confianza None.

    veto (opcional, otra red ya cargada): si llega, ELLA decide el veto
    y cnn solo elige la modulación. Si veto elige "ruido", hay_senal pasa
    a False y la confianza es la de "ruido" según veto (cnn no corre).
    Si no, cnn elige la mejor de las 6 modulaciones (nunca "ruido") y la
    confianza es su probabilidad reescalada para que las 6 sumen 1:
    P(modulación | hay señal). Sistema elegido con val (el que cargan
    desafio/lector.py cargar_sistema() y el chat):
    analizar(obs, cnn2d_v1, veto=cnn1d_v1). La opción b del 2026-11-28
    usaba veto=cnn1d_v2; empató a menos de 1 punto y no se eligió
    (results/v2_seleccion_val.json). Sin veto, todo es como antes.

    temperatura (opcional, solo con veto): divide los 6 logits de
    modulación antes del softmax (temperature scaling). No cambia la
    clase elegida, solo la confianza. El valor ajustado en val está en
    results/calibracion.json (src/calibracion.py). Con None, T = 1.

    umbral (opcional, entre 0 y 1): si la red elige una modulación con
    confianza menor que umbral, la clase pasa a "desconocida". hay_senal
    sigue en True (el detector sí vio energía) y la confianza se
    conserva. Con umbral=None no se rechaza nada.

    snr_db es None por tres motivos, y queda en None siempre que
    hay_senal termina en False. Si el detector calla, no se llama a
    medir_snr(): None significa "no hay señal". Si el detector ve
    energía y medir_snr() devuelve None, significa "piso del
    estimador" (el recorte en SNR_PISO_DB, no una medición de -20 dB).
    Si el detector ve energía y la CNN elige "ruido", el sistema
    descartó la señal: snr_db pasa a None y la confianza de esa clase
    se conserva. Al medir el error contra snr_inst_db hay que omitir
    los tres. El ruido del CSV ya queda fuera: su referencia es nan.
    """
    complejo = iq_a_complejo(obs)
    hay_senal = bool(detectar_senal(complejo))

    if not hay_senal:
        return Resultado(False, None, "ruido", None)

    snr_db = medir_snr(complejo)

    if temperatura is not None and veto is None:
        raise ValueError("temperatura se ajustó para el sistema con veto (6 modulaciones).")

    if veto is None:
        # Una sola red: elige entre las 7 clases y su "ruido" veta.
        proba = probabilidades(obs, cnn)
        indice = int(np.argmax(proba))
        clase = CLASSES[indice]
        confianza = float(proba[indice])
        if clase == "ruido":
            return Resultado(False, None, "ruido", confianza)
    else:
        # Dos redes: veto decide si es ruido; cnn, qué modulación.
        proba_veto = probabilidades(obs, veto)
        if int(np.argmax(proba_veto)) == I_RUIDO:
            return Resultado(False, None, "ruido", float(proba_veto[I_RUIDO]))
        # logits[I_MODS] toma las 6 columnas de modulación, sin "ruido".
        # El softmax sobre esas 6 es lo mismo que tomar las 6 probabilidades
        # de las 7 y reescalarlas para que sumen 1: P(modulación | hay señal).
        # Ej.: proba = [.1 .5 .1 .1 .1 .0 .1] -> .5 / .9 = 0.556.
        proba_mods = softmax(logits(obs, cnn)[I_MODS], temperatura or 1.0)
        k = int(np.argmax(proba_mods))
        clase = MODULACIONES[k]
        confianza = float(proba_mods[k])

    if umbral is not None and confianza < umbral:
        clase = DESCONOCIDA

    return Resultado(hay_senal, snr_db, clase, confianza)


