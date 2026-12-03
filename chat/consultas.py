"""Paso 2 del chat del desafío: funciones que consultan la tabla.

Cada función recibe la tabla (la lista de filas de herramientas.tabla_de)
y devuelve un dict pequeño. Estas son las que el LLM podrá llamar en el
paso 3. Se mantienen chicas a propósito: el LLM lee lo que devuelven, y
leer cuesta tokens.

Prueba a mano, desde la raíz del repo:
    .venv/bin/python -m chat.consultas
"""

from collections import Counter

import numpy as np


def motivo(fila):
    """Por qué la fila quedó como quedó. Separa los tres casos de analizar().

    hay_senal False, confianza None   -> el detector no vio energía (la red no corrió)
    hay_senal False, confianza número -> el detector vio energía, la CNN eligió "ruido"
    hay_senal True,  snr_db None      -> hay señal, pero el SNR quedó en el piso del estimador
    hay_senal None                    -> el archivo no se pudo analizar (formato), ver su aviso
    """
    if fila["hay_senal"] is None:
        return "no se analizó: el formato del archivo no sirve ({})".format(fila.get("aviso", ""))
    if not fila["hay_senal"]:
        if fila["confianza"] is None:
            return "el detector de energía no vio señal; la CNN no corrió"
        return "el detector vio energía, pero la CNN la clasificó como ruido"
    if fila["snr_db"] is None:
        return "señal detectada; SNR por debajo del piso del estimador (-20 dB)"
    return "señal detectada y clasificada"


def _redondear(x, n):
    return None if x is None else round(x, n)


def analizar_senal(tabla, indice):
    """Resultado de una observación, con su motivo."""
    if not 0 <= indice < len(tabla):
        return {"error": "índice fuera de rango: hay {} observaciones (0 a {})".format(
            len(tabla), len(tabla) - 1)}
    fila = tabla[indice]
    return {
        "indice": indice,
        "hay_senal": fila["hay_senal"],
        "snr_db_estimado": _redondear(fila["snr_db"], 1),
        "clase": fila["clase"],
        "confianza": _redondear(fila["confianza"], 3),
        # Solo existe en las tablas del desafío (desafio/lector.py).
        **({"con_umbral": fila["con_umbral"]} if "con_umbral" in fila else {}),
        "motivo": motivo(fila),
    }


def filtrar(tabla, clase=None, conf_min=None, snr_min=None, snr_max=None):
    """Filas que cumplen TODOS los filtros dados. None = sin ese filtro.

    Ojo: snr_min/snr_max usan el SNR ESTIMADO, que es None en las filas
    sin señal; esas quedan fuera en cuanto se pide un filtro de SNR.
    """
    salida = []
    for f in tabla:
        if clase is not None and f["clase"] != clase:
            continue
        if conf_min is not None and (f["confianza"] is None or f["confianza"] < conf_min):
            continue
        if snr_min is not None and (f["snr_db"] is None or f["snr_db"] < snr_min):
            continue
        if snr_max is not None and (f["snr_db"] is None or f["snr_db"] > snr_max):
            continue
        salida.append(f)
    return salida


def resumen(tabla, clase=None, conf_min=None, snr_min=None, snr_max=None, max_indices=20):
    """Conteos sobre las filas que pasan los filtros, y algunos índices de ejemplo."""
    filas = filtrar(tabla, clase, conf_min, snr_min, snr_max)
    snrs = [f["snr_db"] for f in filas if f["snr_db"] is not None]
    confs = [f["confianza"] for f in filas if f["confianza"] is not None]
    return {
        "total_que_cumplen": len(filas),
        "de_un_total_de": len(tabla),
        "por_clase": dict(Counter(f["clase"] for f in filas).most_common()),
        "por_motivo": dict(Counter(motivo(f) for f in filas).most_common()),
        "snr_estimado_mediana_db": _redondear(float(np.median(snrs)), 1) if snrs else None,
        "confianza_mediana": _redondear(float(np.median(confs)), 3) if confs else None,
        "indices_ejemplo": [f["indice"] for f in filas[:max_indices]],
    }


if __name__ == "__main__":
    from chat.herramientas import tabla_de, RAIZ

    tabla = tabla_de(RAIZ / "data" / "test")
    print("A)", analizar_senal(tabla, 0))
    print("B)", analizar_senal(tabla, 99999))
    print("C)", resumen(tabla))
    print("D)", resumen(tabla, clase="16QAM", conf_min=0.8))
