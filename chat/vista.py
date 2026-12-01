"""La figura de «lo que ve la CNN 2D» para un archivo, como PNG.

La usa la herramienta ver_constelacion de chat/chat.py: el PNG se guarda en
desafio/resultados/ y sus bytes se le mandan a Claude como imagen.
Las tres etapas son las de entrada_red() (src/pipeline.py):
    IQ crudo -> simbolos_corregidos() -> imagen_constelacion() (lo que entra a la red)
"""

import io

import matplotlib
matplotlib.use("Agg")  # sin ventana: solo dibuja en memoria / archivo
import matplotlib.pyplot as plt

from src.constelacion import RANGO_IMAGEN, imagen_constelacion, simbolos_corregidos


def figura_cnn2d(obs, titulo, ruta):
    """obs (2, 1024) -> guarda el PNG en ruta y devuelve sus bytes."""
    s = simbolos_corregidos(obs)
    img = imagen_constelacion(obs)

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(9, 3.4), dpi=100)
    a1.plot(obs[0], obs[1], ".", ms=1.5, alpha=.5, color="0.35")
    a1.set_title("1. IQ crudo (1024 muestras)", fontsize=9)
    a2.plot(s.real, s.imag, ".", ms=5, color="#2a6db0")
    a2.set_xlim(-RANGO_IMAGEN, RANGO_IMAGEN); a2.set_ylim(-RANGO_IMAGEN, RANGO_IMAGEN)
    a2.set_title(f"2. símbolos corregidos ({s.size})", fontsize=9)
    a3.imshow(img, origin="lower", cmap="Blues",
              extent=[-RANGO_IMAGEN, RANGO_IMAGEN, -RANGO_IMAGEN, RANGO_IMAGEN])
    a3.set_title("3. imagen 32×32 (entra a la CNN 2D)", fontsize=9)
    for a in (a1, a2, a3):
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.axhline(0, color="0.85", lw=.6, zorder=0); a.axvline(0, color="0.85", lw=.6, zorder=0)
    fig.suptitle(titulo, fontsize=10)
    fig.tight_layout()

    buf = io.BytesIO()  # un "archivo" en memoria: savefig escribe ahí los bytes del PNG
    fig.savefig(buf, format="png")
    plt.close(fig)  # libera la figura: en un chat largo se acumularían
    datos = buf.getvalue()
    ruta.write_bytes(datos)
    return datos
