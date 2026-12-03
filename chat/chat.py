"""Paso 3.3 del chat del desafío: el harness.

Un *harness* es el bucle que conecta al modelo con tus funciones:

    1. mandas la pregunta + la lista de herramientas (nombre, descripción, esquema)
    2. el modelo contesta texto, o pide una herramienta (bloque tool_use)
    3. si pidió una: la corres TÚ en Python y le devuelves el resultado (tool_result)
    4. vuelves a 1 con toda la conversación, hasta que conteste sin pedir nada

Claude nunca ve las muestras I/Q ni corre las redes: solo lee lo que
devuelven estas funciones sobre la tabla que el sistema «2D v1 + veto 1D v1»
llenó una vez al arrancar.

Uso, desde la raíz del repo:
    .venv/bin/python -m chat.chat                       # desafio/data/ciego, con API
    .venv/bin/python -m chat.chat <carpeta>             # otra carpeta (la del profesor)
    .venv/bin/python -m chat.chat --sin-api             # prueba las herramientas, gratis
"""

import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from chat.consultas import analizar_senal, resumen
from chat.herramientas import tabla_desafio
from src.pre_procesamiento import CLASSES

MODELO = "claude-opus-5-5"
PRECIO_ENTRADA, PRECIO_SALIDA = 4.00, 20.00  # US$ por millón de tokens (Opus 5.5)
MAX_VUELTAS = 8  # tope de herramientas por pregunta: si se pasa, algo anda mal

INSTRUCCIONES = """Eres el asistente del proyecto RadioML (Comunicaciones II). Respondes preguntas \
sobre un conjunto de señales de radio desconocidas, un archivo por señal.

Cómo se obtuvo la tabla que consultas: a cada archivo se le corrió un sistema fijo: \
detector de energía -> estimador espectral de SNR -> CNN 1D (decide si es ruido) -> CNN 2D \
sobre la constelación (elige entre BPSK, QPSK, 8PSK, 16QAM, 64QAM, 16APSK).

Reglas:
- Todo dato sale de las herramientas. No inventes archivos, números ni modulaciones.
- No tienes las etiquetas verdaderas. Si te preguntan si una predicción es correcta, o la \
exactitud del sistema en estos archivos, di que no se puede saber sin etiquetas; puedes dar la \
confianza y lo que se midió en validación solo si está en una herramienta.
- "No detectada" no es lo mismo que "ruido": usa el campo motivo para distinguir los casos.
- La SNR es estimada por el sistema (es la de esa ventana de 1024 muestras), no la que \
alguien configuró al generar la señal.
- La confianza es P(modulación | hay señal) entre 6 modulaciones: nunca baja de 1/6. Una \
confianza baja (menos de ~0.6) significa que la red duda. Si una fila trae con_umbral = "desconocida", la confianza quedó bajo el umbral fijado en validación (0.51): dilo así, y da la modulación solo como la mejor apuesta de la red.
- Si un archivo trae aviso de formato, menciónalo.
- ver_constelacion te muestra la imagen que entró a la CNN 2D. Al usarla, describe lo que ves \
en el panel 2 (símbolos corregidos): si forman la constelación de la modulación predicha, la \
de otra, o ninguna reconocible. Lo que ves es evidencia visual, no una etiqueta verdadera.
- Responde en español, corto y directo. Cita los archivos por su nombre."""

HERRAMIENTAS = [
    {
        "name": "analizar_senal",
        "description": "Resultado del sistema para UN archivo: si se detectó señal, SNR estimada, "
                       "modulación, confianza, motivo y aviso de formato. Úsala cuando pregunten "
                       "por un archivo concreto.",
        "input_schema": {
            "type": "object",
            "properties": {
                "archivo": {"type": "string",
                            "description": "Nombre del archivo, ej. 'senal_07.npy'."},
            },
            "required": ["archivo"],
            "additionalProperties": False,
        },
    },
    {
        "name": "resumen",
        "description": "Conteos sobre los archivos que cumplen TODOS los filtros dados (sin "
                       "filtros = todo el conjunto): cuántos por modulación y por motivo, "
                       "medianas de SNR y confianza, y nombres de ejemplo. Los filtros de SNR "
                       "usan la SNR estimada y dejan fuera los archivos sin señal.",
        "input_schema": {
            "type": "object",
            "properties": {
                "clase": {"type": "string", "enum": list(CLASSES),
                          "description": "Solo archivos clasificados con esta clase."},
                "conf_min": {"type": "number", "description": "Confianza mínima (0 a 1)."},
                "snr_min": {"type": "number", "description": "SNR estimada mínima, en dB."},
                "snr_max": {"type": "number", "description": "SNR estimada máxima, en dB."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ver_constelacion",
        "description": "Imagen de lo que vio la CNN 2D en UN archivo, en tres paneles: 1) IQ "
                       "crudo, 2) los ~118 símbolos corregidos (fase y CFO), 3) la imagen 32x32 "
                       "que entra a la red. Úsala cuando pregunten por qué la red eligió una "
                       "modulación, o para ver si la constelación se reconoce.",
        "input_schema": {
            "type": "object",
            "properties": {
                "archivo": {"type": "string",
                            "description": "Nombre del archivo, ej. 'senal_03.npy'."},
            },
            "required": ["archivo"],
            "additionalProperties": False,
        },
    },
    {
        "name": "avisos_de_formato",
        "description": "Lista de archivos que no venían con la forma esperada (2, 1024) y qué "
                       "se hizo con cada uno.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


# ------------------------------------------------ las herramientas, en Python
def ver_constelacion(fila, carpeta):
    """Contenido del tool_result: un bloque de texto + un bloque de imagen (PNG en base64)."""
    import base64
    import subprocess
    from chat.vista import figura_cnn2d
    from desafio.lector import a_observacion, leer

    obs, aviso = a_observacion(leer(Path(carpeta) / fila["archivo"]))
    if obs is None:
        return json.dumps({"error": "no se puede dibujar: " + aviso}, ensure_ascii=False), True
    conf = "—" if fila["confianza"] is None else "{:.2f}".format(fila["confianza"])
    titulo = "{} · el sistema dijo {} (confianza {})".format(fila["archivo"], fila["clase"], conf)
    ruta = RAIZ / "desafio" / "resultados" / ("chat_" + Path(fila["archivo"]).stem + ".png")
    png = figura_cnn2d(obs, titulo, ruta)
    # Que tú también la veas: xdg-open la abre en el visor sin detener el chat.
    subprocess.Popen(["xdg-open", str(ruta)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("    figura:", ruta)
    return [
        {"type": "text", "text": titulo},
        # base64 convierte los bytes del PNG en texto, que es como viajan en el JSON de la API.
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": base64.b64encode(png).decode("ascii")}},
    ], False


def ejecutar(nombre, entrada, tabla, carpeta):
    """Corre la herramienta que pidió el modelo. Devuelve (contenido, es_error).

    El contenido es texto JSON, o una lista de bloques (texto + imagen) para ver_constelacion.
    """
    por_nombre = {f["archivo"]: f for f in tabla}
    if nombre == "ver_constelacion":
        fila = por_nombre.get(entrada.get("archivo"))
        if fila is None:
            return json.dumps({"error": "no existe ese archivo", "archivos": sorted(por_nombre)}), True
        return ver_constelacion(fila, carpeta)
    if nombre == "analizar_senal":
        fila = por_nombre.get(entrada.get("archivo"))
        if fila is None:
            return json.dumps({"error": "no existe ese archivo", "archivos": sorted(por_nombre)}), True
        r = analizar_senal(tabla, fila["indice"])
        r.pop("indice")
        r.update(archivo=fila["archivo"], aviso=fila["aviso"] or "ninguno")
        return json.dumps(r, ensure_ascii=False), False
    if nombre == "resumen":
        r = resumen(tabla, **{k: entrada[k] for k in ("clase", "conf_min", "snr_min", "snr_max")
                              if k in entrada})
        # Los índices no le dicen nada al modelo; los nombres de archivo sí.
        r["archivos_ejemplo"] = [tabla[i]["archivo"] for i in r.pop("indices_ejemplo")]
        return json.dumps(r, ensure_ascii=False), False
    if nombre == "avisos_de_formato":
        r = [{"archivo": f["archivo"], "formato": f["formato"], "aviso": f["aviso"]}
             for f in tabla if f["aviso"]]
        return json.dumps(r or "ningún archivo trajo aviso", ensure_ascii=False), False
    return json.dumps({"error": "herramienta desconocida: " + nombre}), True


# ------------------------------------------------------------ el bucle
def preguntar(cliente, mensajes, tabla, carpeta):
    """Una pregunta del usuario (ya agregada a mensajes) hasta la respuesta final.

    Devuelve (texto final, tokens de entrada, tokens de salida) sumando todas
    las llamadas: cada vuelta reenvía TODA la conversación, por eso la
    entrada crece con cada herramienta.
    """
    entrada = salida = 0
    for vuelta in range(MAX_VUELTAS):
        respuesta = cliente.beta.messages.create(
            model=MODELO,
            max_tokens=16000,
            system=INSTRUCCIONES,
            tools=HERRAMIENTAS,
            messages=mensajes,
            output_config={"effort": "medium"},
            # Si un filtro de seguridad rechaza por error, la API reintenta sola con otro modelo.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        entrada += respuesta.usage.input_tokens
        salida += respuesta.usage.output_tokens

        # La respuesta completa (también los bloques de pensamiento) vuelve a la
        # conversación tal cual: el modelo la necesita para seguir el hilo.
        mensajes.append({"role": "assistant", "content": respuesta.content})

        if respuesta.stop_reason == "refusal":
            return "[el modelo rechazó la solicitud]", entrada, salida
        if respuesta.stop_reason == "max_tokens":
            return "[la respuesta se cortó por max_tokens]", entrada, salida
        if respuesta.stop_reason != "tool_use":  # end_turn: terminó de hablar
            texto = "".join(b.text for b in respuesta.content if b.type == "text")
            return texto, entrada, salida

        # Pidió una o varias herramientas: se corren todas y los resultados
        # vuelven JUNTOS en un solo mensaje "user".
        resultados = []
        for b in respuesta.content:
            if b.type == "tool_use":
                texto, es_error = ejecutar(b.name, b.input, tabla, carpeta)
                print(f"  · {b.name}({json.dumps(b.input, ensure_ascii=False)})")
                resultados.append({"type": "tool_result", "tool_use_id": b.id,
                                   "content": texto, "is_error": es_error})
        mensajes.append({"role": "user", "content": resultados})

    return "[se alcanzó el tope de herramientas por pregunta]", entrada, salida


def costo(entrada, salida):
    return (entrada * PRECIO_ENTRADA + salida * PRECIO_SALIDA) / 1e6


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    carpeta = Path(args[0]) if args else RAIZ / "desafio" / "data" / "ciego"
    tabla = tabla_desafio(carpeta)
    print(f"Tabla lista: {len(tabla)} archivos de {carpeta}")

    if "--sin-api" in sys.argv:  # prueba las herramientas sin gastar crédito
        for nombre, entrada in [("analizar_senal", {"archivo": tabla[0]["archivo"]}),
                                ("analizar_senal", {"archivo": "no_existe.npy"}),
                                ("resumen", {}),
                                ("resumen", {"clase": "BPSK", "conf_min": 0.8}),
                                ("avisos_de_formato", {}),
                                ("ver_constelacion", {"archivo": "senal_03.npy"})]:
            texto, es_error = ejecutar(nombre, entrada, tabla, carpeta)
            if isinstance(texto, list):  # texto + imagen: no se imprime el base64 entero
                texto = f"{texto[0]['text']} + imagen PNG ({len(texto[1]['source']['data'])} caracteres base64)"
            print(f"\n{nombre}({entrada}) error={es_error}\n  {texto[:400]}")
        return

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Falta ANTHROPIC_API_KEY (ver chat/prueba_conexion.py).")
    import anthropic
    cliente = anthropic.Anthropic()

    mensajes, total = [], 0.0
    print("Escribe tu pregunta ('salir' para terminar).")
    while True:
        try:
            pregunta = input("\ntú> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if pregunta.lower() in {"salir", "exit", "q"}:
            break
        if not pregunta:
            continue
        mensajes.append({"role": "user", "content": pregunta})
        try:
            texto, e, s = preguntar(cliente, mensajes, tabla, carpeta)
        except anthropic.APIError as err:
            mensajes.pop()  # la pregunta no se contestó: que no quede colgada
            print(f"[error de la API: {err}]")
            continue
        total += costo(e, s)
        print(f"\nclaude> {texto}")
        print(f"  [{e} tokens entrada, {s} salida · US$ {costo(e, s):.4f} · sesión US$ {total:.4f}]")


if __name__ == "__main__":
    main()
