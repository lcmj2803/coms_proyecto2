"""Paso 3.1: una sola llamada a Claude, sin herramientas.

Solo comprueba tres cosas: que el SDK está instalado, que la clave
funciona y cuántos tokens (y centavos) cuesta una respuesta corta.

Uso, desde la raíz del repo:
    .venv/bin/python -m chat.prueba_conexion
"""

import os
import sys

import anthropic

MODELO = "claude-opus-5-5"
# Precio de Opus 5.5 en dólares por millón de tokens (entrada, salida).
PRECIO_ENTRADA = 4.00
PRECIO_SALIDA = 20.00


def main():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Falta ANTHROPIC_API_KEY. Configúrala con: export ANTHROPIC_API_KEY=...")

    # Anthropic() lee la clave de la variable de entorno; nunca va en el código.
    cliente = anthropic.Anthropic()

    try:
        respuesta = cliente.beta.messages.create(
            model=MODELO,
            max_tokens=1024,
            # effort "low": para una respuesta corta no hace falta pensar mucho.
            output_config={"effort": "low"},
            # Si un filtro de seguridad rechaza por error, la API reintenta
            # con el modelo de respaldo que ella misma define.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{
                "role": "user",
                "content": "Saluda en una frase y di qué modelo eres.",
            }],
        )
    except anthropic.AuthenticationError:
        sys.exit("La clave no es válida (error 401). Revisa ANTHROPIC_API_KEY.")
    except anthropic.APIConnectionError:
        sys.exit("No se pudo conectar con la API. ¿Hay internet?")

    # stop_reason dice por qué terminó: "end_turn" = terminó normal;
    # "refusal" = se negó a responder (hay que revisarlo antes de leer el texto).
    print("stop_reason:", respuesta.stop_reason)
    if respuesta.stop_reason == "refusal":
        sys.exit("El modelo rechazó la solicitud.")

    # content es una lista de bloques; puede traer bloques de "pensamiento"
    # además del texto. Solo imprimimos los de tipo "text".
    for bloque in respuesta.content:
        if bloque.type == "text":
            print("Respuesta:", bloque.text)

    uso = respuesta.usage
    costo = (uso.input_tokens * PRECIO_ENTRADA + uso.output_tokens * PRECIO_SALIDA) / 1e6
    print("Tokens de entrada:", uso.input_tokens)
    print("Tokens de salida: ", uso.output_tokens)
    print("Costo: US$ {:.5f}  ({:.3f} centavos)".format(costo, costo * 100))


if __name__ == "__main__":
    main()
