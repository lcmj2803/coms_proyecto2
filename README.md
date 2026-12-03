# RadioML: monitoreo y clasificación de señales digitales

Proyecto 2 de Comunicaciones II. El sistema recibe una observación I/Q de 1024 muestras y responde cuatro preguntas en cadena:

1. ¿Hay señal o solo ruido? (detector de energía)
2. ¿Con qué SNR? (estimador espectral a partir del estadístico del detector)
3. ¿Qué modulación? (BPSK, QPSK, 8PSK, 16QAM, 64QAM o 16APSK; CNN 2D con veto de una CNN 1D)
4. ¿Con cuánta confianza? (probabilidad del softmax entre las 6 modulaciones, con temperatura y umbral de «desconocida» fijados en val: `src/calibracion.py`)

> **Ojo con el nombre:** "RadioML" es también el nombre de los datasets públicos de DeepSig. Este proyecto **genera su propio dataset** (`src/dataset.py`).

- Página del proyecto: <https://lcmj2803.github.io/coms_proyecto2/>
- Documentación técnica: `documentacion/main.tex` (y `main.pdf`)

## Estructura

| Carpeta / archivo | Qué contiene |
|---|---|
| `src/` | La lógica: generador y canal (`generator.py`), dataset (`dataset.py`), detector (`detection.py`), cumulantes (`features.py`), redes (`models.py`), sistema completo `analizar()` (`pipeline.py`), métricas (`evaluacion.py`) |
| `notebooks/` | Verificación y experimentos, del 01 (generador) al 10 (CNN 2D). Se leen en orden |
| `desafio/` | Lector de archivos desconocidos y el notebook del desafío; `data/ciego/` trae un set ciego de práctica de 25 señales y `data/respuestas_ciego.csv` sus respuestas |
| `chat/` | Chat que responde preguntas sobre los resultados del desafío (usa la API de Anthropic) |
| `jetson/` | Inferencia en la Jetson Nano (Python 3.6, PyTorch 1.10) con los pesos exportados a `.npz` |
| `models/` | Redes entrenadas. **El sistema elegido usa `v1_-10dB/`** (entrenadas desde −10 dB): `cnn2d.pt` elige la modulación y `cnn.pt` (CNN 1D) decide si es ruido. Los `.pt` de la raíz son la v2 (entrenadas desde 0 dB), que se usaron para comparar |
| `results/` | Salidas numéricas de los experimentos (`.json`, `.npz`). `calibracion.json` guarda la temperatura T y el umbral de «desconocida» que usa el lector |
| `figs/` | Figuras de los notebooks |
| `radioml_tx.grc`, `generar_gnuradio.py` | Set de generalización hecho con GNU Radio (Exp. 6) |

## Instalación

Probado en Ubuntu con Python 3.10, sin GPU.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` usa el índice de PyTorch para CPU, para no bajar la versión con CUDA. GNU Radio no se instala con pip; solo hace falta para regenerar el set del Exp. 6.

## Uso

**Clasificar una carpeta de archivos desconocidos** (`.npy`, `.mat`, o bytes `complex64` crudos de GNU Radio: `.cfile`, `.bin`, `.dat`, `.iq`): devuelve la tabla Señal, Detectada, SNR, Modulación, Confianza y Con umbral (la modulación, o «desconocida» si la confianza queda bajo el umbral de val).

```bash
.venv/bin/python -m desafio.lector <carpeta>
.venv/bin/python -m desafio.lector desafio/data/ciego   # el set de práctica
```

**Chat sobre los resultados** (requiere la variable de entorno `ANTHROPIC_API_KEY`; la clave nunca va en el código):

```bash
export ANTHROPIC_API_KEY=...
.venv/bin/python -m chat.chat <carpeta>
.venv/bin/python -m chat.chat --sin-api    # prueba las herramientas sin gastar
```

## Reproducir

1. **Dataset:** `.venv/bin/python -m src.dataset` genera `train` y `val` en `data/` (unos 600 MB, no está en el repo). Cada conjunto usa una semilla distinta; nunca hay split aleatorio. El conjunto `test` se generó con la versión 1 del dataset y no se regenera (ver `ESN0_DB_POR_SPLIT` en `src/dataset.py`).
2. **Experimentos:** correr los notebooks de `notebooks/` en orden.
3. **CNN 2D:** `.venv/bin/python -m src.entrenar_cnn2d`.
4. **Calibración:** `.venv/bin/python -m src.calibracion` (unos 20 s) ajusta T y el umbral en la mitad A de val v1 y mide en la mitad B, test y exp6.
5. **Random Forest:** no está en el repo (39 MB); se entrena en `notebooks/04_features.ipynb`.

## Equipo

<!-- Nombres de los integrantes -->
