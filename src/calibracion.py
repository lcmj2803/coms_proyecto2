"""Calibración de la confianza del sistema elegido («2D v1 + veto 1D v1»).

Dos cosas, las dos fijadas en val v1 (data/v1_-10dB/val), nunca en test:

1) Temperature scaling (TS). La confianza que reporta analizar() es
   P(modulación | hay señal) = softmax de los 6 logits de modulación de la
   CNN 2D. TS divide esos logits por un solo número T > 0:

       p_k(T) = exp(z_k / T) / sum_j exp(z_j / T)

   T no cambia el argmax (dividir todos por el mismo T > 0 conserva el
   orden), así que la exactitud no cambia: solo cambia qué tan seguras
   suenan las probabilidades. T > 1 las aplana; T < 1 las afila.
   T se elige minimizando la NLL (-log p de la clase verdadera) en la
   mitad A de val.

2) Umbral de «desconocida». CRITERIO, ESCRITO ANTES DE VER LOS NÚMEROS:
   cada respuesta del sistema sobre una señal detectada vale
       +1 si la modulación es correcta,
       -1 si es incorrecta,
        0 si dice «desconocida».
   Se elige el umbral t (rejilla 1/6 .. 0.99, paso 0.01) que maximiza la
   suma en la mitad A de val, con las probabilidades YA calibradas. Si hay
   empate, el t más bajo (rechaza menos). Predicción teórica (regla de
   Chow): si p está calibrada, responder vale p·(+1) + (1-p)·(-1) = 2p - 1,
   que es > 0 justo cuando p > 0.5. Así que t debería salir cerca de 0.5.

Población: señales (mod != ruido) que el detector ve y que el veto 1D no
descarta. Es la misma población a la que analizar() le da una confianza
de modulación.

Mitades A y B: estratificadas por (modulación, SNR) con semilla fija.
A ajusta T y t; B solo mide. B queda limpia para el conformal de después
de la entrega (rama calibracion).

Además mide, sin ajustar nada, en test (v1) y en exp6 (canal fuerte, de
donde sale el set ciego del desafío).

Correr desde la raíz:
    .venv/bin/python -m src.calibracion

Salidas: results/calibracion.json, results/calibracion.npz,
figs/calibracion/*.png
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar

from src.detection import detectar_senal
from src.entrenar_cnn2d import ESCALA
from src.models import ModulationCNN, ModulationCNN2D
from src.pre_procesamiento import CLASSES, CLASS_TO_INDEX, normalize_iq_batch

ROOT = Path(__file__).resolve().parents[1]
MODELOS = ROOT / "models" / "v1_-10dB"
SALIDA_JSON = ROOT / "results" / "calibracion.json"
SALIDA_NPZ = ROOT / "results" / "calibracion.npz"
FIGS = ROOT / "figs" / "calibracion"

SEMILLA_MITADES = 20261203
N_BINS_ECE = 15
I_RUIDO = CLASSES.index("ruido")
I_MODS = [i for i in range(len(CLASSES)) if i != I_RUIDO]
REJILLA_UMBRAL = np.round(np.arange(0.17, 1.00, 0.01), 2)

CONJUNTOS = {
    "val_v1": ROOT / "data" / "v1_-10dB" / "val",
    "test": ROOT / "data" / "test",
    "exp6": ROOT / "data" / "exp6",
}


# ------------------------------------------------------------ redes
def cargar(clase_red, ruta):
    red = clase_red(num_classes=len(CLASSES))
    red.load_state_dict(torch.load(ruta, map_location="cpu", weights_only=True))
    return red.eval()


def logits_en_lotes(red, x, lote=512):
    """Corre la red sobre x (tensor) por partes y junta los logits en (N, 7)."""
    salida = []
    with torch.no_grad():
        for i in range(0, len(x), lote):
            salida.append(red(x[i:i + lote]))
    return torch.cat(salida).numpy().astype(np.float64)


def correr_sistema(carpeta, cnn2d, veto):
    """Para cada observación: detectada, veto dice ruido, y los 6 logits de modulación.

    Las imágenes de la CNN 2D vienen precalculadas en img32.npy (misma
    función imagen_constelacion que usa analizar(); se comprueba en main()).
    """
    X = np.load(carpeta / "X.npy")
    img = np.load(carpeta / "img32.npy")
    meta = pd.read_csv(carpeta / "meta.csv")

    detectada = np.array([bool(detectar_senal(o[0] + 1j * o[1])) for o in X])
    z_veto = logits_en_lotes(veto, torch.from_numpy(normalize_iq_batch(X)))
    vetada = z_veto.argmax(axis=1) == I_RUIDO
    z2d = logits_en_lotes(cnn2d, torch.from_numpy(img[:, None] * ESCALA))
    return meta, detectada, vetada, z2d[:, I_MODS]


# ------------------------------------------------------------ calibración
def softmax_t(z, T):
    """softmax(z / T) por fila, restando el máximo para que exp no desborde."""
    a = z / T
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


def nll(z, y, T):
    """Promedio de -log p(clase verdadera)."""
    p = softmax_t(z, T)
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))


def ajustar_T(z, y):
    """T que minimiza la NLL. Se busca log T para que T quede siempre > 0."""
    r = minimize_scalar(lambda lt: nll(z, y, np.exp(lt)), bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


def ece(conf, acierto, n_bins=N_BINS_ECE):
    """Expected Calibration Error: promedio ponderado de |exactitud - confianza| por bin."""
    bordes = np.linspace(0, 1, n_bins + 1)
    total, filas = 0.0, []
    for lo, hi in zip(bordes[:-1], bordes[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        acc, cm = acierto[m].mean(), conf[m].mean()
        total += m.mean() * abs(acc - cm)
        filas.append((float(cm), float(acc), int(m.sum())))
    return float(total), filas


def utilidad(conf, acierto, t):
    """+1 por acierto aceptado, -1 por error aceptado, 0 por «desconocida»."""
    acepta = conf >= t
    return int(acierto[acepta].sum() - (~acierto[acepta]).sum())


def elegir_umbral(conf, acierto):
    puntos = [utilidad(conf, acierto, t) for t in REJILLA_UMBRAL]
    k = int(np.argmax(puntos))  # argmax devuelve el primero: el t más bajo si hay empate
    return float(REJILLA_UMBRAL[k]), puntos


def mitades(meta, semilla=SEMILLA_MITADES):
    """Máscara de la mitad A, estratificada por (mod, SNR). El resto es B."""
    rng = np.random.default_rng(semilla)
    en_a = np.zeros(len(meta), dtype=bool)
    for _, idx in meta.groupby(["mod", meta["snr_db"].fillna(-99)]).indices.items():
        idx = rng.permutation(idx)
        en_a[idx[: len(idx) // 2]] = True
    return en_a


# ------------------------------------------------------------ resumen
def resumen(z, y, snr, T, t):
    """Métricas antes/después de TS y el efecto del umbral, en una población."""
    acierto = z.argmax(axis=1) == y
    out = {"n": int(len(y)), "exactitud": float(acierto.mean())}
    for nombre, temp in [("crudo", 1.0), ("ts", T)]:
        conf = softmax_t(z, temp).max(axis=1)
        e, _ = ece(conf, acierto)
        out[nombre] = {
            "nll": nll(z, y, temp),
            "ece": e,
            "confianza_media": float(conf.mean()),
            "confianza_media_en_errores": float(conf[~acierto].mean()) if (~acierto).any() else None,
        }
    conf = softmax_t(z, T).max(axis=1)
    rech = conf < t
    out["umbral"] = {
        "t": t,
        "rechazadas": float(rech.mean()),
        "errores_a_desconocida": int((rech & ~acierto).sum()),
        "errores_totales": int((~acierto).sum()),
        "aciertos_perdidos": int((rech & acierto).sum()),
        "aciertos_totales": int(acierto.sum()),
        "exactitud_aceptadas": float(acierto[~rech].mean()) if (~rech).any() else None,
        "utilidad_sin_umbral": utilidad(conf, acierto, 0.0),
        "utilidad_con_umbral": utilidad(conf, acierto, t),
    }
    for banda, m in [("<0dB", snr < 0), (">=0dB", snr >= 0)]:
        if m.sum():
            out["umbral"][banda] = {
                "n": int(m.sum()),
                "exactitud": float(acierto[m].mean()),
                "rechazadas": float(rech[m].mean()),
                "exactitud_aceptadas": float(acierto[m & ~rech].mean()) if (m & ~rech).any() else None,
            }
    return out


def figura_fiabilidad(z, y, T, titulo, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    acierto = z.argmax(axis=1) == y
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="calibración perfecta")
    for nombre, temp, estilo in [("softmax crudo", 1.0, "o-"), ("con TS (T = {:.2f})".format(T), T, "s-")]:
        conf = softmax_t(z, temp).max(axis=1)
        e, filas = ece(conf, acierto)
        cm, acc, _ = zip(*filas)
        ax.plot(cm, acc, estilo, ms=4, label="{}: ECE = {:.3f}".format(nombre, e))
    ax.set_xlabel("confianza (máx. de las 6 probabilidades)")
    ax.set_ylabel("exactitud observada en el bin")
    ax.set_xlim(1 / 6, 1)
    ax.set_ylim(0, 1)
    ax.set_title(titulo)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_umbral(puntos, t, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(REJILLA_UMBRAL, puntos, "-")
    ax.axvline(t, color="C1", ls="--", label="t elegido = {:.2f}".format(t))
    ax.axvline(0.5, color="k", ls=":", lw=1, label="Chow: 0.5")
    ax.set_xlabel("umbral t sobre la confianza calibrada")
    ax.set_ylabel("aciertos - errores aceptados")
    ax.set_title("Mitad A de val v1")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------ main
def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    cnn2d = cargar(ModulationCNN2D, MODELOS / "cnn2d.pt")
    veto = cargar(ModulationCNN, MODELOS / "cnn.pt")

    # Control: img32.npy coincide con lo que analizar() arma en vivo.
    from src.constelacion import imagen_constelacion
    Xv = np.load(CONJUNTOS["val_v1"] / "X.npy", mmap_mode="r")
    imgv = np.load(CONJUNTOS["val_v1"] / "img32.npy", mmap_mode="r")
    for i in (0, 5000, 11000):
        assert np.allclose(imagen_constelacion(np.asarray(Xv[i])), imgv[i], atol=1e-6), i

    datos = {}
    for nombre, carpeta in CONJUNTOS.items():
        meta, det, vet, z6 = correr_sistema(carpeta, cnn2d, veto)
        es_senal = (meta["mod"] != "ruido").to_numpy()
        poblacion = es_senal & det & ~vet
        y = np.array([I_MODS.index(CLASS_TO_INDEX[m]) if m != "ruido" else -1 for m in meta["mod"]])
        datos[nombre] = dict(meta=meta, det=det, vet=vet, z6=z6, y=y, pob=poblacion,
                             falsa_alarma=~es_senal & det & ~vet)
        print("{}: {} obs, {} en la población (señal, detectada, no vetada)".format(
            nombre, len(meta), int(poblacion.sum())), flush=True)

    # ---- ajuste en la mitad A de val v1
    v = datos["val_v1"]
    en_a = mitades(v["meta"])
    A, B = v["pob"] & en_a, v["pob"] & ~en_a
    T = ajustar_T(v["z6"][A], v["y"][A])
    conf_a = softmax_t(v["z6"][A], T).max(axis=1)
    acierto_a = v["z6"][A].argmax(axis=1) == v["y"][A]
    t, puntos = elegir_umbral(conf_a, acierto_a)
    print("T = {:.3f} | umbral = {:.2f}".format(T, t), flush=True)

    # ---- medir
    snr = lambda d: d["meta"]["snr_db"].to_numpy()
    informe = {
        "sistema": "2D v1 + veto 1D v1 (models/v1_-10dB)",
        "fecha": "2026-12-03",
        "temperatura": T,
        "umbral_desconocida": t,
        "criterio_umbral": "max sum(+1 acierto aceptado, -1 error aceptado, 0 desconocida) "
                           "en la mitad A de val v1, con probabilidades calibradas; empate -> t más bajo",
        "poblacion": "señales detectadas y no vetadas; confianza = P(modulación | hay señal) entre 6",
        "mitades": {"semilla": SEMILLA_MITADES, "estratos": "(mod, snr_db)",
                    "n_A": int(A.sum()), "n_B": int(B.sum())},
        "val_v1_A": resumen(v["z6"][A], v["y"][A], snr(v)[A], T, t),
        "val_v1_B": resumen(v["z6"][B], v["y"][B], snr(v)[B], T, t),
    }
    for nombre in ("test", "exp6"):
        d = datos[nombre]
        p = d["pob"]
        informe[nombre] = resumen(d["z6"][p], d["y"][p], snr(d)[p], T, t)

    # Falsas alarmas (ruido que pasó detector y veto): ¿cuántas quedan como «desconocida»?
    informe["falsas_alarmas"] = {}
    for nombre, d in datos.items():
        fa = d["falsa_alarma"]
        conf = softmax_t(d["z6"][fa], T).max(axis=1) if fa.any() else np.array([])
        informe["falsas_alarmas"][nombre] = {
            "ruido_total": int((d["meta"]["mod"] == "ruido").sum()),
            "sale_como_modulacion": int(fa.sum()),
            "con_umbral_sale_desconocida": int((conf < t).sum()),
        }

    with SALIDA_JSON.open("w", encoding="utf-8") as f:
        json.dump(informe, f, indent=2, ensure_ascii=False)
    np.savez_compressed(SALIDA_NPZ, en_a=en_a,
                        **{f"{n}/z6": d["z6"] for n, d in datos.items()},
                        **{f"{n}/y": d["y"] for n, d in datos.items()},
                        **{f"{n}/pob": d["pob"] for n, d in datos.items()})

    figura_fiabilidad(v["z6"][B], v["y"][B], T, "Val v1, mitad B (no se usó para ajustar)",
                      FIGS / "fiabilidad_val_B.png")
    d = datos["exp6"]
    figura_fiabilidad(d["z6"][d["pob"]], d["y"][d["pob"]], T, "Exp6 (canal fuerte), sin reajustar",
                      FIGS / "fiabilidad_exp6.png")
    figura_umbral(puntos, t, FIGS / "umbral_val_A.png")
    print(json.dumps(informe, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
