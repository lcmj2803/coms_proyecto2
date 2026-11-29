"""Inferencia de las CNN 1D y 2D en la Jetson Nano.

Pensado para Python 3.6, NumPy 1.19 y PyTorch 1.10 (sin f-strings con "=",
sin walrus, sin weights_only).

Uso, desde la carpeta radioml_jetson/:
    python3 jetson/inferencia_jetson.py

Qué hace:
1. Arma las dos redes y les carga los pesos desde .npz.
2. Predice el lote de test en CPU (y en GPU si hay CUDA) y cuenta cuántas
   predicciones coinciden con las del PC. Lo esperado: todas.
3. Mide el tiempo por observación: una a una y por lote de 256.
4. Guarda todo en jetson/resultados_jetson.json.
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src.constelacion import imagen_constelacion  # noqa: E402
from src.models import ModulationCNN, ModulationCNN2D  # noqa: E402
from src.pre_procesamiento import normalize_iq_batch  # noqa: E402

CARPETA = RAIZ / "jetson"
ESCALA = 100.0      # igual que src/entrenar_cnn2d.py (preparar_paquete lo comprueba)
N_UNA = 105         # 5 de calentamiento + 100 medidas
N_LOTE = 256
REPS_LOTE = 20


def cargar_red(clase, archivo):
    """Arma la red vacía y le pone los pesos guardados en el .npz."""
    red = clase(num_classes=7)
    pesos = np.load(str(CARPETA / archivo), allow_pickle=False)
    # torch.from_numpy comparte memoria con el arreglo; load_state_dict copia.
    red.load_state_dict({k: torch.from_numpy(pesos[k]) for k in pesos.files})
    red.eval()
    return red


def entrada_1d(iq):
    return torch.from_numpy(normalize_iq_batch(iq))


def entrada_2d(iq):
    imgs = np.stack([imagen_constelacion(o) for o in iq]) * ESCALA
    return torch.from_numpy(imgs.astype(np.float32))[:, None]


def sincronizar(dispositivo):
    # La GPU trabaja en paralelo con Python: sin esperar, el reloj
    # mediría solo el tiempo de encargar el trabajo, no el de hacerlo.
    if dispositivo == "cuda":
        torch.cuda.synchronize()


def predecir(red, x, dispositivo, lote=512):
    salidas = []
    with torch.no_grad():
        for i in range(0, len(x), lote):
            salidas.append(red(x[i:i + lote].to(dispositivo)).argmax(dim=1).cpu())
    return torch.cat(salidas).numpy()


def resumen_ms(segundos):
    ms = np.asarray(segundos) * 1000.0
    return {"n": int(ms.size), "media_ms": float(ms.mean()),
            "mediana_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95))}


def cronometrar(red, iq, entrada, dispositivo):
    """Una a una (armar entrada + red, y cada parte) y por lote de 256."""
    t_ent, t_red, t_tot = [], [], []
    with torch.no_grad():
        for k in range(N_UNA):
            obs = iq[k:k + 1]
            t0 = time.perf_counter()
            x = entrada(obs).to(dispositivo)
            sincronizar(dispositivo)
            t1 = time.perf_counter()
            red(x).argmax(dim=1).cpu()
            sincronizar(dispositivo)
            t2 = time.perf_counter()
            if k < 5:
                continue
            t_ent.append(t1 - t0)
            t_red.append(t2 - t1)
            t_tot.append(t2 - t0)

        bloque = iq[:N_LOTE]
        t_lote = []
        for k in range(REPS_LOTE + 2):
            t0 = time.perf_counter()
            red(entrada(bloque).to(dispositivo)).argmax(dim=1).cpu()
            sincronizar(dispositivo)
            if k >= 2:
                t_lote.append((time.perf_counter() - t0) / N_LOTE)
    return {"una a una": resumen_ms(t_tot),
            "una a una, solo entrada": resumen_ms(t_ent),
            "una a una, solo red": resumen_ms(t_red),
            "por lote": resumen_ms(t_lote)}


def main():
    torch.set_num_threads(1)
    datos = np.load(str(CARPETA / "lote_jetson.npz"), allow_pickle=False)
    iq = datos["iq"]
    clases = datos["classes"]

    info = {
        "maquina": platform.machine(),
        "plataforma": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "torch_threads": torch.get_num_threads(),
        "n_observaciones": int(len(iq)),
    }
    print(json.dumps(info, indent=2))

    dispositivos = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    redes = {
        "cnn1d": (ModulationCNN, "pesos_cnn1d.npz", entrada_1d, "pred_pc_cnn1d"),
        "cnn2d": (ModulationCNN2D, "pesos_cnn2d.npz", entrada_2d, "pred_pc_cnn2d"),
    }

    resultados = {"info": info, "coincidencias": {}, "exactitud": {}, "tiempos": {}}
    for nombre, (clase, archivo, entrada, clave_pc) in redes.items():
        red_cpu = cargar_red(clase, archivo)
        print("\n{} armada: {} parámetros".format(
            nombre, sum(p.numel() for p in red_cpu.parameters())))
        t0 = time.perf_counter()
        x = entrada(iq)
        print("  entradas armadas en {:.1f} s".format(time.perf_counter() - t0))

        for disp in dispositivos:
            red = red_cpu.to(disp)
            pred = clases[predecir(red, x, disp)]
            iguales = int(np.sum(pred == datos[clave_pc]))
            clave = "{} {}".format(nombre, disp)
            resultados["coincidencias"][clave] = "{} de {}".format(iguales, len(pred))
            resultados["exactitud"][clave] = float(np.mean(pred == datos["y_true"]))
            print("  {}: coinciden con el PC {} de {} | exactitud del lote {:.2%}".format(
                disp, iguales, len(pred), resultados["exactitud"][clave]))

            resultados["tiempos"][clave] = cronometrar(red, iq, entrada, disp)
            for modo, r in resultados["tiempos"][clave].items():
                print("    {:26s} media {:8.3f} ms  mediana {:8.3f}  p95 {:8.3f}".format(
                    modo, r["media_ms"], r["mediana_ms"], r["p95_ms"]))
            red_cpu = red.to("cpu")

    salida = CARPETA / "resultados_jetson.json"
    with open(str(salida), "w") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print("\nListo: {}".format(salida))


if __name__ == "__main__":
    main()
