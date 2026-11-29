"""Arma radioml_jetson.tar.gz: lo mínimo para correr las CNN 1D y 2D en la Jetson.

Se corre en el PC, desde la raíz del repo:
    .venv/bin/python -m jetson.preparar_paquete

Qué hace:
1. Pasa los pesos de models/cnn.pt y models/cnn2d.pt a .npz de numpy.
   Un .pt guardado con PyTorch 2.x puede no cargar en el 1.10 de la Jetson;
   un .npz es solo arreglos con nombre y lo lee cualquier NumPy.
2. Toma 1 de cada 10 filas de test (1120: 10 por cada modulación y Es/N0,
   más 160 de ruido) con las predicciones que dio el PC.
3. Empaqueta eso con los .py que hacen falta.
"""
import tarfile
from pathlib import Path

import numpy as np
import torch

from src.entrenar_cnn2d import ESCALA
from src.pre_procesamiento import CLASSES

ROOT = Path(__file__).resolve().parent.parent
CARPETA = ROOT / "jetson"
PAQUETE = ROOT / "radioml_jetson.tar.gz"
PASO = 10

# inferencia_jetson.py no importa entrenar_cnn2d (arrastra DataLoader y
# el código de entrenamiento); copia la escala a mano. Aquí se comprueba.
assert ESCALA == 100.0

# 1. Pesos -> .npz
# state_dict es un diccionario nombre -> tensor. .numpy() da el arreglo.
#   {"classifier.bias": tensor([0.1, -0.2])} -> {"classifier.bias": array([0.1, -0.2])}
for nombre, ruta in (("cnn1d", "models/cnn.pt"), ("cnn2d", "models/cnn2d.pt")):
    pesos = torch.load(ROOT / ruta, map_location="cpu", weights_only=True)
    np.savez(CARPETA / "pesos_{}.npz".format(nombre),
             **{k: v.numpy() for k, v in pesos.items()})
    print("{}: {} tensores, {} parámetros".format(
        nombre, len(pesos), sum(v.numel() for v in pesos.values())))

# 2. Lote de test con las respuestas del PC
exp4 = np.load(ROOT / "results" / "exp4_test.npz", allow_pickle=False)
cnn2d = np.load(ROOT / "results" / "cnn2d_test.npz", allow_pickle=False)
assert np.array_equal(exp4["y_true"], cnn2d["y_true"])
assert np.array_equal(exp4["classes"], np.asarray(CLASSES))

X = np.load(ROOT / "data" / "test" / "X.npy", mmap_mode="r")
idx = np.arange(0, len(X), PASO)
np.savez(
    CARPETA / "lote_jetson.npz",
    idx=idx,
    iq=np.array(X[idx], dtype=np.float32),
    y_true=exp4["y_true"][idx],
    esn0=exp4["esn0"][idx],
    pred_pc_cnn1d=exp4["y_pred_cnn"][idx],
    pred_pc_cnn2d=cnn2d["y_pred_cnn2d"][idx],
    classes=np.asarray(CLASSES),
)
print("Lote: {} observaciones".format(len(idx)))

# 3. Empaquetar. arcname fija la ruta dentro del tar: todo cuelga de radioml_jetson/.
archivos = [
    "src/__init__.py", "src/models.py", "src/constelacion.py",
    "src/generator.py", "src/dataset.py", "src/pre_procesamiento.py",
    "jetson/__init__.py", "jetson/inferencia_jetson.py",
    "jetson/pesos_cnn1d.npz", "jetson/pesos_cnn2d.npz", "jetson/lote_jetson.npz",
]
with tarfile.open(PAQUETE, "w:gz") as tar:
    for a in archivos:
        tar.add(ROOT / a, arcname="radioml_jetson/" + a)
print("Paquete: {} ({:.1f} MB)".format(PAQUETE, PAQUETE.stat().st_size / 1e6))
