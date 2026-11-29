"""Entrena ModulationCNN2D con el mismo protocolo que la CNN 1D (notebook 05).

Protocolo: Adam (lr = 0.001), lotes de 64, 30 épocas, semilla 42, y se guarda
la época con MENOR pérdida de val. Correr desde la raíz del proyecto:

    .venv/bin/python -m src.entrenar_cnn2d

Salidas: models/cnn2d.pt (pesos de la mejor época) y
models/cnn2d_history.json (pérdida y exactitud por época).
"""
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import ModulationCNN2D
from src.pre_procesamiento import CLASSES, CLASS_TO_INDEX

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

MODEL_SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001
TOTAL_EPOCHS = 30

# Cada píxel guarda la FRACCIÓN de los 118 símbolos que cae en él (máx. ≈ 0.5).
# Por 100 = porcentaje de símbolos por píxel: valores de orden 1, que es
# la escala para la que está pensada la inicialización de pesos de PyTorch.
ESCALA = 100.0


def cargar_imagenes(split):
    """Devuelve imágenes (N, 1, 32, 32) en porcentaje y etiquetas (N,)."""
    carpeta = ROOT / "data" / split
    img = np.load(carpeta / "img32.npy")
    with (carpeta / "meta.csv").open(newline="", encoding="utf-8") as f:
        etiquetas = [CLASS_TO_INDEX[fila["mod"]] for fila in csv.DictReader(f)]
    if len(etiquetas) != len(img) or img.shape[1:] != (32, 32):
        raise ValueError("{}: imágenes y meta.csv no cuadran".format(split))
    # [:, None] agrega el eje de canal: (N, 32, 32) -> (N, 1, 32, 32).
    x = torch.from_numpy(img[:, None] * ESCALA)
    y = torch.tensor(etiquetas, dtype=torch.int64)
    return x, y


def una_epoca(model, loader, criterion, optimizer=None):
    """Con optimizer entrena; sin optimizer solo evalúa. Devuelve (pérdida, exactitud)."""
    entrenando = optimizer is not None
    model.train(entrenando)
    suma, aciertos, total = 0.0, 0, 0
    with torch.set_grad_enabled(entrenando):
        for x, y in loader:
            scores = model(x)
            loss = criterion(scores, y)
            if not torch.isfinite(loss).item():
                raise ValueError("La pérdida no es finita.")
            if entrenando:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            suma += loss.item() * y.size(0)
            aciertos += (scores.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return suma / total, aciertos / float(total)


def main():
    torch.manual_seed(MODEL_SEED)
    x_train, y_train = cargar_imagenes("train")
    x_val, y_val = cargar_imagenes("val")
    print("train", tuple(x_train.shape), "| val", tuple(x_val.shape), flush=True)

    train_loader = DataLoader(TensorDataset(x_train, y_train),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val),
                            batch_size=BATCH_SIZE, shuffle=False)

    model = ModulationCNN2D(num_classes=len(CLASSES))
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Parámetros entrenables:", n_param, flush=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history, best = [], None
    for epoch in range(1, TOTAL_EPOCHS + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = una_epoca(model, train_loader, criterion, optimizer)
        val_loss, val_acc = una_epoca(model, val_loader, criterion)
        record = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                  "val_loss": val_loss, "val_accuracy": val_acc,
                  "seconds": time.perf_counter() - t0}
        history.append(record)

        # Misma regla que la CNN 1D: se queda la época de menor pérdida de val.
        if best is None or val_loss < best["val_loss"]:
            best = record.copy()
            torch.save(copy.deepcopy(model).state_dict(), MODEL_DIR / "cnn2d.pt")
        with (MODEL_DIR / "cnn2d_history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print("Época {:2d} | pérdida train {:.4f} val {:.4f} | exactitud train {:.2%} "
              "val {:.2%} | {:.1f} s{}".format(
                  epoch, train_loss, val_loss, train_acc, val_acc, record["seconds"],
                  "  <- mejor" if best["epoch"] == epoch else ""), flush=True)

    print("Mejor época:", best["epoch"], "| pérdida val {:.4f} | exactitud val {:.2%}".format(
        best["val_loss"], best["val_accuracy"]))


if __name__ == "__main__":
    main()
