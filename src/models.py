"""Arquitectura CNN 1D para clasificar señales I/Q."""

from torch import nn


class ModulationCNN(nn.Module):
    def __init__(self, num_classes=7):
        super(ModulationCNN, self).__init__()

        self.features = nn.Sequential(
            # Entrada: (lote, 2, 1024).
            # Los dos canales son I y Q.
            nn.Conv1d(
                in_channels=2,
                out_channels=16,
                kernel_size=7,
                padding=3
            ),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            # Forma: (lote, 16, 512).
            nn.Conv1d(
                in_channels=16,
                out_channels=32,
                kernel_size=5,
                padding=2
            ),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            # Forma: (lote, 32, 256).
            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2
            ),
            nn.ReLU(),

            # Promedio temporal de cada mapa.
            # Salida: (lote, 64, 1).
            nn.AdaptiveAvgPool1d(1)
        )

        # Una puntuación por clase.
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        """Transformar un lote I/Q en puntuaciones por clase."""
        x = self.features(x)

        # Eliminar solo la última dimensión:
        # (lote, 64, 1) -> (lote, 64).
        x = x.squeeze(-1)

        # Salida: (lote, num_classes).
        logits = self.classifier(x)

        return logits
    


class ModulationCNN2D(nn.Module):
    """CNN 2D sobre la imagen de constelación de 32 x 32 (src/constelacion.py).

    A diferencia de la CNN 1D, aquí NO se promedia al final: en la
    constelación, la POSICIÓN de cada mancha en el plano I/Q es la
    información (la rejilla 4 x 4 de 16QAM frente a la 8 x 8 de 64QAM).
    Un promedio global la borraría; por eso se aplana y entra completa
    a la capa lineal.
    """

    def __init__(self, num_classes=7):
        super(ModulationCNN2D, self).__init__()

        self.features = nn.Sequential(
            # Entrada: (lote, 1, 32, 32). Un solo canal: la cuenta de símbolos.
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            # Forma: (lote, 16, 16, 16).
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            # Forma: (lote, 32, 8, 8).
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            # Forma: (lote, 64, 8, 8).
        )

        # 64 mapas x 8 x 8 posiciones = 4096 números por observación.
        self.classifier = nn.Linear(64 * 8 * 8, num_classes)

    def forward(self, x):
        """Transformar un lote de imágenes en puntuaciones por clase."""
        x = self.features(x)

        # Aplanar todo menos el lote: (lote, 64, 8, 8) -> (lote, 4096).
        x = x.flatten(start_dim=1)

        return self.classifier(x)
