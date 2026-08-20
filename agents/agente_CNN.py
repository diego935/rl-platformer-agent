import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class Agente_CNN(nn.Module):
    def __init__(self, input_dim: tuple):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)  # El número debe coincidir con out_channels
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(
            in_channels=16, out_channels=32, kernel_size=3, padding=1
        )
        self.bn2 = nn.BatchNorm2d(32)

        self.avg_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.dropout = nn.Dropout(p=0.5)  # Apaga el 50% de las neuronas

        self.fc1 = nn.Linear(32 * 18 * 32, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 8)
        self.fc4 = nn.Linear(8, 1)

    def forward(self, x):
        # 1. Ejecutar el primer bloque
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)

        # 2. Ejecutar el segundo bloque
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)

        # 3. Aplanar los datos (de mapas 2D a un vector 1D)
        x = torch.flatten(x, 1)

        # 4. Decisión final con las capas lineales
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)

        return x
