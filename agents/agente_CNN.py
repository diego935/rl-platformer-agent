from pathlib import Path

import cv2
import general
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as T
from Juego.action_state import ActionState
from Juego.engine import Engine


class Agente_CNN(nn.Module):
    """Se asumen imagenes de 128x72"""

    def __init__(self):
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

        self.fc1 = nn.Linear(32 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 8)
        self.fc4 = nn.Linear(8, 2)  # [Izquierda, derecha], [saltar]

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
        x = self.avg_pool(x)
        # 3. Aplanar los datos (de mapas 2D a un vector 1D)
        x = torch.flatten(x, 1)

        # 4. Decisión final con las capas lineales
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        x = torch.sigmoid(x)  # Convierte $(x,y)\in [0,1] \times [0,1]$
        return x


def train_CNN(grabar: bool):
    engine = Engine()
    agent = Agente_CNN()

    model_path = Path("mario_agente_final.pth")
    if model_path.exists():
        agent.load_state_dict(torch.load(model_path))
        print("Pesos previos cargados correctamente. Continuando el entrenamiento...")
    else:
        print("No se encontró un modelo guardado. Iniciando desde cero...")

    optimizer = optim.Adam(agent.parameters(), lr=0.01)
    resize_transform = T.Resize((72, 128))

    def calculate_loss(log_probs, rewards, gamma=0.99):
        returns = []
        R = 0
        # Calculamos la serie geométrica de atrás hacia adelante
        for r in reversed(rewards):
            R = r + gamma * R
            returns.insert(0, R)

        returns = torch.tensor(returns)
        # Normalización para estabilidad del gradiente
        returns = (returns - returns.mean()) / (returns.std() + 1e-9)

        policy_loss = []
        for log_prob, disc_return in zip(log_probs, returns):
            # Loss = -log_prob * Retorno_Acumulado
            policy_loss.append(-log_prob * disc_return)

        return torch.stack(policy_loss).sum()

    def train_one_episode(gamma=0.99):
        engine.reset()
        log_probs = []
        rewards = []
        done = False

        while not done:
            state = engine.get_pixels()

            if grabar:
                video.write(state)
            state_t = torch.from_numpy(state).float().permute(2, 0, 1)
            state_t = resize_transform(state_t)
            state_t = state_t.unsqueeze(0)
            # Action$\in \mathbb R^3$ pero no se pueden dar al mismo tiempo la tecla de izquierda y derecha,
            # Se usan 2 Bernuillis, una de ellas usa 0, 1 para izquierda o derecha

            prob = agent(state_t)
            dist_x = torch.distributions.Bernoulli(prob[0, 0]) #TODO: Podría probarse con una distribución ternaria, que permita mantenerse quieto
            action_x = dist_x.sample()

            dist_y = torch.distributions.Bernoulli(prob[0, 1])
            action_y = dist_y.sample()

            log_prob = dist_x.log_prob(action_x) + dist_y.log_prob(action_y)

            action_x = int(action_x.item())
            action = ActionState(1 - action_x, action_x, int(action_y.item()))

            # OPTIMIZE:: Añadir un Skips frame, se calcula una acción cada N frames y los N-1 intermedios se repite.

            reward, done, info = engine.step(action)

            log_probs.append(log_prob)
            rewards.append(reward)

        if grabar:
            cv2.destroyAllWindows()
            video.release()

        # Calculamos la loss final ponderada por los retornos futuros

        loss = calculate_loss(log_probs, rewards, gamma=gamma)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        return sum(rewards)

    # Ejecutamos el entrenamiento
    print("Iniciando entrenamiento...")
    for i in range(11):
        if grabar:
            video_name = f"video_it:{i}.mp4"
            height, width, layers = engine.get_pixels().shape
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video = cv2.VideoWriter(video_name, fourcc, 60.0, (width, height))
        score = train_one_episode()
        if i % 10 == 0:
            print(f"Episodio {i}: Puntuación final = {score}")

    torch.save(agent.state_dict(), "mario_agente_final.pth")
    print("Pesos guardados exitosamente.")


if __name__ == "__main__":
    train_CNN(True)
