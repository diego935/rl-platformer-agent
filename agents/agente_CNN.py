import csv
from collections import deque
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


def _load_state_dict_compat(model: nn.Module, state_dict: dict, strict: bool = True):
    """Carga state_dict compatible con torch.compile (_orig_mod. prefix)."""
    # torch.compile envuelve el módulo y guarda keys como "_orig_mod.xxx"
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod.") :]
        # también por si se usó DDP/compile anidado: "module." o "model."
        # (no necesario aquí pero no hace daño)
        cleaned[k] = v
    # Si strict=True falla por num_batches_tracked faltante/sobrante, usar strict=False
    # pero intentamos primero strict para detectar shape mismatch
    try:
        model.load_state_dict(cleaned, strict=strict)
    except RuntimeError as e:
        if strict:
            # reintentar sin strict para tolerar buffers como num_batches_tracked
            model.load_state_dict(cleaned, strict=False)
        else:
            raise e


class Agente_CNN(nn.Module):
    """Se asumen imagenes de 128x72"""

    def __init__(self):
        super().__init__()

        self.memoria = deque([torch.zeros(72, 128) for _ in range(4)], maxlen=4)

        self.conv1 = nn.Conv2d(in_channels=4, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(
            in_channels=16, out_channels=32, kernel_size=3, padding=1
        )
        self.bn2 = nn.BatchNorm2d(32)  # El número debe coincidir con out_channels
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(
            in_channels=32, out_channels=48, kernel_size=5, padding=2
        )
        self.bn3 = nn.BatchNorm2d(48)

        self.avg_pool = nn.AdaptiveAvgPool2d((5, 5))

        self.fc1 = nn.Linear(48 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 8)
        self.fc4 = nn.Linear(
            8, 2
        )  # [x, y] en [0,1] via sigmoid -> mapeado a [-1,1] con 2*p-1; x: <0.33 izq, >0.66 der, centro quieto; y: >0.5 salto

    def memory_clear(self):
        self.memoria.clear()
        for _ in range(4):
            self.memoria.append(torch.zeros(72, 128))

    def forward(self, x):
        # 1. Ejecutar el primer bloque
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.pool(x)

        # 2. Ejecutar el segundo bloque
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.avg_pool(x)
        # 3. Aplanar los datos (de mapas 2D a un vector 1D)
        x = torch.flatten(x, 1)

        # 4. Decisión final con las capas lineales
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        x = torch.sigmoid(x)  # Convierte $(x,y)\in [0,1] \times [0,1]$
        return x


def train_CNN(grabar: bool, undersize: bool = False):

    def calculate_loss(
        log_probs, rewards, gamma=0.99, entropies=None, entropy_coef=0.01
    ):
        returns = []
        R = 0
        # Calculamos la serie geométrica de atrás hacia adelante
        for r in reversed(rewards):
            R = r + gamma * R
            returns.insert(0, R)

        returns = torch.tensor(returns)
        # Normalización para estabilidad del gradiente (evita std=0)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)
        else:
            returns = returns - returns.mean()

        policy_loss = []
        for log_prob, disc_return in zip(log_probs, returns):
            # Loss = -log_prob * Retorno_Acumulado
            policy_loss.append(-log_prob * disc_return)

        loss = torch.stack(policy_loss).mean()
        # Bonus de entropía para evitar colapso (fix 2)
        if entropies is not None and len(entropies) > 0:
            entropy = torch.stack(entropies).mean()
            loss = loss - entropy_coef * entropy
        return loss

    def train_one_episode(gamma=0.93):
        engine.reset()
        log_probs = []
        rewards = []
        entropies = []
        agent.memory_clear()
        done = False

        while not done:
            if grabar and video is not None:
                state = engine.get_pixels()
                frame = np.transpose(state, (1, 0, 2))
                video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if undersize:
                state_t = torch.from_numpy(engine.get_obs_fast()).float() / 255.0
            else:
                state = engine.get_pixels() if not (grabar and video is not None) else state
                # fix 3: transpose (W,H,3)->(H,W,3) + /255 normalización
                frame = np.transpose(state, (1, 0, 2))
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                state_t = torch.from_numpy(gray).float().unsqueeze(0) / 255.0
                state_t = resize_transform(state_t).squeeze(0)
            agent.memoria.append(state_t)
            state_t = torch.stack(list(agent.memoria), dim=0)
            state_t = state_t.unsqueeze(0)

            # Action con opción quieto en X: prob[0] en [0,1] mapeado a [-1,1] via 2*p-1
            # tercios: [0,0.33) izq, [0.33,0.66] quieto, (0.66,1] der; prob[1] >0.5 salto
            # Distribución ternaria derivada de p: p_left=max(0,1-2p), p_stay=1-|2p-1|, p_right=max(0,2p-1)
            prob = agent(state_t)
            p = prob[0, 0].clamp(1e-6, 1 - 1e-6)
            p_stay = 1.0 - torch.abs(2 * p - 1)
            p_left = torch.clamp(1 - 2 * p, min=0)
            p_right = torch.clamp(2 * p - 1, min=0)
            probs_x = torch.stack([p_left, p_stay, p_right]).clamp(min=1e-6)
            probs_x = probs_x / probs_x.sum()
            dist_x = torch.distributions.Categorical(
                probs=probs_x
            )  # 0: izq, 1: quieto, 2: der
            action_x_idx = dist_x.sample()

            dist_y = torch.distributions.Bernoulli(prob[0, 1].clamp(1e-6, 1 - 1e-6))
            action_y = dist_y.sample()

            log_prob = dist_x.log_prob(action_x_idx) + dist_y.log_prob(action_y)
            entropy = dist_x.entropy() + dist_y.entropy()

            idx = int(action_x_idx.item())
            if idx == 0:  # izq
                action = ActionState(1, 0, int(action_y.item()))
            elif idx == 1:  # quieto
                action = ActionState(0, 0, int(action_y.item()))
            else:  # der
                action = ActionState(0, 1, int(action_y.item()))

            reward, done, info = engine.step(action)
            for _ in range(3):
                if grabar and video is not None:
                    f = np.transpose(engine.get_pixels(), (1, 0, 2))
                    video.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))

                if undersize:
                    state_t = torch.from_numpy(engine.get_obs_fast()).float() / 255.0
                else:
                    f_frame = np.transpose(engine.get_pixels(), (1, 0, 2))
                    f_gray = cv2.cvtColor(f_frame, cv2.COLOR_RGB2GRAY)
                    state_t = torch.from_numpy(f_gray).float().unsqueeze(0) / 255.0
                    state_t = resize_transform(state_t).squeeze(0)
                agent.memoria.append(state_t)

                if done:
                    break
                rewardi, done, _ = engine.step(action)
                reward += rewardi

            log_probs.append(log_prob)
            rewards.append(reward)
            entropies.append(entropy)

        if grabar:
            cv2.destroyAllWindows()
            video.release()

        loss = calculate_loss(
            log_probs, rewards, gamma=gamma, entropies=entropies, entropy_coef=0.01
        )
        avg_entropy = (
            torch.stack(entropies).mean().item() if len(entropies) > 0 else 0.0
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
        optimizer.step()

        return sum(rewards), float(loss.item()), float(avg_entropy)

    engine = Engine()
    agent = Agente_CNN()

    model_path = Path("mario_agente_final.pth")
    if model_path.exists():
        _load_state_dict_compat(agent, torch.load(model_path, map_location="cpu"))
        print("Pesos previos cargados correctamente. Continuando el entrenamiento...")
    else:
        print("No se encontró un modelo guardado. Iniciando desde cero...")

    optimizer = optim.Adam(agent.parameters(), lr=3e-4)
    resize_transform = T.Resize((72, 128))
    metrics_path = Path("logs/training_metrics.csv")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not metrics_path.exists() or metrics_path.stat().st_size == 0
    existing_eps = 0
    if not write_header:
        with metrics_path.open("r", newline="") as f:
            existing_eps = max(0, sum(1 for _ in f) - 1)

    print("Iniciando entrenamiento...")
    with metrics_path.open("a", newline="") as metrics_file:
        writer = csv.writer(metrics_file)
        if write_header:
            writer.writerow(["episode", "loss", "reward", "entropy"])

        for i in range(10):
            if grabar:
                video_name = f"video_it:{i}.mp4"
                # fix 3: shape correcto tras transpose
                sample = np.transpose(engine.get_pixels(), (1, 0, 2))
                h, w, _ = sample.shape
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video = cv2.VideoWriter(video_name, fourcc, 60.0, (w, h))
            else:
                video = None
            score, loss_val, ent_val = train_one_episode()
            writer.writerow([existing_eps + i + 1, loss_val, score, ent_val])
            metrics_file.flush()
            if i % 1 == 0:
                print(
                    f"Episodio {i}: Reward = {score:.1f} | Loss = {loss_val:.4f} | Entropy = {ent_val:.4f}"
                )

    torch.save(agent.state_dict(), "mario_agente_final.pth")
    print("Pesos guardados exitosamente.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Configuración de entrenamiento del Agente"
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--train",
        action="store_true",
        dest="train",
        help="Entrenar el modelo (por defecto)",
    )
    group.add_argument(
        "--eval",
        action="store_false",
        dest="train",
        help="Evaluar el modelo sin entrenar",
    )

    parser.set_defaults(train=True)

    parser.add_argument(
        "--no-record",
        action="store_false",
        dest="record",
        help="Desactiva la grabación",
    )
    parser.add_argument(
        "--undersize",
        "--fast-obs",
        action="store_true",
        dest="undersize",
        help="Renderiza directo a 128x72 grayscale (muy rápido)",
    )
    parser.set_defaults(record=True)

    args = parser.parse_args()

    record = args.record
    if record:
        print("Grabación: ACTIVADA")
    else:
        print("Grabación: DESACTIVADA")

    if args.train:
        print("Modo seleccionado: ENTRENAMIENTO")
        train_CNN(record, undersize=args.undersize)
    else:
        print("Modo seleccionado: EVALUACIÓN")
        import os

        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        pygame.init()

        agente = Agente_CNN()
        model_path = Path("mario_agente_final.pth")
        if model_path.exists():
            _load_state_dict_compat(agente, torch.load(model_path, map_location="cpu"))
            print(f"Pesos cargados: {model_path}")
        else:
            raise FileNotFoundError(f"No se encontró {model_path}")

        agente.eval()

        with torch.no_grad():
            engine = Engine()
            resize_transform = T.Resize((72, 128))
            agente.memory_clear()
            engine.reset()

            video = None
            if record:
                sample = np.transpose(engine.get_pixels(), (1, 0, 2))
                h, w, _ = sample.shape
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video = cv2.VideoWriter("partida_eval.mp4", fourcc, 60.0, (w, h))
                print(f"Grabando a partida_eval.mp4 ({w}x{h} @60fps)")

            done = False
            total_reward = 0
            info = {"won": False, "steps": 0}
            while not done:
                if record and video is not None:
                    state = engine.get_pixels()
                    frame = np.transpose(state, (1, 0, 2))
                    video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

                if args.undersize:
                    state_t = torch.from_numpy(engine.get_obs_fast()).float() / 255.0
                else:
                    state = engine.get_pixels() if not (record and video is not None) else state
                    state_t = (
                        torch.from_numpy(
                            cv2.cvtColor(np.transpose(state, (1, 0, 2)), cv2.COLOR_RGB2GRAY)
                        ).float()
                        / 255.0
                    ).unsqueeze(0)
                    state_t = resize_transform(state_t).squeeze(0)
                agente.memoria.append(state_t)
                state_t = torch.stack(list(agente.memoria), dim=0).unsqueeze(0)

                prob = agente(state_t)
                sigma = 0.1
                p_x_raw = prob[0, 0].item()
                p_y_raw = prob[0, 1].item()
                p_x = float(np.clip(p_x_raw + np.random.randn() * sigma, 0, 1))
                p_y = float(np.clip(p_y_raw + np.random.randn() * sigma, 0, 1))
                if p_x < 0.33:
                    left, right = 1, 0
                elif p_x > 0.66:
                    left, right = 0, 1
                else:
                    left, right = 0, 0
                jump = int(p_y > 0.5)
                action = ActionState(left, right, jump)

                reward, done, info = engine.step(action)
                for _ in range(3):
                    if not done:
                        r, done, _ = engine.step(action)
                        reward += r
                    if record and video is not None:
                        f = np.transpose(engine.get_pixels(), (1, 0, 2))
                        video.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                total_reward += reward

            if record and video is not None:
                video.release()
                cv2.destroyAllWindows()
            pygame.quit()
            print(
                f"[{'WIN' if info['won'] else 'LOSE'}] Reward: {total_reward:.1f} | Steps: {info['steps']}"
            )
