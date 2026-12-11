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
from Juego.levels import LEVELS


def _load_state_dict_compat(model: nn.Module, state_dict: dict, strict: bool = True):
    """Carga state_dict compatible con torch.compile (_orig_mod. prefix).
    Omite capas cuyo shape no coincida (p. ej. cambio de cabeza fc4)."""
    target_sd = model.state_dict()
    cleaned = {}
    skipped = []
    for k, v in state_dict.items():
        name = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
        if name in target_sd and target_sd[name].shape == v.shape:
            cleaned[name] = v
        else:
            skipped.append(name)
    if skipped:
        print(f"[Load] Capas omitidas por cambio de arquitectura: {skipped}")
    model.load_state_dict(cleaned, strict=False)


class Agente_CNN(nn.Module):
    """Se asumen imagenes de 128x72"""

    def __init__(self):
        super().__init__()

        self.memoria = deque([torch.zeros(72, 128) for _ in range(4)], maxlen=4)

        self.conv1 = nn.Conv2d(in_channels=4, out_channels=16, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(
            in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1
        )
        self.bn2 = nn.BatchNorm2d(32)  # El número debe coincidir con out_channels

        self.conv3 = nn.Conv2d(
            in_channels=32, out_channels=48, kernel_size=3, stride=2, padding=1
        )
        self.bn3 = nn.BatchNorm2d(48)

        # 72x128 -> /2 (36x64) -> /2 (18x32) -> /2 (9x16): 48 * 9 * 16 = 6912
        self.fc1 = nn.Linear(48 * 9 * 16, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 8)
        self.fc4 = nn.Linear(
            8, 5
        )  # 5 logits: [izq, quieto, der] (3) + [no_saltar, saltar] (2)

    def memory_clear(self):
        self.memoria.clear()
        for _ in range(4):
            self.memoria.append(torch.zeros(72, 128))

    def forward(self, x):
        # 1. Bloques convolucionales con stride=2 (preserva rejilla espacial 9x16)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        # 2. Aplanar los datos (de mapas 2D a un vector 1D)
        x = torch.flatten(x, 1)

        # 4. Decisión final con las capas lineales (logits directos sin sigmoide)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        logits = self.fc4(x)
        return logits


def train_CNN(grabar: bool, undersize: bool = False, level_data=None, max_steps=None):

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

    def train_one_episode(gamma=0.99):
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

            # Logits limpios: [izq, quieto, der] y [no_saltar, saltar]
            logits = agent(state_t)
            dist_x = torch.distributions.Categorical(
                logits=logits[0, :3]
            )  # 0: izq, 1: quieto, 2: der
            action_x_idx = dist_x.sample()

            dist_y = torch.distributions.Categorical(
                logits=logits[0, 3:]
            )  # 0: no saltar, 1: saltar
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
            for _ in range(4):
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

    engine = Engine(level_data, max_steps=max_steps)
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

    level_choices = ", ".join(f"{idx}:{lvl['name']}" for idx, lvl in enumerate(LEVELS))
    parser.add_argument(
        "--level",
        type=int,
        default=None,
        help=f"Nivel a usar ({level_choices}). Si no se indica, usa el nivel por defecto.",
    )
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

    level_data = None
    level_max_steps = None
    level_label = "default"
    if args.level is not None:
        if not (0 <= args.level < len(LEVELS)):
            parser.error(f"--level debe estar entre 0 y {len(LEVELS) - 1} ({level_choices})")
        level_cfg = LEVELS[args.level]
        level_data = level_cfg["map"]
        level_max_steps = level_cfg["max_steps"]
        level_label = f"{args.level}:{level_cfg['name']} (max_steps={level_max_steps})"

    record = args.record
    if record:
        print("Grabación: ACTIVADA")
    else:
        print("Grabación: DESACTIVADA")
    print(f"Nivel: {level_label}")

    if args.train:
        print("Modo seleccionado: ENTRENAMIENTO")
        train_CNN(
            record,
            undersize=args.undersize,
            level_data=level_data,
            max_steps=level_max_steps,
        )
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
            engine = Engine(level_data, max_steps=level_max_steps)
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

                logits = agente(state_t)
                idx = int(logits[0, :3].argmax().item())
                jump = int(logits[0, 3:].argmax().item())
                if idx == 0:
                    left, right = 1, 0
                elif idx == 2:
                    left, right = 0, 1
                else:
                    left, right = 0, 0
                action = ActionState(left, right, jump)

                reward, done, info = engine.step(action)
                for _ in range(4):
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
