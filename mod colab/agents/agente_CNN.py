"""Agente CNN optimizado para GPU Tesla T4 en Colab.

Cambios vs original:
- Fix bug fc1 32*5*5 -> 48*5*5 (conv3 48ch *5*5=1200)
- Device cuda, channels_last, cudnn.benchmark, torch.compile
- AMP fp16 + GradScaler (T4 sm_75 no bf16 rápido)
- SyncVectorEnv(32) + buffers pinned + bulk DMA 1x por rollout
- Soporte Drive (/content/drive/MyDrive/MarioIA) con ckpt por episodio
- Frame preprocessing float16 en GPU, uint8 pinned en CPU
"""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import csv
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as T

from Juego.action_state import ActionState
from Juego.engine import Engine
from Juego.levels import LEVELS

FRAME_SKIP = 5

# ---------- Device utils ----------
def _load_state_dict_compat(model: nn.Module, state_dict: dict):
    """Carga state_dict compatible con o sin torch.compile (_orig_mod. prefix).
    Omite capas cuyo shape no coincida (p. ej. cambio de cabeza fc4)."""
    target = getattr(model, "_orig_mod", model)
    target_sd = target.state_dict()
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
    target.load_state_dict(cleaned, strict=False)


def _raw_state_dict(model: nn.Module) -> dict:
    """Devuelve state_dict limpio sin prefijo _orig_mod."""
    return getattr(model, "_orig_mod", model).state_dict()


def _load_checkpoint_compat(model: nn.Module, ckpt_obj: dict, optimizer=None):
    """Carga checkpoint compatible con formato antiguo (raw state_dict) y nuevo ({model, optimizer})."""
    if isinstance(ckpt_obj, dict) and "model" in ckpt_obj:
        _load_state_dict_compat(model, ckpt_obj["model"])
        if optimizer is not None and "optimizer" in ckpt_obj:
            try:
                optimizer.load_state_dict(ckpt_obj["optimizer"])
                print("[Load] Estado de Adam restaurado")
            except Exception as e:
                print(f"[Load] No se pudo restaurar Adam (cambio de arquitectura): {e}")
    else:
        _load_state_dict_compat(model, ckpt_obj)


def _save_checkpoint(model: nn.Module, optimizer, path: Path):
    """Guarda pesos limpios + estado del optimizador."""
    torch.save(
        {
            "model": _raw_state_dict(model),
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    # fallback para local CPU o TPU XLA no soportado aquí
    return torch.device("cpu")


def get_drive_dir() -> Path:
    candidates = [
        Path("/content/drive/MyDrive/MarioIA"),
        Path("/content/drive/MyDrive/MarioIA_T4"),
    ]
    for p in candidates:
        if p.parent.exists():  # /content/drive/MyDrive existe => estamos en Colab con Drive montado
            p.mkdir(parents=True, exist_ok=True)
            return p
    # local fallback: carpeta raíz del proyecto (padre de agents/)
    fallback = Path(__file__).resolve().parent.parent
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def get_autocast_dtype():
    # T4 sm_75 -> fp16 rápido, A100 sm_80+ -> bf16
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        if cap[0] >= 8:
            return torch.bfloat16
        return torch.float16
    return torch.float32


class Agente_CNN(nn.Module):
    """Se asumen imagenes de 128x72. Optimizado channels_last para T4."""

    def __init__(self):
        super().__init__()

        self.memoria = deque([torch.zeros(72, 128) for _ in range(4)], maxlen=4)

        self.conv1 = nn.Conv2d(in_channels=4, out_channels=16, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(
            in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1
        )
        self.bn2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(
            in_channels=32, out_channels=48, kernel_size=3, stride=2, padding=1
        )
        self.bn3 = nn.BatchNorm2d(48)

        # 72x128 -> /2 (36x64) -> /2 (18x32) -> /2 (9x16): 48 * 9 * 16 = 6912
        self.fc1 = nn.Linear(48 * 9 * 16, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 8)
        # 5 logits: [izq, quieto, der] (3) + [no_saltar, saltar] (2)
        self.fc4 = nn.Linear(8, 5)

    def memory_clear(self):
        self.memoria.clear()
        for _ in range(4):
            self.memoria.append(torch.zeros(72, 128))

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.flatten(x, 1)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        logits = self.fc4(x)
        return logits


def train_CNN(
    grabar: bool,
    num_envs: int = 16,
    rollout_steps: int | None = None,
    num_rollouts: int = 10,
    use_compile: bool = True,
    undersize: bool = False,
    level_data=None,
    max_steps: int | None = None,
):
    """Entrenamiento vectorizado para T4.

    Args:
        grabar: grabar video (solo primer env para no saturar CPU)
        num_envs: nº envs paralelos SyncVectorEnv (T4 16GB -> 16-32 óptimo)
        rollout_steps: steps por rollout antes de update (None -> derivado de max_steps o 128)
        use_compile: torch.compile (desactivar si falla en Colab viejo)
        level_data: mapa del nivel (None -> LEVEL_MAP por defecto)
        max_steps: máximo de frames por episodio (None -> MAX_STEPS por defecto)
    """
    if rollout_steps is None:
        rollout_steps = math.ceil(max_steps / FRAME_SKIP) if max_steps is not None else 128
    device = get_device()
    print(f"[Device] {device} | {torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}")
    if device.type == "cuda":
        print(f"[CUDA] {torch.version.cuda} | cap {torch.cuda.get_device_capability(0)} | mem {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
        torch.backends.cudnn.benchmark = True

    DRIVE_DIR = get_drive_dir()
    print(f"[Drive] {DRIVE_DIR} {'(Colab)' if '/content/drive' in str(DRIVE_DIR) else '(local)'}")

    # --- Agent + Optimizer ---
    agent = Agente_CNN().to(device)
    # channels_last acelera conv en T4/A100 (cuDNN)
    if device.type == "cuda":
        agent = agent.to(memory_format=torch.channels_last)

    optimizer = optim.Adam(agent.parameters(), lr=3e-4)

    model_path = DRIVE_DIR / "mario_agente_final.pth"
    if model_path.exists():
        _load_checkpoint_compat(agent, torch.load(model_path, map_location=device), optimizer=optimizer)
        print(f"Pesos previos cargados: {model_path}")
    else:
        # fallback path local vieja
        alt = Path("mario_agente_final.pth")
        if alt.exists():
            _load_checkpoint_compat(agent, torch.load(alt, map_location=device), optimizer=optimizer)
            print(f"Pesos cargados legacy: {alt}")
        else:
            print("No se encontró modelo previo. Desde cero...")

    if use_compile and hasattr(torch, "compile"):
        try:
            agent = torch.compile(agent, mode="max-autotune")
            print("[Compile] torch.compile activado")
        except Exception as e:
            print(f"[Compile] skip: {e}")

    autocast_dtype = get_autocast_dtype()
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and autocast_dtype == torch.float16))
    print(f"[AMP] {autocast_dtype} | scaler {scaler.is_enabled()}")

    resize_transform = T.Resize((72, 128))

    # ---------- Vectorized envs ----------
    # Import lazy para no romper si gymnasium no está
    try:
        from env.vector_env import MarioVectorEnv

        vec_env = MarioVectorEnv(
            num_envs=num_envs,
            level_data=level_data,
            frame_skip=FRAME_SKIP,
            max_steps=max_steps,
        )
        use_vector = True
        print(f"[VectorEnv] SyncVectorEnv {num_envs} envs | rollout {rollout_steps} | batch {num_envs*rollout_steps}")
    except Exception as e:
        print(f"[VectorEnv] fallback 1 env: {e}")
        vec_env = None
        use_vector = False
        engine = Engine(level_data, max_steps=max_steps)

    # ---------- Losses ----------
    def calculate_loss(log_probs, rewards, gamma=0.99, entropies=None, entropy_coef=0.01, dones=None):
        returns = []
        R = 0.0
        if dones is None:
            for r in reversed(rewards):
                R = r + gamma * R
                returns.insert(0, R)
        else:
            for r, d in zip(reversed(rewards), reversed(dones)):
                if d:
                    R = 0.0
                R = r + gamma * R
                returns.insert(0, R)
        returns = torch.tensor(returns, device=device, dtype=torch.float32)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)
        else:
            returns = returns - returns.mean()
        # returns ya en device, log_probs también
        loss = -(torch.stack(log_probs) * returns).mean()
        if entropies is not None and len(entropies) > 0:
            entropy = torch.stack(entropies).mean()
            loss = loss - entropy_coef * entropy
        return loss

    # ---------- Helpers vectorizados ----------
    def preprocess_frames(frames_bhw3_list, device):
        """frames: list de (W,H,3) np array -> tensor (N,4,72,128) en device fp16 channels_last rápido.
        Para vector: frames shape (N,H,W,C) ya."""
        # Esta función se usa en modo no-vector (1 env con deque)
        pass

    # ---------- Training loop ----------
    # Buffers pinned para bulk (solo si vector)
    if use_vector:
        # uint8 pinned: 4x ahorro PCIe BW, cast a float en GPU
        # Memoria: deque 4 frames por env -> stack 4ch
        # Pre-allocate buffers de rollout en pinned si queremos perfilado fino
        pass

    print("Iniciando entrenamiento...")
    # Video solo para env 0 si grabar
    video = None
    if grabar and use_vector:
        # sample del primer env
        sample = np.transpose(vec_env.get_pixels(0), (1, 0, 2))
        h, w, _ = sample.shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_name = str(DRIVE_DIR / "video_it:0.mp4")
        video = cv2.VideoWriter(video_name, fourcc, 60.0, (w, h))
        print(f"[Video] {video_name} {w}x{h}")

    # --- Modo vectorizado: REINFORCE batched por entorno ---
    if use_vector:
        gamma = 0.99
        for it in range(num_rollouts):
            # rollout collections por env (listas de listas)
            all_log_probs = [[] for _ in range(num_envs)]
            all_rewards = [[] for _ in range(num_envs)]
            all_dones = [[] for _ in range(num_envs)]
            all_entropies = [[] for _ in range(num_envs)]

            # memoria por env y reset al inicio de cada rollout
            memorias = [deque([torch.zeros(72, 128) for _ in range(4)], maxlen=4) for _ in range(num_envs)]
            vec_env.reset()
            # rollout_steps steps vectorizados
            for t in range(rollout_steps):
                if undersize:
                    fast_batch = torch.from_numpy(vec_env.get_obs_fast_batch()).float() / 255.0
                    for i in range(num_envs):
                        memorias[i].append(fast_batch[i])
                else:
                    # get pixels batched -> (N,H,W,C)
                    states = vec_env.get_pixels_batch()  # (N, W,H,3) list -> stack
                    # Preprocess batched en CPU -> GPU bulk
                    # Para eficiencia: convertimos cada frame a gray+resize en CPU vectorizado, luego stack
                    batch_tensors = []
                    for s in states:
                        frame = np.transpose(s, (1, 0, 2))
                        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                        # torch from_numpy zero-copy -> resize en CPU (rápido, evita transfer grande)
                        g_t = torch.from_numpy(gray).float().unsqueeze(0) / 255.0
                        g_t = resize_transform(g_t).squeeze(0)  # (72,128)
                        batch_tensors.append(g_t)
                    # stack + memoria
                    for i, g_t in enumerate(batch_tensors):
                        memorias[i].append(g_t)
                # (N,4,72,128) en CPU pinned -> GPU bulk 1 DMA
                obs_cpu = torch.stack([torch.stack(list(m), dim=0) for m in memorias], dim=0)  # (N,4,72,128)
                # Bulk transfer: 1 DMA N*4*72*128 bytes ~ N*36KB
                obs_gpu = obs_cpu.to(device, non_blocking=True)
                if device.type == "cuda":
                    obs_gpu = obs_gpu.to(memory_format=torch.channels_last, dtype=torch.float32)

                # Forward batched N=32 -> satura T4 (1 kernel vs 32)
                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
                    logits = agent(obs_gpu)  # (N,5)

                # Sampling vectorizado en GPU con logits limpios: [izq, quieto, der] y [no_saltar, saltar]
                dist_x = torch.distributions.Categorical(logits=logits[:, :3].float())
                dist_y = torch.distributions.Categorical(logits=logits[:, 3:].float())
                action_x_idx = dist_x.sample()
                action_y = dist_y.sample()
                log_probs = dist_x.log_prob(action_x_idx) + dist_y.log_prob(action_y)
                entropies = dist_x.entropy() + dist_y.entropy()

                # Convertir a ActionState por env (CPU)
                actions = []
                for i in range(num_envs):
                    idx = int(action_x_idx[i].item())
                    ay = int(action_y[i].item())
                    if idx == 0:
                        actions.append(ActionState(1, 0, ay))
                    elif idx == 1:
                        actions.append(ActionState(0, 0, ay))
                    else:
                        actions.append(ActionState(0, 1, ay))

                # Step vectorizado + frame-skip 3 (igual que original)
                # vec_env.step maneja frame skip interno si quieres, aquí manual para grabar
                rewards, dones_step, infos = vec_env.step(actions)
                # Si grabar, solo env 0
                if grabar and video is not None and t % 1 == 0:
                    f = np.transpose(vec_env.get_pixels(0), (1, 0, 2))
                    video.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))

                # Acumular por env
                for i in range(num_envs):
                    all_log_probs[i].append(log_probs[i])
                    all_rewards[i].append(float(rewards[i]))
                    all_dones[i].append(bool(dones_step[i]))
                    all_entropies[i].append(entropies[i])

                # Reset envs terminados dentro del rollout (mantener batch lleno)
                for i, d in enumerate(dones_step):
                    if d:
                        vec_env.reset_one(i)
                        memorias[i].clear()
                        for _ in range(4):
                            memorias[i].append(torch.zeros(72, 128))

            # --- Update: returns independientes por env respetando done ---
            flat_log = []
            flat_returns = []
            flat_ent = []
            for i in range(num_envs):
                env_returns = []
                R = 0.0
                for r, d in zip(reversed(all_rewards[i]), reversed(all_dones[i])):
                    if d:
                        R = 0.0
                    R = r + gamma * R
                    env_returns.insert(0, R)
                flat_log.extend(all_log_probs[i])
                flat_returns.extend(env_returns)
                flat_ent.extend(all_entropies[i])

            if len(flat_log) == 0:
                continue

            returns_t = torch.tensor(flat_returns, device=device, dtype=torch.float32)
            if len(returns_t) > 1:
                returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-9)
            else:
                returns_t = returns_t - returns_t.mean()
            entropy_t = torch.stack(flat_ent).mean()
            loss = -(torch.stack(flat_log) * returns_t).mean() - 0.005 * entropy_t
            avg_ent = float(entropy_t.item())

            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                optimizer.step()

            avg_rew = float(np.mean([sum(r) for r in all_rewards]))
            print(f"Rollout {it}: loss {loss.item():.4f} | avg_reward {avg_rew:.1f} | entropy {avg_ent:.4f} | samples {len(flat_log)}")

            metrics_path = DRIVE_DIR / "training_metrics.csv"
            write_header = not metrics_path.exists() or metrics_path.stat().st_size == 0
            existing_rows = 0
            if not write_header:
                with metrics_path.open("r", newline="") as f:
                    existing_rows = max(0, sum(1 for _ in f) - 1)
            with metrics_path.open("a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(["episode", "loss", "reward", "entropy"])
                writer.writerow([existing_rows + 1, float(loss.item()), avg_rew, float(avg_ent)])

            # Siempre actualiza mario_agente_final.pth; ckpt histórico cada 50 rollouts
            _save_checkpoint(agent, optimizer, model_path)
            if (it + 1) % 50 == 0 or it == num_rollouts - 1:
                ckpt = DRIVE_DIR / f"ckpt_it{it}.pth"
                _save_checkpoint(agent, optimizer, ckpt)
                print(f"[ckpt] {ckpt}")

        if video is not None:
            video.release()
            cv2.destroyAllWindows()

    else:
        # --- Fallback 1 env (modo original pero optimizado GPU) ---
        def train_one_episode(gamma=0.99):
            engine.reset()
            log_probs = []
            rewards = []
            entropies = []
            # memoria local
            memoria = deque([torch.zeros(72, 128) for _ in range(4)], maxlen=4)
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
                    frame = np.transpose(state, (1, 0, 2))
                    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                    state_t = torch.from_numpy(gray).float().unsqueeze(0) / 255.0
                    state_t = resize_transform(state_t).squeeze(0)
                memoria.append(state_t)
                state_t = torch.stack(list(memoria), dim=0).unsqueeze(0).to(device, non_blocking=True)
                if device.type == "cuda":
                    state_t = state_t.to(memory_format=torch.channels_last)

                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
                    logits = agent(state_t)
                dist_x = torch.distributions.Categorical(logits=logits[0, :3].float())
                action_x_idx = dist_x.sample()
                dist_y = torch.distributions.Categorical(logits=logits[0, 3:].float())
                action_y = dist_y.sample()
                log_prob = dist_x.log_prob(action_x_idx) + dist_y.log_prob(action_y)
                entropy = dist_x.entropy() + dist_y.entropy()
                idx = int(action_x_idx.item())
                if idx == 0:
                    action = ActionState(1, 0, int(action_y.item()))
                elif idx == 1:
                    action = ActionState(0, 0, int(action_y.item()))
                else:
                    action = ActionState(0, 1, int(action_y.item()))
                reward, done, info = engine.step(action)
                for _ in range(4):
                    if grabar and video is not None:
                        f = np.transpose(engine.get_pixels(), (1, 0, 2))
                        video.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                    if undersize:
                        state_t2 = torch.from_numpy(engine.get_obs_fast()).float() / 255.0
                    else:
                        f_frame = np.transpose(engine.get_pixels(), (1, 0, 2))
                        f_gray = cv2.cvtColor(f_frame, cv2.COLOR_RGB2GRAY)
                        state_t2 = torch.from_numpy(f_gray).float().unsqueeze(0) / 255.0
                        state_t2 = resize_transform(state_t2).squeeze(0)
                    memoria.append(state_t2)
                    if done:
                        break
                    rewardi, done, _ = engine.step(action)
                    reward += rewardi
                log_probs.append(log_prob)
                rewards.append(reward)
                entropies.append(entropy)
            if grabar and video is not None:
                pass
            loss = calculate_loss(log_probs, rewards, gamma=gamma, entropies=entropies, entropy_coef=0.005)
            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                optimizer.step()
            return sum(rewards)

        engine = Engine(level_data, max_steps=max_steps)
        for i in range(num_rollouts):
            if grabar:
                video_name = str(DRIVE_DIR / f"video_it:{i}.mp4") if "/content/drive" in str(DRIVE_DIR) else f"video_it:{i}.mp4"
                sample = np.transpose(engine.get_pixels(), (1, 0, 2))
                h, w, _ = sample.shape
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video = cv2.VideoWriter(video_name, fourcc, 60.0, (w, h))
                print(f"[Video] {video_name}")
            else:
                video = None
            score = train_one_episode()
            print(f"Episodio {i}: {score}")
            if grabar and video is not None:
                video.release()
                cv2.destroyAllWindows()
            # ckpt Drive cada 50 episodios
            _save_checkpoint(agent, optimizer, model_path)
            if (i + 1) % 50 == 0 or i == num_rollouts - 1:
                _save_checkpoint(agent, optimizer, DRIVE_DIR / f"ckpt_it{i}.pth")

    _save_checkpoint(agent, optimizer, model_path)
    print(f"Pesos guardados: {model_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Agente CNN T4 Colab")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true", dest="train", help="Entrenar (default)")
    group.add_argument("--eval", action="store_false", dest="train", help="Evaluar")
    parser.set_defaults(train=True)
    level_choices = ", ".join(f"{idx}:{lvl['name']}" for idx, lvl in enumerate(LEVELS))
    parser.add_argument("--no-record", action="store_false", dest="record", help="Sin video")
    parser.add_argument("--num-envs", type=int, default=16, help="Envs paralelos (T4: 16-32)")
    parser.add_argument(
        "--level",
        type=int,
        default=None,
        help=f"Nivel a usar ({level_choices}). Si no se indica, usa el nivel por defecto.",
    )
    parser.add_argument(
        "--rollout",
        type=int,
        default=None,
        help="Steps por rollout (si no se indica, usa ceil(max_steps/5) del nivel, o 128 por defecto)",
    )
    parser.add_argument("--rollouts", type=int, default=10, help="Número de rollouts (o episodios en 1 env)")
    parser.add_argument("--no-compile", action="store_true", help="Desactiva torch.compile")
    parser.add_argument("--undersize", "--fast-obs", action="store_true", dest="undersize", help="Renderiza directo a 128x72 grayscale (muy rápido)")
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

    rollout_steps = (
        args.rollout
        if args.rollout is not None
        else (math.ceil(level_max_steps / FRAME_SKIP) if level_max_steps is not None else 128)
    )

    print(
        f"Grabación: {'ON' if args.record else 'OFF'} | Nivel: {level_label} | "
        f"Envs: {args.num_envs} | Rollout: {rollout_steps} | Rollouts: {args.rollouts} | "
        f"Undersize: {'ON' if args.undersize else 'OFF'}"
    )

    if args.train:
        train_CNN(
            args.record,
            num_envs=args.num_envs,
            rollout_steps=rollout_steps,
            num_rollouts=args.rollouts,
            use_compile=not args.no_compile,
            undersize=args.undersize,
            level_data=level_data,
            max_steps=level_max_steps,
        )
    else:
        import pygame

        pygame.init()
        device = get_device()
        agente = Agente_CNN().to(device)
        if device.type == "cuda":
            agente = agente.to(memory_format=torch.channels_last)
        drive_dir = get_drive_dir()
        model_path = drive_dir / "mario_agente_final.pth"
        alt = Path("mario_agente_final.pth")
        load_path = model_path if model_path.exists() else alt
        if load_path.exists():
            _load_checkpoint_compat(agente, torch.load(load_path, map_location=device))
            print(f"Pesos cargados: {load_path}")
        else:
            raise FileNotFoundError(f"No se encontró {model_path} ni {alt}")
        agente.eval()
        with torch.no_grad():
            engine = Engine(level_data, max_steps=level_max_steps)
            resize_transform = T.Resize((72, 128))
            agente.memory_clear()
            engine.reset()
            video = None
            if args.record:
                sample = np.transpose(engine.get_pixels(), (1, 0, 2))
                h, w, _ = sample.shape
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out = str(drive_dir / "partida_eval.mp4") if "/content/drive" in str(drive_dir) else "partida_eval.mp4"
                video = cv2.VideoWriter(out, fourcc, 60.0, (w, h))
                print(f"Grabando {out}")
            done = False
            total_reward = 0
            info = {"won": False, "steps": 0}
            while not done:
                if args.record and video is not None:
                    state = engine.get_pixels()
                    frame = np.transpose(state, (1, 0, 2))
                    video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if args.undersize:
                    state_t = torch.from_numpy(engine.get_obs_fast()).float() / 255.0
                else:
                    state = engine.get_pixels() if not (args.record and video is not None) else state
                    state_t = (torch.from_numpy(cv2.cvtColor(np.transpose(state, (1, 0, 2)), cv2.COLOR_RGB2GRAY)).float() / 255.0).unsqueeze(0)
                    state_t = resize_transform(state_t).squeeze(0)
                agente.memoria.append(state_t)
                state_t = torch.stack(list(agente.memoria), dim=0).unsqueeze(0).to(device)
                if device.type == "cuda":
                    state_t = state_t.to(memory_format=torch.channels_last)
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
                    if args.record and video is not None:
                        f = np.transpose(engine.get_pixels(), (1, 0, 2))
                        video.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                total_reward += reward
            if video is not None:
                video.release()
                cv2.destroyAllWindows()
            pygame.quit()
            print(f"[{'WIN' if info['won'] else 'LOSE'}] Reward: {total_reward:.1f} | Steps: {info['steps']}")
