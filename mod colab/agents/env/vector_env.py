"""VectorEnv Sync para MarioIA - máximo rendimiento CPU para alimentar T4.

Diseño: SyncVectorEnv puro Python (sin gymnasium) para evitar overhead IPC.
- 1 proceso, N Engines secuenciales pero batched para la red.
- Frame-skip 4 integrado (1 decision +3 repeats) opcional.
- get_pixels_batch() contiguo para bulk DMA
"""
import numpy as np
from Juego.engine import Engine


class MarioVectorEnv:
    def __init__(self, num_envs: int = 16, level_data=None, frame_skip: int = 5, max_steps=None):
        self.num_envs = num_envs
        self.frame_skip = frame_skip
        self.engines = [Engine(level_data, max_steps=max_steps) for _ in range(num_envs)]
        self.dones = [False] * num_envs

    def reset(self, indices=None):
        if indices is None:
            for e in self.engines:
                e.reset()
            self.dones = [False] * self.num_envs
        else:
            for i in indices:
                self.engines[i].reset()
                self.dones[i] = False
        return self.get_pixels_batch()

    def reset_one(self, idx: int):
        self.engines[idx].reset()
        self.dones[idx] = False

    def get_pixels(self, idx: int = 0):
        return self.engines[idx].get_pixels()

    def get_pixels_batch(self):
        # Lista de (W,H,3) arrays; caller hace batch processing
        return [e.get_pixels() for e in self.engines]

    def get_obs_fast_batch(self, width: int = 128, height: int = 72) -> np.ndarray:
        """Retorna (N, height, width) uint8 grayscale directo sin render 720p."""
        return np.stack([e.get_obs_fast(width, height) for e in self.engines], axis=0)

    def get_state_batch(self):
        return np.stack([e.get_state() for e in self.engines], axis=0)

    def step(self, actions):
        """actions: list[ActionState] len N. Retorna rewards, dones, infos con frame_skip."""
        rewards = []
        dones = []
        infos = []
        for i, (engine, act) in enumerate(zip(self.engines, actions)):
            if self.dones[i]:
                # env ya terminado, requiere reset externo pero devolvemos 0
                rewards.append(0.0)
                dones.append(True)
                infos.append({"won": engine.won, "steps": engine.step_count})
                continue
            total_r = 0.0
            done = False
            info = {}
            # frame_skip: primera acción ya cuenta, luego repite
            for k in range(self.frame_skip):
                r, d, inf = engine.step(act)
                total_r += r
                done = d
                info = inf
                if done:
                    break
            rewards.append(total_r)
            dones.append(done)
            infos.append(info)
            self.dones[i] = done
        return np.array(rewards, dtype=np.float32), np.array(dones, dtype=bool), infos

    def step_one(self, idx, action):
        return self.engines[idx].step(action)

    def num_active(self):
        return sum(1 for d in self.dones if not d)
