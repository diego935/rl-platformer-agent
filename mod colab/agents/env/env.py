import numpy as np
from Juego.engine import Engine
from Juego.action_state import ActionState
from env.observation import get_pixels, get_state
from env.reward import RewardFunction


class GameEnv:
    def __init__(self, obs_type='state', level_data=None, max_steps=None):
        self.engine = Engine(level_data, max_steps=max_steps)
        self.obs_type = obs_type
        self.reward_fn = RewardFunction()
        self.action_space = 3
        self.observation_space = self._get_obs_shape()

    def _get_obs_shape(self):
        if self.obs_type == 'pixels':
            return (84, 84, 3)
        return (7,)

    def step(self, action):
        if isinstance(action, ActionState):
            pass
        elif hasattr(action, '__len__'):
            action = ActionState(
                left=bool(action[0] > 0.5),
                right=bool(action[1] > 0.5),
                jump=bool(action[2] > 0.5),
            )
        else:
            action = ActionState.none()

        reward, done, info = self.engine.step(action)
        obs = self._get_observation()

        return obs, reward, done, info

    def reset(self):
        self.engine.reset()
        self.reward_fn.reset(
            self.engine.player.rect.x if self.engine.player else 0
        )
        return self._get_observation()

    def _get_observation(self):
        if self.obs_type == 'pixels':
            return get_pixels(self.engine.level)
        return get_state(self.engine)

    def close(self):
        pass

    def seed(self, seed=None):
        pass


class FrameStackEnv:
    def __init__(self, env, n_frames=4):
        self.env = env
        self.n_frames = n_frames
        self.frames = []

    def reset(self):
        obs = self.env.reset()
        self.frames = [obs] * self.n_frames
        return self._stack()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.frames.append(obs)
        self.frames = self.frames[-self.n_frames:]
        return self._stack(), reward, done, info

    def _stack(self):
        return np.concatenate(self.frames, axis=-1)
