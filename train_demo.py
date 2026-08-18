import os
os.environ['SDL_VIDEODRIVER'] = 'dummy'
import pygame
pygame.init()

import numpy as np
from env.env import GameEnv

env = GameEnv(obs_type='state')
EPISODES = 5
MAX_STEPS = 500

for ep in range(EPISODES):
    obs = env.reset()
    total_reward = 0
    for step in range(MAX_STEPS):
        action = np.random.rand(3) > 0.5
        obs, reward, done, info = env.step(action.astype(float))
        total_reward += reward
        if done:
            break
    status = "WON" if info.get('won') else "LOST"
    print(f"Episode {ep+1}: {status} | Steps: {step+1} | Reward: {total_reward:.1f}")

print("\nTraining demo complete.")
