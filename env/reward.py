from Juego.settings import FPS, MAX_STEPS

KILL_REWARD = 25
TIME_REWARD = 1
WIN_REWARD = 1000
BEFORE_TIME_REWARD = 3
FAIL_PUNISH = -400


class RewardFunction:
    def __init__(self):
        self.prev_kills = 0

    def reset(self, start=0):
        self.prev_kills = start

    def calc(self, engine: Engine):
        reward = TIME_REWARD + (engine.kills - self.prev_kills) * KILL_REWARD

        if engine.done:
            if engine.won:
                reward += WIN_REWARD
        return reward
