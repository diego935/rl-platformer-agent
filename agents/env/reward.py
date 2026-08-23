from Juego.settings import FPS, MAX_STEPS

KILL_REWARD = 25
TIME_REWARD = 1
WIN_REWARD = 2000
BEFORE_TIME_REWARD = 5
FAIL_PUNISH = -2000


class RewardFunction:
    def __init__(self):
        self.prev_kills = 0

    def reset(self, start=0):
        self.prev_kills = start

    def calc(self, engine: Engine):
        reward = TIME_REWARD + (engine.kills - self.prev_kills) * KILL_REWARD
        self.prev_kills = engine.kills
        if engine.done:
            if engine.won:
                reward += (
                    WIN_REWARD
                    + (engine.max_steps - engine.step_count) * BEFORE_TIME_REWARD
                )
        return reward
