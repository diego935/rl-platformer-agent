from Juego.settings import FPS, MAX_STEPS

KILL_REWARD = 25


class RewardFunction:
    def __init__(self):
        self.prev_kills = 0

    def reset(self, start_x=None):
        self.prev_kills = 0

    def calculate(self, engine):
        reward = 1.0

        kills_now = engine.kills
        reward += (kills_now - self.prev_kills) * KILL_REWARD
        self.prev_kills = kills_now

        if engine.done:
            if engine.won:
                reward += 1000
                unused_seconds = (MAX_STEPS - engine.step_count) / FPS
                reward += 3 * max(0, unused_seconds)
            else:
                reward -= 400

        return reward
