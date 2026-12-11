from Juego.settings import FPS, MAX_STEPS, PLAYER_SPEED

KILL_REWARD = 10.0
TIME_REWARD = -0.15
WIN_REWARD = 150.0
BEFORE_TIME_REWARD = 0.05
RIGHT_REWARD = 0.8
PROGRESS_REWARD = 0.7
FAIL_PUNISH = -65.0


class RewardFunction:
    def __init__(self):
        self.prev_kills = 0
        self.prev_x = None
        self.max_x = None

    def reset(self, start_x=None):
        self.prev_kills = 0
        self.prev_x = start_x
        self.max_x = start_x

    def calc(self, engine):
        curr_x = engine.player.rect.x
        if self.prev_x is None:
            delta_x = 0.0
            progress_x = 0.0
            self.max_x = curr_x
        else:
            delta_x = (curr_x - self.prev_x) / PLAYER_SPEED
            if self.max_x is None:
                self.max_x = self.prev_x
            progress_x = max(0.0, curr_x - self.max_x) / PLAYER_SPEED
            if curr_x > self.max_x:
                self.max_x = curr_x
        self.prev_x = curr_x

        reward = (
            TIME_REWARD
            + (engine.kills - self.prev_kills) * KILL_REWARD
            + RIGHT_REWARD * delta_x
            + PROGRESS_REWARD * progress_x
        )
        self.prev_kills = engine.kills
        if engine.done:
            if engine.won:
                reward += (
                    WIN_REWARD
                    + (engine.max_steps - engine.step_count) * BEFORE_TIME_REWARD
                )
            else:
                reward += FAIL_PUNISH
        return reward
