from Juego.settings import FPS, MAX_STEPS, PLAYER_SPEED

KILL_REWARD = 5
TIME_REWARD = -0.1
WIN_REWARD = 1500
BEFORE_TIME_REWARD = 5
RIGHT_REWARD = 1
FAIL_PUNISH = -200


class RewardFunction:
    def __init__(self):
        self.prev_kills = 0
        self.prev_x = None

    def reset(self, start_x=None):
        self.prev_kills = 0
        self.prev_x = start_x

    def calc(self, engine):
        curr_x = engine.player.rect.x
        if self.prev_x is None:
            delta_x = 0.0
        else:
            delta_x = (curr_x - self.prev_x) / PLAYER_SPEED
        self.prev_x = curr_x

        reward = (
            TIME_REWARD
            + (engine.kills - self.prev_kills) * KILL_REWARD
            + RIGHT_REWARD * delta_x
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
