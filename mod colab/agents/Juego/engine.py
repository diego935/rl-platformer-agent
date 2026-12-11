import numpy as np
import pygame
from env.reward import RewardFunction

from .level import Level
from .settings import (
    BG_COLOR,
    DEATH_Y,
    GOAL_X,
    JUMP_SPEED,
    MAP_HEIGHT,
    MAP_WIDTH,
    MAX_STEPS,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    TILE_SIZE,
)


class Engine:
    def __init__(self, level_data=None, max_steps=None):
        self.level = Level(level_data)
        self.player = self.level.player
        self.goal = self.level.goal
        self.done = False
        self.won = False
        self.step_count = 0
        self.kills = 0
        self.max_steps = MAX_STEPS if max_steps is None else max_steps
        self.reward_fn = RewardFunction()
        self.reward_fn.reset(self.player.rect.x if self.player else None)

    def reset(self):
        self.level.reset()
        self.player = self.level.player
        self.goal = self.level.goal
        self.done = False
        self.won = False
        self.step_count = 0
        self.kills = 0
        self.reward_fn.reset(self.player.rect.x if self.player else None)

    def step(self, action):
        if self.done:
            return 0, True, {"won": self.won}

        self.step_count += 1

        self.player.apply_action(action)
        self.player.update()

        self.level.update_enemies()

        result, enemy = self.player.check_enemy_collision(self.level.enemy_sprites)
        if result == "stomp":
            enemy.stomp()
            self.kills += 1
            self.player.direction.y = -JUMP_SPEED * 0.6
        elif result == "hit":
            self.done = True
            self.won = False

        if self.player.rect.top > DEATH_Y:
            self.done = True
            self.won = False

        if not self.done and self.goal and self.player.rect.colliderect(self.goal.rect):
            self.done = True
            self.won = True

        if self.step_count >= self.max_steps:
            self.done = True

        reward = self.reward_fn.calc(self)

        return (
            reward,
            self.done,
            {"won": self.won, "steps": self.step_count, "kills": self.kills},
        )

    def get_pixels(self):
        surf = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        surf.fill(pygame.Color(BG_COLOR))
        offset = self.level.get_camera_offset()
        for sprite in self.level.all_sprites:
            surf.blit(sprite.image, sprite.rect.topleft - offset)
        return np.array(pygame.surfarray.array3d(surf))

    def get_obs_fast(self, width: int = 128, height: int = 72) -> np.ndarray:
        """Renderiza directo a (height, width) uint8 grayscale sin Pygame 720p."""
        obs = np.full((height, width), 12, dtype=np.uint8)
        offset = self.level.get_camera_offset()
        ox, oy = offset.x, offset.y
        sx = width / SCREEN_WIDTH
        sy = height / SCREEN_HEIGHT

        def draw_rect(rect, val):
            x0 = int((rect.left - ox) * sx)
            x1 = int((rect.right - ox) * sx)
            if x1 <= 0 or x0 >= width:
                return
            y0 = int((rect.top - oy) * sy)
            y1 = int((rect.bottom - oy) * sy)
            if y1 <= 0 or y0 >= height:
                return
            x0 = max(0, x0)
            y0 = max(0, y0)
            x1 = min(width, max(x0 + 1, x1))
            y1 = min(height, max(y0 + 1, y1))
            obs[y0:y1, x0:x1] = val

        for tile in self.level.collision_sprites:
            draw_rect(tile.rect, 185)
        for enemy in self.level.enemy_sprites:
            if enemy.alive:
                draw_rect(enemy.rect, 115)
        if self.goal:
            draw_rect(self.goal.rect, 225)
        if self.player:
            draw_rect(self.player.rect, 255)
        return obs

    def get_state(self):
        if not self.player or self.done:
            return np.zeros(7, dtype=np.float32)
        return np.array(
            [
                self.player.rect.x / MAP_WIDTH,
                self.player.rect.y / MAP_HEIGHT,
                self.player.direction.x,
                self.player.direction.y / 20.0,
                float(self.player.on_floor),
                ((self.goal.rect.x if self.goal else GOAL_X) - self.player.rect.x) / MAP_WIDTH,
                self.step_count / self.max_steps,
            ],
            dtype=np.float32,
        )

    def get_hitboxes(self):
        offset = self.level.get_camera_offset()
        ox, oy = offset.x, offset.y

        def visible(rect):
            return (
                rect.right > ox
                and rect.left < ox + SCREEN_WIDTH
                and rect.bottom > oy
                and rect.top < oy + SCREEN_HEIGHT
            )

        def clip(rect):
            return {
                "x": int(rect.x - ox),
                "y": int(rect.y - oy),
                "w": rect.w,
                "h": rect.h,
            }

        tiles = [clip(t.rect) for t in self.level.collision_sprites if visible(t.rect)]
        enemies = []
        for e in self.level.enemy_sprites:
            if visible(e.rect):
                en = clip(e.rect)
                en["alive"] = e.alive
                enemies.append(en)

        return {
            "player": clip(self.player.rect)
            if self.player and visible(self.player.rect)
            else None,
            "goal": clip(self.goal.rect)
            if self.goal and visible(self.goal.rect)
            else None,
            "tiles": tiles,
            "enemies": enemies,
        }

    def check_death(self):
        return self.player and self.player.rect.top > DEATH_Y

    def check_goal(self):
        return (
            self.goal and self.player and self.player.rect.colliderect(self.goal.rect)
        )
