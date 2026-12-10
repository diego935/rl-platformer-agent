import numpy as np
import pygame
from Juego.settings import SCREEN_WIDTH, SCREEN_HEIGHT, BG_COLOR, MAP_WIDTH, MAP_HEIGHT, GOAL_X


def get_pixels(level):
    surf = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
    surf.fill(pygame.Color(BG_COLOR))
    offset = level.get_camera_offset()
    for sprite in level.all_sprites:
        surf.blit(sprite.image, sprite.rect.topleft - offset)
    return np.array(pygame.surfarray.array3d(surf))


def get_state(engine):
    player = engine.player
    if not player or engine.done:
        return np.zeros(7, dtype=np.float32)
    return np.array([
        player.rect.x / MAP_WIDTH,
        player.rect.y / MAP_HEIGHT,
        player.direction.x,
        player.direction.y / 20.0,
        float(player.on_floor),
        (GOAL_X - player.rect.x) / MAP_WIDTH,
        engine.step_count / engine.max_steps,
    ], dtype=np.float32)
