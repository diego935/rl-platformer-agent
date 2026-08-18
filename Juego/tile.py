import math
import pygame
from .settings import TILE_SIZE, TILE_COLOR, GOAL_COLOR

MORTAR = '#5A8AA8'
BRICK_ROW1 = [(0, 0, TILE_SIZE, TILE_SIZE // 3),
              (0, TILE_SIZE // 3, TILE_SIZE, TILE_SIZE // 3),
              (0, 2 * TILE_SIZE // 3, TILE_SIZE, TILE_SIZE // 3)]


class Tile(pygame.sprite.Sprite):
    def __init__(self, pos, *groups):
        super().__init__(*groups)
        self.image = pygame.Surface((TILE_SIZE, TILE_SIZE))
        self.image.fill(TILE_COLOR)
        mortar = pygame.Color(MORTAR)
        hs = TILE_SIZE // 2
        qs = TILE_SIZE // 4
        pygame.draw.line(self.image, mortar, (0, hs - 1), (TILE_SIZE, hs - 1), 2)
        pygame.draw.line(self.image, mortar, (qs, 0), (qs, hs), 2)
        pygame.draw.line(self.image, mortar, (3 * qs, 0), (3 * qs, hs), 2)
        pygame.draw.line(self.image, mortar, (hs - qs // 2, hs), (hs - qs // 2, TILE_SIZE), 2)
        pygame.draw.line(self.image, mortar, (hs + qs // 2, hs), (hs + qs // 2, TILE_SIZE), 2)
        self.rect = self.image.get_rect(topleft=pos)


class Goal(pygame.sprite.Sprite):
    def __init__(self, pos, *groups):
        super().__init__(*groups)
        self.image = pygame.Surface((TILE_SIZE, TILE_SIZE), pygame.SRCALPHA)
        cx, cy = TILE_SIZE // 2, TILE_SIZE // 2
        points = []
        for i in range(10):
            angle = i * math.pi / 5 - math.pi / 2
            r = TILE_SIZE * 0.45 if i % 2 == 0 else TILE_SIZE * 0.2
            points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
        pygame.draw.polygon(self.image, pygame.Color(GOAL_COLOR), points)
        glow = pygame.Color(GOAL_COLOR)
        glow.a = 60
        pygame.draw.polygon(self.image, glow, points, 6)
        self.rect = self.image.get_rect(topleft=pos)
