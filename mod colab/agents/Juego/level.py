import pygame
from .settings import (
    LEVEL_MAP, TILE_SIZE, SCREEN_WIDTH, SCREEN_HEIGHT,
    MAP_WIDTH, MAP_HEIGHT
)
from .tile import Tile, Goal
from .player import Player
from .enemy import Enemy


class Level:
    def __init__(self, level_data=None):
        self.all_sprites = pygame.sprite.Group()
        self.collision_sprites = pygame.sprite.Group()
        self.enemy_sprites = pygame.sprite.Group()
        self.player = None
        self.goal = None
        self.current_offset = pygame.math.Vector2(0, 0)
        self.level_data = level_data or LEVEL_MAP
        self._load_level(self.level_data)

    def _load_level(self, map_data):
        for row_idx, row in enumerate(map_data):
            for col_idx, char in enumerate(row):
                x = col_idx * TILE_SIZE
                y = row_idx * TILE_SIZE
                if char == 'X':
                    Tile((x, y), self.all_sprites, self.collision_sprites)
                elif char == 'P':
                    self.player = Player((x, y), self.collision_sprites)
                    self.all_sprites.add(self.player)
                elif char == 'E':
                    enemy = Enemy((x, y), self.collision_sprites, self.all_sprites, self.enemy_sprites)

        goal_x = MAP_WIDTH - TILE_SIZE * 2
        goal_y = (len(map_data) - 2) * TILE_SIZE
        for row_idx in range(len(map_data) - 1, -1, -1):
            for col_idx in range(len(map_data[row_idx]) - 1, -1, -1):
                if map_data[row_idx][col_idx] == 'X':
                    goal_x = col_idx * TILE_SIZE
                    goal_y = (row_idx - 1) * TILE_SIZE
                    break
            else:
                continue
            break
        self.goal = Goal((goal_x, goal_y), self.all_sprites)

    def get_camera_offset(self):
        if not self.player:
            return pygame.math.Vector2(0, 0)

        target_x = self.player.rect.centerx - SCREEN_WIDTH // 2
        target_x += self.player.direction.x * 200

        target_y = self.player.rect.centery - SCREEN_HEIGHT // 2
        target_y = max(-100, min(target_y, 0))

        target_x = max(0, min(target_x, MAP_WIDTH - SCREEN_WIDTH))

        target = pygame.math.Vector2(target_x, target_y)
        self.current_offset += (target - self.current_offset) * 0.08

        return pygame.math.Vector2(self.current_offset)

    def update_enemies(self):
        self.enemy_sprites.update()
        for enemy in self.enemy_sprites:
            if enemy.rect.top > MAP_HEIGHT + TILE_SIZE:
                enemy.kill()

    def reset(self):
        self.all_sprites.empty()
        self.collision_sprites.empty()
        self.enemy_sprites.empty()
        self.player = None
        self.goal = None
        self.current_offset = pygame.math.Vector2(0, 0)
        self._load_level(self.level_data)
