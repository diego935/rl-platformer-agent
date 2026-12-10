import pygame
from .settings import TILE_SIZE, ENEMY_SPEED, GRAVITY

BODY = '#C0392B'
HEAD = '#922B21'
WHITE = '#FFFFFF'
BLACK = '#000000'
FOOT = '#5D3A1A'
EYE_BROW = '#7F1D1D'


class Enemy(pygame.sprite.Sprite):
    def __init__(self, pos, collision_sprites, *groups):
        super().__init__(*groups)
        self.image = self._build_surface()
        self.rect = self.image.get_rect(topleft=pos)
        self.start_pos = pos

        self.direction = pygame.math.Vector2(-1, 0)
        self.speed = ENEMY_SPEED
        self.gravity = GRAVITY
        self.collision_sprites = collision_sprites
        self.on_floor = False
        self.alive = True

    def _build_surface(self):
        w, h = TILE_SIZE, TILE_SIZE
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        # Dome (head)
        pygame.draw.ellipse(surf, HEAD, (4, 4, w - 8, h // 2 + 4))
        # Body
        body_rect = pygame.Rect(6, h // 2 - 4, w - 12, h // 2 + 4)
        pygame.draw.rect(surf, BODY, body_rect)
        # Eyes (angry)
        pygame.draw.rect(surf, WHITE, (14, 18, 14, 12))
        pygame.draw.rect(surf, WHITE, (w - 28, 18, 14, 12))
        pygame.draw.circle(surf, BLACK, (21, 26), 3)
        pygame.draw.circle(surf, BLACK, (w - 21, 26), 3)
        # Eyebrows (angry)
        pygame.draw.line(surf, EYE_BROW, (12, 16), (22, 22), 3)
        pygame.draw.line(surf, EYE_BROW, (w - 12, 16), (w - 22, 22), 3)
        # Feet
        pygame.draw.rect(surf, FOOT, (8, h - 14, 18, 10))
        pygame.draw.rect(surf, FOOT, (w - 26, h - 14, 18, 10))
        # Outline
        pygame.draw.rect(surf, BLACK, surf.get_rect(), 1)
        return surf

    def update(self):
        if not self.alive:
            self.kill()
            return
        self.rect.x += self.direction.x * self.speed
        self._horizontal_collisions()
        self.direction.y += self.gravity
        self.rect.y += self.direction.y
        self._vertical_collisions()

    def _horizontal_collisions(self):
        for sprite in self.collision_sprites:
            if sprite.rect.colliderect(self.rect):
                if self.direction.x < 0:
                    self.rect.left = sprite.rect.right
                    self.direction.x = 1
                elif self.direction.x > 0:
                    self.rect.right = sprite.rect.left
                    self.direction.x = -1

    def _vertical_collisions(self):
        self.on_floor = False
        for sprite in self.collision_sprites:
            if sprite.rect.colliderect(self.rect):
                if self.direction.y > 0:
                    self.rect.bottom = sprite.rect.top
                    self.direction.y = 0
                    self.on_floor = True

    def stomp(self):
        self.alive = False

    def reset(self):
        self.alive = True
        self.rect.topleft = self.start_pos
        self.direction = pygame.math.Vector2(-1, 0)
        self.on_floor = False
