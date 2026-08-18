import pygame
from .settings import TILE_SIZE, PLAYER_SPEED, GRAVITY, JUMP_SPEED

SKIN = '#F5CBA7'
SHIRT = '#3498DB'
PANTS = '#2C3E50'
WHITE = '#FFFFFF'
BLACK = '#000000'


class Player(pygame.sprite.Sprite):
    def __init__(self, pos, collision_sprites):
        super().__init__()
        self.image = self._build_surface()
        self.rect = self.image.get_rect(topleft=pos)
        self.start_pos = pos

        self.direction = pygame.math.Vector2()
        self.speed = PLAYER_SPEED
        self.gravity = GRAVITY
        self.jump_speed = JUMP_SPEED
        self.collision_sprites = collision_sprites
        self.on_floor = False

    def _build_surface(self):
        w, h = TILE_SIZE // 2, TILE_SIZE
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        # Head
        pygame.draw.circle(surf, SKIN, (w // 2, 12), 10)
        # Eyes
        pygame.draw.circle(surf, WHITE, (9, 10), 3)
        pygame.draw.circle(surf, WHITE, (w - 9, 10), 3)
        pygame.draw.circle(surf, BLACK, (9, 10), 1.5)
        pygame.draw.circle(surf, BLACK, (w - 9, 10), 1.5)
        # Body
        pygame.draw.rect(surf, SHIRT, (3, 22, w - 6, 24))
        # Arms
        pygame.draw.rect(surf, SHIRT, (0, 22, 3, 18))
        pygame.draw.rect(surf, SHIRT, (w - 3, 22, 3, 18))
        # Legs
        pygame.draw.rect(surf, PANTS, (3, 46, 9, 16))
        pygame.draw.rect(surf, PANTS, (w - 12, 46, 9, 16))
        # Shoes
        pygame.draw.rect(surf, '#8B4513', (2, 60, 11, 4))
        pygame.draw.rect(surf, '#8B4513', (w - 13, 60, 11, 4))
        return surf

    def apply_action(self, action):
        self.direction.x = 0
        if action.left:
            self.direction.x = -1
        elif action.right:
            self.direction.x = 1
        if action.jump and self.on_floor:
            self.direction.y = -self.jump_speed

    def horizontal_collisions(self):
        for sprite in self.collision_sprites:
            if sprite.rect.colliderect(self.rect):
                if self.direction.x < 0:
                    self.rect.left = sprite.rect.right
                if self.direction.x > 0:
                    self.rect.right = sprite.rect.left

    def vertical_collisions(self):
        for sprite in self.collision_sprites:
            if sprite.rect.colliderect(self.rect):
                if self.direction.y > 0:
                    self.rect.bottom = sprite.rect.top
                    self.direction.y = 0
                    self.on_floor = True
                if self.direction.y < 0:
                    self.rect.top = sprite.rect.bottom
                    self.direction.y = 0
        if self.on_floor and self.direction.y != 0:
            self.on_floor = False

    def apply_gravity(self):
        self.direction.y += self.gravity
        self.rect.y += self.direction.y

    def update(self):
        self.rect.x += self.direction.x * self.speed
        self.horizontal_collisions()
        self.apply_gravity()
        self.vertical_collisions()

    def check_enemy_collision(self, enemy_sprites):
        for enemy in enemy_sprites:
            if not enemy.alive:
                continue
            if self.rect.colliderect(enemy.rect):
                if self.direction.y > 0 and self.rect.bottom <= enemy.rect.centery:
                    return 'stomp', enemy
                return 'hit', enemy
        return None, None

    def reset(self, pos=None):
        pos = pos or self.start_pos
        self.rect.topleft = pos
        self.direction = pygame.math.Vector2()
        self.on_floor = False
