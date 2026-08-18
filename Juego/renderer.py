import random
import pygame
from .settings import BG_COLOR, SCREEN_WIDTH, SCREEN_HEIGHT, FPS

CLOUD_COLOR = '#3A4A6B'
CLOUD_HIGHLIGHT = '#4A5A7B'


class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.font = self._load_font()
        self.clock = pygame.time.Clock()
        self.show_debug = False
        self.clouds = self._generate_clouds(12)

    def _load_font(self):
        # pygame.font depende de SDL_ttf, que puede no estar en el sistema.
        # Si falta, seguimos sin texto (no crashea).
        try:
            return pygame.font.Font(None, 36)
        except Exception:
            return None

    def _generate_clouds(self, count):
        clouds = []
        for _ in range(count):
            x = random.randint(0, 3200)
            y = random.randint(40, 280)
            w = random.randint(80, 160)
            h = random.randint(30, 60)
            clouds.append((x, y, w, h))
        return clouds

    def draw(self, level, camera_offset):
        self._draw_background(camera_offset)

        for sprite in level.all_sprites:
            offset_pos = sprite.rect.topleft - camera_offset
            self.screen.blit(sprite.image, offset_pos)

        if self.show_debug and level.player:
            self._draw_debug(level, camera_offset)

    def _draw_background(self, camera_offset):
        bg = pygame.Color(BG_COLOR)
        for y in range(SCREEN_HEIGHT):
            t = y / SCREEN_HEIGHT
            r = int(bg.r * (1 - t) + 20 * t)
            g = int(bg.g * (1 - t) + 35 * t)
            b = int(bg.b * (1 - t) + 60 * t)
            pygame.draw.line(self.screen, (r, g, b), (0, y), (SCREEN_WIDTH, y))

        scroll = int(camera_offset.x * 0.3)
        for cx, cy, cw, ch in self.clouds:
            sx = (cx - scroll) % (SCREEN_WIDTH + cw) - cw // 2
            sy = cy
            self._draw_cloud(sx, sy, cw, ch)

    def _draw_cloud(self, x, y, w, h):
        color = pygame.Color(CLOUD_COLOR)
        hl = pygame.Color(CLOUD_HIGHLIGHT)
        n = max(3, w // 25)
        for i in range(n):
            t = i / (n - 1)
            cx = int(x + w * (0.2 + 0.6 * t))
            cy = int(y + h * (0.3 + 0.2 * (1 - abs(t - 0.5) * 2)))
            r = int(h * (0.3 + 0.2 * (1 - abs(t - 0.5) * 2)))
            pygame.draw.circle(self.screen, hl, (cx - 2, cy - 2), r)
            pygame.draw.circle(self.screen, color, (cx, cy), r)

    def tick(self):
        self.clock.tick(FPS)

    def _draw_debug(self, level, camera_offset):
        if self.font is None:
            return
        player = level.player
        lines = [
            f"Pos: ({player.rect.x}, {player.rect.y})",
            f"Vel: ({player.direction.x:.2f}, {player.direction.y:.2f})",
            f"Floor: {player.on_floor}",
        ]
        y = 10
        for line in lines:
            text = self.font.render(line, True, (255, 255, 255))
            self.screen.blit(text, (10, y))
            y += 30
