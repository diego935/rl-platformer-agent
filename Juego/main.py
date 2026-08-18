import pygame
import sys
from .settings import SCREEN_WIDTH, SCREEN_HEIGHT, FPS
from .engine import Engine
from .renderer import Renderer
from controllers.human import HumanController


def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption('MarioIA - Platformer')

    engine = Engine()
    controller = HumanController()
    renderer = Renderer(screen)

    while not controller.quit_requested:
        action = controller.get_action()

        if not engine.done:
            reward, done, info = engine.step(action)
            if done:
                status = "WIN" if info['won'] else "LOSE"
                print(f"[{status}] Reward: {reward:.1f} | Steps: {info['steps']}")
        else:
            controller.handle_events()
            keys = pygame.key.get_pressed()
            if keys[pygame.K_r]:
                engine.reset()
                print("Game reset. Press R to restart.")

        renderer.draw(engine.level, engine.level.get_camera_offset())

        if engine.done and renderer.font is not None:
            text = renderer.font.render(
                "Press R to restart",
                True,
                (255, 255, 255),
            )
            screen.blit(text, (SCREEN_WIDTH // 2 - 100, SCREEN_HEIGHT // 2))

        pygame.display.flip()
        renderer.tick()

    pygame.quit()
    sys.exit()


if __name__ == '__main__':
    main()
