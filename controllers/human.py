import sys
import pygame
from Juego.action_state import ActionState


class HumanController:
    def __init__(self):
        self.quit_requested = False

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit_requested = True

    def get_action(self):
        self.handle_events()
        keys = pygame.key.get_pressed()
        return ActionState(
            left=keys[pygame.K_LEFT],
            right=keys[pygame.K_RIGHT],
            jump=keys[pygame.K_SPACE],
        )

    def reset(self):
        self.quit_requested = False
