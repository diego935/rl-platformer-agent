import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LEVEL_MAP = [
    "                                                        ",
    "                                                       X",
    "                                                       X",
    "   P     E    E    E    E    E    E                    X",
    "XXXXX  XXXX  XXXX  XXXX  XXXX  XXXX      E XXXXX  XXX  X",
    "                                          X             ",
    "                                      X                 ",
    "                                  X                     ",
    "                              X                         ",
    " X        X  X         X   X      E   E        X        ",
    "XXXXXXXXXXX  XXXXXXXXXXX   XXXXXXXXXXXXXXXXXXXXXXXXXXXXX",
]

TILE_SIZE = 64
SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720

PLAYER_SPEED = 8
GRAVITY = 0.8
JUMP_SPEED = 16

ENEMY_SPEED = 3
ENEMY_COLOR = "#E74C3C"

FPS = 60
MAX_STEPS = 3000

BG_COLOR = "#060C17"
PLAYER_COLOR = "#C4F7FF"
TILE_COLOR = "#94D7F2"
GOAL_COLOR = "#FFD700"
DEATH_COLOR = "#FF4444"
TEXT_COLOR = "#FFFFFF"

MAP_WIDTH = len(LEVEL_MAP[0]) * TILE_SIZE
MAP_HEIGHT = len(LEVEL_MAP) * TILE_SIZE
GOAL_X = MAP_WIDTH - TILE_SIZE * 2
GOAL_Y = (len(LEVEL_MAP) - 2) * TILE_SIZE
DEATH_Y = MAP_HEIGHT + TILE_SIZE

LOGS_DIR = os.path.join(PROJECT_ROOT, "Logs", "generations")
