# MarioIA

Motor de juego tipo plataforma en Pygame, modular y preparado para IA (CNN + genéticos).

## Estructura

```
├── Juego/              Motor del juego
│   ├── engine.py       step() / reset(), get_pixels() / get_state()
│   ├── player.py       Físicas, gravedad, colisiones
│   ├── tile.py         Tile y Goal sprites
│   ├── level.py        Carga de mapa, colisiones, cámara
│   ├── renderer.py     Render opcional
│   ├── action_state.py ActionState (única entrada de control)
│   ├── settings.py     Constantes y mapa
│   └── main.py         Entry point juego humano
├── controllers/        Controladores separados del motor
│   ├── human.py        Teclado → ActionState
│   └── ai_controller.py  Salida IA → ActionState
├── env/                Entorno IA estilo Gym
│   ├── env.py          GameEnv con step/reset
│   ├── observation.py  get_pixels() (CNN) / get_state() (genéticos)
│   └── reward.py       Reward function configurable
└── Logs/generations/
```

## Jugar como humano

```bash
python -m Juego.main
```

Controles: Flechas izquierda/derecha para mover, ESPACIO para saltar, R para reiniciar.

## Entrenar IA

```python
from env.env import GameEnv

env = GameEnv(obs_type='state')  # o 'pixels' para CNN
obs = env.reset()
obs, reward, done, info = env.step([1, 0, 0])  # [left, right, jump]
```

## Requisitos

- Python 3.10+
- pygame
- numpy
