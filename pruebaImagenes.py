from PIL import Image, ImageDraw
import numpy as np
# si ya es ndarray, no hace falta


from env.env import GameEnv
from Juego.engine import Engine
motor = Engine()
hitboxes = motor.get_hitboxes()
print(hitboxes)
env = GameEnv(obs_type='pixels')

print (env._get_observation())
print (type(env._get_observation()))

arr = np.array(env._get_observation())   
img = Image.fromarray(arr.astype('uint8'), 'RGB')
img = img.rotate(-90, expand=True)
img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT) 
img = img.resize((128,72))
img.save("imagen.png")
img.show()



data = hitboxes  # pega aquí tu dict

max_x = max(
    [t["x"] + t["w"] for t in data["tiles"]] +
    [e["x"] + e["w"] for e in data["enemies"]] +
    [data["player"]["x"] + data["player"]["w"]] +
    ([data["goal"]["x"] + data["goal"]["w"]] if data["goal"] else [])
)

max_y = max(
    [t["y"] + t["h"] for t in data["tiles"]] +
    [e["y"] + e["h"] for e in data["enemies"]] +
    [data["player"]["y"] + data["player"]["h"]] +
    ([data["goal"]["y"] + data["goal"]["h"]] if data["goal"] else [])
)

img = Image.new("RGB", (max_x, max_y), (0, 0, 0))
draw = ImageDraw.Draw(img)

def draw_rect(obj, color):
    x, y, w, h = obj["x"], obj["y"], obj["w"], obj["h"]
    draw.rectangle([x, y, x + w, y + h], fill=color)

for t in data["tiles"]:
    draw_rect(t, (120, 120, 120))

for e in data["enemies"]:
    draw_rect(e, (255, 0, 0))

draw_rect(data["player"], (0, 128, 255))

if data["goal"] is not None:
    draw_rect(data["goal"], (0, 255, 0))

img.save("mapa_hitboxes.png")
img.show()
