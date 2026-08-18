from PIL import Image, ImageDraw
import numpy as np
from env.env import GameEnv
from Juego.engine import Engine



class CNN(): 
    def __init__(self):
        self.motor = Engine()
        self.env = GameEnv(obs_type='pixels')


    def  get_Images(self): 
        """ Proporciona las imagenes sin aplicar ninguna RN, a efectos de contraste. 
        
        """
        arr = np.array(env._get_observation())   
        img = Image.fromarray(arr.astype('uint8'), 'RGB')
        img = img.rotate(-90, expand=True)
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT) 
        img.save("imagen.png")
        img.show()

        hitboxes = motor.get_hitboxes()
        data = hitboxes  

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


    def Cost_function(self, predicho, real): 
        """ 
        Diferencia de diccionarios. 
        Si falta uno ~ 
        Si la diferencia es de pocos píxeles ~ 
        
        por cada elemento del real: {'categoria': {x,y, anchura, altura  }}

        {
        'player': {'x': 192, 'y': 261, 'w': 32, 'h': 64}, 
        'goal': None, 
        'tiles': [{'x': 0, 'y': 325, 'w': 64, 'h': 64}, {'x': 64, 'y': 325, 'w': 64, 'h': 64}, {'x': 128, 'y': 325, 'w': 64, 'h': 64}, {'x': 192, 'y': 325, 'w': 64, 'h': 64}, {'x': 256, 'y': 325, 'w': 64, 'h': 64}, {'x': 448, 'y': 325, 'w': 64, 'h': 64}, {'x': 512, 'y': 
        
        coste = PLAYER: (x-x0 )^2 + (y-y0 )^2 + delta anchura, delta altura caudrados (si mismo número de players, si no +1000)


        """