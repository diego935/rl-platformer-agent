"""Niveles del juego.

Símbolos del mapa:
    X -> tile sólido / plataforma
    P -> posición inicial del jugador
    E -> enemigo

La meta no se dibuja en el mapa: el motor la coloca automáticamente
sobre el último tile sólido de la fila inferior, es decir, al final
del recorrido de cada nivel.

Todos los mapas miden 56x11 para respetar las dimensiones actuales
del motor sin modificarlo.

Los frames indicados en cada nivel son una estimación del tiempo
necesario para completarlo, ya con el 20% extra añadido.
"""

LEVELS = [
    # Pradera: nivel corto y sencillo.
    # ~604 frames para completarlo (~503 base + 20% extra).
    {
        "name": "Pradera",
        "max_steps": 604,
        "map": [
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                 XXXX                                   ',
            '        XXXX                                            ',
            '                      XXX                               ',
            ' P   E         E         E                              ',
            'XXXXXXXXXXXXX  XXXXXXXXXXXXX                            ',
        ],
    },

    # Canon: primer nivel con huecos y plataformas.
    # ~904 frames para completarlo (~753 base + 20% extra).
    {
        "name": "Canon",
        "max_steps": 904,
        "map": [
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '            XXXX         XXXXX                          ',
            '      XXX          XXX                                  ',
            '                                XXXX                    ',
            ' P  E            E      E      E                        ',
            'XXXXXXXXX   XXXXXXXXX   XXXXXXXXXXXXXX                  ',
        ],
    },

    # Ascenso: recorrido con plataformas a distintas alturas.
    # ~871 frames para completarlo (~726 base + 20% extra).
    {
        "name": "Ascenso",
        "max_steps": 871,
        "map": [
            '                                                        ',
            '                                                        ',
            '                       XXXXX                            ',
            '                                                        ',
            '                 XXXXX       XXXXX                      ',
            '                                                        ',
            '           XXXXX                   XXXXX                ',
            '                                                        ',
            '     XXXXX                                              ',
            ' P        E           E     E             E             ',
            'XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX            ',
        ],
    },

    # Fortaleza: más enemigos y varios huecos.
    # ~1218 frames para completarlo (~1015 base + 20% extra).
    {
        "name": "Fortaleza",
        "max_steps": 1218,
        "map": [
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                       XXXXX              XXXX          ',
            '     XXXX     XXXX                 XXXX                 ',
            ' P  E      E          E      E    E    E    E           ',
            'XXXXXXXXXXXXXXXXXX  XXXXXXXXXX  XXXXXXXX  XXXXX         ',
        ],
    },

    # Abismo: nivel largo con muchos huecos seguidos.
    # ~1242 frames para completarlo (~1035 base + 20% extra).
    {
        "name": "Abismo",
        "max_steps": 1242,
        "map": [
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                XXXXX             XXXXX                 ',
            '       XXXXX             XXXXX            XXXXX         ',
            ' P  E         E        E        E       E               ',
            'XXXXXXXX   XXXXXX   XXXXXX   XXXXXX   XXXXX  XX         ',
        ],
    },

    # Final: el nivel más largo y con más obstáculos.
    # ~1512 frames para completarlo (~1260 base + 20% extra).
    {
        "name": "Final",
        "max_steps": 1512,
        "map": [
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '                    XXXXX             XXXXX             ',
            '              XXXXX             XXXXX                   ',
            '        XXXXX             XXXXX                         ',
            ' P  E        E     E     E     E     E     EE           ',
            'XXXXXXXXX   XXX   XXX   XXX   XXX   XXX   XXXXX         ',
        ],
    },

    # Serpiente: laberinto en S, sin enemigos.
    # Subes por tres pasillos: derecha abajo, izquierda en medio
    # y derecha arriba. Al final caes a la cámara de la meta.
    # ~1550 frames para completarlo (~1292 base + 20% extra).
    {
        "name": "Serpiente",
        "max_steps": 1550,
        "map": [
            '                                                        ',
            '                                                        ',
            '                                                        ',
            '     XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX ',
            '                                                      X ',
            '  XX                                                  X ',
            '                                                      X ',
            '     XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX      X ',
            '                                                XXXXX X ',
            ' P                                                    X ',
            'XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX',
        ],
    },
]
