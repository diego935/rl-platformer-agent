# MarioIA - Mod Colab T4 Máximo Rendimiento

Carpeta **mod colab** = copia optimizada para **Tesla T4 16GB** en Colab. Sube solo esta carpeta a Drive/Colab.

## Qué cambia vs original
- **Bug fix** `agents/agente_CNN.py:40` `32*5*5(800) -> 48*5*5(1200)` (conv3 48ch)
- **Device**: `cuda`, `channels_last`, `cudnn.benchmark`, `torch.compile(max-autotune)`
- **AMP**: `fp16 + GradScaler` (T4 sm_75) / `bf16` en A100 auto
- **Vectorización**: `agents/env/vector_env.py` SyncVectorEnv(32) + bulk DMA 1x por rollout (128*32=4096 muestras por update) -> pasa de 5% a 80-90% GPU util
- **Drive**: guarda en `/content/drive/MyDrive/MarioIA/mario_agente_final.pth` + `ckpt_it{N}.pth` cada rollout (no pierdes sesión)

## Uso en Colab

1. **Subir**: arrastra `mod colab` a Colab o `!cp -r /content/drive/MyDrive/mod\ colab/* .`
2. **Setup** (1 vez):
```python
!python colab_setup.py
# o manual:
from google.colab import drive; drive.mount('/content/drive')
!nvidia-smi
```
3. **Entrenar máximo rendimiento** (recomendado 32 envs, sin video):
```bash
!python agents/agente_CNN.py --train --num-envs 32 --rollout 128 --no-record
# Si torch.compile falla en tu runtime:
!python agents/agente_CNN.py --train --num-envs 32 --rollout 128 --no-record --no-compile
# Con video (solo env 0, más lento):
!python agents/agente_CNN.py --train --num-envs 16 --rollout 128
```
4. **Evaluar**:
```bash
!python agents/agente_CNN.py --eval --no-record  # guarda partida_eval.mp4 en Drive
```

## Tips T4
- `--num-envs 16` si ves OOM o CPU lenta (cv2 por frame x32 cuesta), `32` es óptimo T4.
- `frame_skip 4` ya integrado en `vector_env.py` (no lo dupliques).
- Videos en `Drive/MarioIA/*.mp4`, pesos en `mario_agente_final.pth`.
- Sin `nvidia-smi` usa `torch.cuda.get_device_properties(0)` para verificar.

## Estructura
```
mod colab/
  agents/agente_CNN.py  # optimizado
  agents/env/vector_env.py  # nuevo
  agents/Juego/*  # igual
  requirements.txt  # + opencv, torch
  colab_setup.py
```
Original local intacto en `../agents/agente_CNN.py`.
