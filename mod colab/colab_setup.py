"""Setup para Colab T4 - ejecutar como !python colab_setup.py
- Monta Drive, verifica GPU, instala deps si faltan
"""
import sys, subprocess, pathlib

def run(cmd): 
    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=False)

print("=== Colab T4 Setup MarioIA ===")
try:
    import google.colab
    from google.colab import drive
    print("[Drive] Montando /content/drive ...")
    drive.mount("/content/drive")
    print("[Drive] OK", pathlib.Path("/content/drive/MyDrive").exists())
except Exception as e:
    print(f"[Drive] skip (no Colab?): {e}")

print("\n[GPU] nvidia-smi:")
run("nvidia-smi 2>&1 | head -n 20")

import torch
print(f"\n[torch] {torch.__version__} cuda:{torch.version.cuda} avail:{torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    print(torch.cuda.get_device_properties(0))
    print("cap", torch.cuda.get_device_capability(0))
else:
    print("WARNING: CUDA no disponible -> revisa Entorno > T4 GPU")

# deps
run("pip -q install pygame opencv-python 2>&1 | tail -n 5")
print("\n[Check] agente forward vectorizado:")
sys.path.insert(0, "agents")
from agente_CNN import Agente_CNN
m=Agente_CNN()
import torch as t
print("fc1", m.fc1.in_features, "-> debe ser 1200")
print("forward 32", m(t.randn(32,4,72,128)).shape)

print("\nListo. Ejecuta:\n  !python agents/agente_CNN.py --train --num-envs 32 --rollout 128\n  # o sin video para max rendimiento: --no-record --no-compile si falla compile")
