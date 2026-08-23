# RL Eficiente: Desacoplar Simulación (CPU) de Entrenamiento (GPU)

> **Idea central:** toda la recolección de trayectorias ocurre en RAM de CPU con tensores preasignados. La transferencia a VRAM ocurre **una sola vez por rollout** como un bloque contiguo vía DMA. Esto maximiza throughput del bus PCIe y minimiza sincronizaciones CPU-GPU.

**Prerrequisitos del vault:** [[04 - Aprendizaje por Refuerzo]] (MDP, PPO/DQN), [[05 - Redes Neuronales y Deep Learning]] (backprop, optimizadores), [[Algoritmia y complejidad]] (modelo de costes, amortizado), Fundamentos de Computadores (CPU vs GPU, jerarquía de memoria, PCIe, latencia vs throughput).

---

## 0. Por qué `tensor.to(device)` por frame te mata el rendimiento

### 0.1 Arquitectura heterogénea: no hay memoria unificada

CPU y GPU tienen espacios físicos separados:
* **RAM (host):** DDR4/5, ~50-80 GB/s, latencia ~80ns, gestionada por MMU del SO, paginable.
* **VRAM (device):** HBM/GDDR6, ~500-1000 GB/s, latencia ~400ns pero ancho enorme, gestionada por driver CUDA.
* **Interconexión:** bus PCIe 4.0 x16 = 32 GB/s teóricos (16 GT/s por lane, 128b/130b), PCIe 5.0 x16 = 64 GB/s. Unidireccional ~16 GB/s en Gen4. **No es coherente**: requiere copia explícita vía motor DMA del controlador PCIe.

`tensor.to("cuda")` no es un cast: es `cudaMemcpyAsync` + sincronización + cambio de allocator.

### 0.2 Coste real de una transferencia pequeña

Una llamada `.to(device)` descompone en:

1. **Kernel launch overhead:** ~5-15 µs en lanzar el DMA al *command queue* de CUDA. Requiere pasar por driver, validar stream, hacer *page pinning* si la memoria no es pinned.
2. **Sincronización implícita:** si no usas `non_blocking=True`, el host hace `cudaStreamSynchronize` → bloquea el thread de Python (GIL) hasta que el DMA termina. El pipeline CPU queda vacío.
3. **Bounce buffer si no es pinned:** si el tensor está en memoria paginable (default de PyTorch CPU), el driver debe copiar primero a un buffer intermedio *page-locked* (pinned) interno → doble copia en RAM + syscall `mlock`.

Modelo de coste por transferencia:

```
T_transfer(N) = T_launch + N / BW_pcie
```

* `T_launch` ≈ 10 µs (constante, dominante para N pequeño)
* `BW_pcie` ≈ 16 GB/s (Gen4 unidireccional)

Ejemplo MarioIA state-based:
* Obs = 7×float32 = 28 bytes por env. Con `num_envs=4` → 112 bytes por step.
* `T_transfer(112 B) ≈ 10 µs + 0.007 µs ≈ 10 µs`. El 99.9% es overhead.
* Si haces 128 steps × 512 rollouts = 65536 transfers → **655 ms solo en overhead**, sin contar que la GPU está idle esperando.

Con transferencia masiva:
* Rollout = 128×4×7 float32 = 14 KB. Una sola `T_transfer(14KB) ≈ 10 µs + 0.9 µs ≈ 10.9 µs`. Mismo overhead pero **amortizado sobre 512 muestras**. Speedup ≈ 512× en overhead.

Para píxeles 84×84×4 uint8 ≈ 28 KB por obs, 4 envs×128 steps ≈ 14 MB → `T ≈ 10 µs + 875 µs ≈ 0.88 ms`. Sigue dominado por ancho de banda, pero es una sola sincronización vs 512.

**Conclusión formal:** `k` transfers de tamaño `N/k` cuestan `k·T_launch + N/BW`. Una transfer de `N` cuesta `T_launch + N/BW`. El factor de mejora tiende a `k` cuando `N/BW << T_launch` (régimen de latencia), que es exactamente el caso de RL con obs pequeñas.

### 0.3 Por qué no inferir en GPU durante el rollout (en general)

Durante la recolección necesitas `π(a|s)` para cada step. Dos opciones:

* **Inferencia en CPU:** evitas toda transferencia en el loop. Válido si la política es pequeña (MLP 7→128→128→6, ~33K params). Forward CPU ≈ 5-10 µs, comparable al step del env. No satura.
* **Inferencia en GPU por step:** cada step harías `obs_cpu → GPU → forward → action_gpu → CPU → env.step`. Son 2 transfers + 1 kernel por step → 20-30 µs de overhead por step, y rompes el batching (GPU rinde con batch grande, no con batch=4).

Regla: si `obs_dim` es pequeño y la red es MLP, deja la inferencia en CPU durante rollout o hazla batched cada `num_envs` obs pero **sin mover el rollout entero**. Para CNN pixel-based grande, sí compensa mover la inferencia a GPU pero batcheando `num_envs` a la vez y manteniendo el buffer en CPU.

---

## 1. Entornos Vectorizados con Gymnasium

### 1.1 Qué hacen `SyncVectorEnv` vs `AsyncVectorEnv`

```python
envs = gym.vector.SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(num_envs)])
obs, _ = envs.reset()  # obs.shape == (num_envs, *obs_shape)
obs, rew, term, trunc, info = envs.step(actions)  # actions.shape == (num_envs,)
```

* **`SyncVectorEnv`:** bucle `for env in envs: obs[i] = env.step(...)` en el **mismo proceso y thread**. Sin IPC, sin serialización, sin copia entre procesos. Overhead ≈ llamada Python. Ideal para envs ligeros (CartPole, MarioIA con Pygame) donde `env.step` cuesta ~50-200 µs. La vectorización aquí es **para amortizar el overhead de Python y para dar batches a la red**, no para paralelizar física pesada.

* **`AsyncVectorEnv`:** cada env vive en un `subprocess` (fork + Pipe). `step` hace `pipe.send(actions[i])` y `pipe.recv()` en paralelo. Hay **pickling + copia por pipe + context switch**. Si `env.step` es pesado (física 3D, simulador robótico >5ms), el paralelismo real oculta la latencia. Si es ligero, el overhead de IPC es mayor que el beneficio y es **más lento** que Sync.

Criterio: `T_env_step > T_ipc` (~0.5-1ms) → Async. Si no, Sync.

Ambos devuelven batch con `axis=0 == num_envs`. Esto permite `buffer[t] = obs` sin loop y `policy(obs_batch)` con una sola forward.

### 1.2 Por qué vectorizar acelera aunque sea Sync (secuencial)

1. **Menos llamadas Python por muestra:** 1 `envs.step(batch)` vs `num_envs` llamadas individuales → menos overhead de dispatch.
2. **Batch para inferencia:** `policy(obs_batch)` con `batch=32` usa GEMM eficiente (BLAS/MKL en CPU, o 1 kernel GPU) vs 32 forwards escalares. En CPU, MKL paraleliza por cores (SIMD+threads). En GPU, un kernel con `batch=32` satura SMs; con `batch=1` deja 95% de CUDA cores idle.
3. **Localidad de caché:** `obs` contiguo en `(num_envs, obs_dim)` cabe en L1/L2, vs accesos dispersos.

Complejidad: sin vectorizar, `T_rollout = rollout_steps * num_envs * (T_env + T_infer_1)`. Vectorizado: `T_rollout = rollout_steps * (T_env_batch + T_infer_batch)` donde `T_env_batch ≈ num_envs*T_env` pero `T_infer_batch << num_envs*T_infer_1` por SIMD.

---

## 2. Búferes Preasignados en CPU

### 2.1 El problema de alocar por frame

Tu código original ingenuo:

```python
for t in range(rollout_steps):
    buffer_obs[t] = torch.tensor(obs)  # MAL
```

`torch.tensor(obs)` hace: `malloc` + `memcpy` + crear `Tensor` object + registrar para GC. Cada iteración genera un objeto Python que el GC debe traquear. Con `rollout_steps=128, num_envs=32` → 4096 alocs por rollout, ~100K por segundo. GC de Python dispara `collect()` marcando generaciones, pausas de ms.

Además `torch.tensor` **siempre copia**. Si `obs` es `np.ndarray`, copia 2× (numpy→tensor).

### 2.2 Solución: prealocar y vistas zero-copy

```python
# Una sola alocación contigua, page-aligned, en RAM
obs_shape = envs.single_observation_space.shape  # ej. (7,)
buffer_obs = torch.zeros((rollout_steps, num_envs) + obs_shape, dtype=torch.float32)
# Opcional pero crítico para transfer rápida: pinned
buffer_obs = torch.zeros((rollout_steps, num_envs) + obs_shape, dtype=torch.float32, pin_memory=True)
```

* `torch.zeros(..., pin_memory=True)` hace `cudaHostAlloc` / `mlock` → memoria page-locked. El DMA puede leer directamente sin bounce buffer. Permite `non_blocking=True` en `.to(device)`.

Dentro del loop, **no alocar**:

```python
# Correcto: copia in-place al slice prealocado, sin nuevo tensor
buffer_obs[t].copy_(torch.from_numpy(obs))
# o directo:
buffer_obs[t] = torch.from_numpy(obs)  # from_numpy es zero-copy (comparte buffer), luego la asignación copia al slice
```

`torch.from_numpy(ndarray)` no copia: crea un `Tensor` que **comparte el mismo puntero** que el `ndarray` (mismo `data_ptr`). Es O(1) y sin GC pressure. Requiere que el ndarray sea contiguo y dtype compatible.

Si el env ya devuelve `torch.Tensor` en CPU, usa `.copy_` directo.

**Coste amortizado:** 1 alocación de `N*D` floats al inicio vs `N` alocs de `D` floats → de O(N) syscalls a O(1). En términos de [[Algoritmia y complejidad]]: coste amortizado por step pasa de `O(malloc)` a `O(1)` memcpy contiguo.

### 2.3 Dónde vive cada cosa

```
RAM CPU (pin_memory)          VRAM GPU
┌─────────────────┐           ┌──────────────┐
│ buffer_obs      │── DMA ──▶ │ tensor_gpu   │
│ buffer_act      │  (1×)     │              │
│ buffer_rew      │           │  forward/    │
│ buffer_done     │           │  backward    │
└─────────────────┘           └──────────────┘
         ▲
    envs.step()  (numpy, CPU)
```

Nada toca GPU hasta que el rollout está completo.

---

## 3. Transferencia Masiva a VRAM: el salto crítico

### 3.1 Cómo hacerlo bien

```python
# Al finalizar recolección — UNA sola sincronización
device = torch.device("cuda")
# non_blocking=True solo funciona si el origen es pinned → DMA async en stream
tensor_obs_gpu = buffer_obs.to(device, non_blocking=True)
tensor_actions_gpu = buffer_actions.to(device, non_blocking=True)
# Si necesitas asegurar que la copia terminó antes del forward:
# torch.cuda.current_stream().synchronize()  # o deja que el siguiente kernel sincronice implícitamente
```

* `pin_memory=True` + `non_blocking=True` → `cudaMemcpyAsync` en el stream actual, sin bloquear el thread Python. El siguiente kernel (`model(tensor_gpu)`) se encola detrás del DMA en el mismo stream → orden garantizado, sin `synchronize()` explícito.
* Sin `pin_memory`, `non_blocking=True` es ignorado (fallback síncrono).
* `.to(device)` de un tensor contiguo grande usa **1 transacción PCIe burst** con máxima eficiencia (TLPs de 256-512 bytes, sin gaps). `k` transacciones pequeñas desperdician header de 20 bytes por TLP + credit stalls.

### 3.2 Streams y solapamiento (opcional avanzado)

Para ocultar la copia detrás de cómputo, usa doble buffering con 2 streams:

```python
stream_copy = torch.cuda.Stream()
stream_compute = torch.cuda.Stream()
# Rollout N se copia en stream_copy mientras rollout N-1 se entrena en stream_compute
with torch.cuda.stream(stream_copy):
    batch_gpu = batch_cpu.to(device, non_blocking=True)
```

En PPO on-policy esto rara vez hace falta porque recolección y entrenamiento son secuenciales por definición. En DQN off-policy con replay grande sí permite pipeline: un thread CPU muestrea del replay mientras GPU entrena.

### 3.3 Tamaño óptimo del bloque

No hay magia: cuanto más grande el bloque, mejor amortizas `T_launch`. Límite es VRAM y que el rollout no se vuelva tan grande que la política quede stale (on-policy). Valores típicos PPO:

* `num_envs=8..64`, `rollout_steps=128..2048` → batch `N = num_envs*rollout_steps = 1024..8192` transiciones.
* Para MarioIA state (7 floats) con `8*128=1024` → 28 KB. Sigue en régimen de latencia, pero 1 transfer vs 1024 es 1000× menos overhead.
* Para píxeles 84×84×4 con `8*128=1024` → 28 MB → ya en régimen de ancho de banda, el burst es eficiente.

---

## 4. Patrón Completo Corregido y Optimizado

Corrige 3 bugs del snippet del prompt:

1. `torch.tensor(obs)` → `torch.from_numpy(obs)` (zero-copy) o `torch.as_tensor(obs)`.
2. Falta `pin_memory` y `non_blocking`.
3. Falta manejo de `dones` y reshape para entrenamiento.

### 4.1 Rollout PPO-ready (on-policy) — Caso MarioIA state 7-dim

```python
import gymnasium as gym
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_envs = 16
rollout_steps = 128
obs_shape = (7,)          # MarioIA state
act_dim = 6               # 6 acciones discretas mapeadas

envs = gym.vector.SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(num_envs)])
# Para MarioIA: SyncVectorEnv([lambda: GameEnv(obs_type='state') for _ in range(num_envs)])

# --- Buffers en CPU, pinned, contiguos ---
buffer_obs      = torch.zeros((rollout_steps, num_envs) + obs_shape, dtype=torch.float32, pin_memory=True)
buffer_actions  = torch.zeros((rollout_steps, num_envs), dtype=torch.long, pin_memory=True)
buffer_rewards  = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, pin_memory=True)
buffer_dones    = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, pin_memory=True)
buffer_logprobs = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, pin_memory=True)
buffer_values   = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, pin_memory=True)

obs, _ = envs.reset()  # obs: np.ndarray (num_envs, 7)

# --- Recolección: 100% CPU ---
for t in range(rollout_steps):
    # Zero-copy view, luego copia in-place al buffer prealocado
    buffer_obs[t].copy_(torch.from_numpy(obs))

    with torch.no_grad():
        # Inferencia batched en CPU (o GPU si la red es grande, pero mantén el buffer en CPU)
        obs_t = torch.from_numpy(obs).float()  # (num_envs, 7) CPU
        logits, values = policy_cpu(obs_t)     # policy en CPU durante rollout
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()                # (num_envs,)
        logprobs = dist.log_prob(actions)

    buffer_actions[t].copy_(actions)
    buffer_logprobs[t].copy_(logprobs)
    buffer_values[t].copy_(values.squeeze())

    # Gym espera np.ndarray
    obs, rewards, terminations, truncations, infos = envs.step(actions.numpy())
    dones = terminations | truncations
    buffer_rewards[t].copy_(torch.from_numpy(rewards))
    buffer_dones[t].copy_(torch.from_numpy(dones.astype("float32")))

# --- Transferencia masiva: 1 kernel por buffer ---
# non_blocking solo si es pinned
obs_gpu      = buffer_obs.to(device, non_blocking=True)       # (T, N, 7) -> GPU
actions_gpu  = buffer_actions.to(device, non_blocking=True)
rewards_gpu  = buffer_rewards.to(device, non_blocking=True)
dones_gpu    = buffer_dones.to(device, non_blocking=True)
logprobs_gpu = buffer_logprobs.to(device, non_blocking=True)
values_gpu   = buffer_values.to(device, non_blocking=True)

# Aplanar para PPO: (T*N, ...)
obs_gpu = obs_gpu.reshape(-1, *obs_shape)  # (2048, 7) si T=128,N=16
# ... ventajas GAE y updates en GPU sin volver a CPU
```

**Nota PPO:** GAE y normalización de ventajas se hacen ya en GPU tras la transferencia, no antes.

### 4.2 Variante DQN off-policy (replay grande)

Para DQN el replay vive en CPU (puede ser 1M transiciones = GBs, no cabe en VRAM). El patrón es distinto:

```python
# Replay en CPU, pinned
replay_obs = torch.zeros((1_000_000, 7), dtype=torch.float32, pin_memory=True)

# Sampling: sample índices en CPU, gather, luego 1 transfer batched
idx = torch.randint(0, replay_size, (batch_size,))
batch_obs_cpu = replay_obs[idx]  # (B, 7) CPU, gather vectorizado
batch_obs_gpu = batch_obs_cpu.to(device, non_blocking=True)  # 1 transfer de B*7 floats
loss = dqn_update(batch_obs_gpu)
```

Nunca hagas `replay_obs.to(device)` entero ni `for s in batch: s.to(device)`.

### 4.3 Pixel-based (CNN) — añade `permute` y `pin_memory`

```python
# obs: (num_envs, 84, 84, 4) uint8 de FrameStack
buffer_obs = torch.zeros((rollout_steps, num_envs, 84, 84, 4), dtype=torch.uint8, pin_memory=True)
# ... en loop: buffer_obs[t].copy_(torch.from_numpy(obs))
# Transfer + cast + permute en GPU (más rápido que en CPU)
obs_gpu = buffer_obs.to(device, non_blocking=True).float().div_(255.0)  # (T,N,H,W,C)
obs_gpu = obs_gpu.permute(0, 1, 4, 2, 3).reshape(-1, 4, 84, 84)  # (T*N, C, H, W) NCHW para cuDNN
```

Mantener como `uint8` en CPU ahorra 4× RAM y 4× PCIe BW. El cast a float se hace en GPU donde es gratis (bandwidth VRAM >> PCIe).

---

## 5. Por qué funciona: modelo de costes

Sea `N = rollout_steps * num_envs`, `D = dim(obs)`, `B = N*D*sizeof(dtype)` bytes.

| Estrategia | # transfers | Bytes totales | Tiempo PCIe | # alocs |
|---|---|---|---|---|
| Frame-a-frame `.to(device)` por step | `N` | `B` | `N·T_launch + B/BW` | `N` |
| Bulk 1× al final | `1` | `B` | `1·T_launch + B/BW` | `1` |
| Bulk pinned + non_blocking | `1` async | `B` | `B/BW` (solapado) | `1` |

Speedup en tiempo PCIe ≈ `N` cuando `B/BW << N·T_launch` (caso state). Para píxeles `B` grande, el speedup tiende a `1` en bytes pero sigues ganando `N-1` sincronizaciones evitadas, que es donde Python se bloquea.

Añade coste GC: cada `torch.tensor()` → `O(1)` aloc + `O(log M)` bookkeeping GC. Prealocar → `O(1)` total.

---

## 6. Aplicado a MarioIA (tu caso)

* **State 7-dim:** usa `SyncVectorEnv` con `num_envs=16..32`. Tu `GameEnv` es ligero (Pygame + lógica simple), Sync es más rápido que Async. Buffer en `float32` pinned de `(128, num_envs, 7)`.
* **Inferir en CPU** durante rollout: la MLP de 2×128 es ~0.03ms en CPU vs 0.02ms en GPU + 0.02ms de transfers → no compensa GPU.
* **Entrenar en GPU:** 1 transfer de 14-28KB + 3-4 épocas PPO con `batch=256` en GPU → forward/backward a ~2 TFLOP/s efectivos vs ~50 GFLOP/s en CPU → 20-40× speedup en update.
* **Pixel 720p:** no transfieras 1280×720×3 por frame. Preprocesa en CPU a 84×84 grayscale (`cv2.resize` + `cvtColor`, ~0.3ms) y guarda `uint8`. El resize en GPU sería más rápido pero requiere la transfer del frame grande → pierdes lo ganado.

Estructura de directorios sugerida ya en `agents/` funciona con este patrón: `collect_rollout()` en CPU, `ppo_update()` en GPU.

---

## 7. Profiling: verifica que funciona

No asumas, mide.

```python
import torch, time
torch.cuda.synchronize()
t0 = time.perf_counter()
batch_gpu = buffer_obs.to(device, non_blocking=True)
torch.cuda.synchronize()
print(f"Transfer {batch_gpu.numel()*4/1e6:.2f} MB en {(time.perf_counter()-t0)*1e3:.2f} ms")

# Perf completo con PyTorch Profiler
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
    rollout_and_update()
prof.export_chrome_trace("trace.json")  # abrir en chrome://tracing
# Busca: muchos `cudaMemcpy` pequeños = mal; uno grande = bien; `cudaStreamSynchronize` bloqueante = mal
```

Si ves `cudaLaunchKernel` interleaved con `cudaMemcpy` por cada step, sigues en modo frame-a-frame.

---

## 8. Errores comunes

1.  **`torch.tensor(obs)` en el loop:** copia + aloc + GC. Usa `torch.from_numpy(obs)` o `torch.as_tensor(obs)`.
2.  **`buffer.to(device)` sin `pin_memory`:** `non_blocking` es no-op, pagas bounce buffer. Siempre `pin_memory=True` si vas a hacer bulk.
3.  **Hacer `.to(device)` dentro del `for t in range(rollout_steps)`:** vuelve al régimen de latencia. Solo al final.
4.  **`AsyncVectorEnv` para envs ligeros:** más lento que Sync por IPC. Mide `env.step` con `timeit` antes de elegir.
5.  **Mantener replay entero en GPU:** OOM. Replay en CPU, sample + 1 transfer batched.
6.  **Olvidar `obs = obs.astype(np.float32)` antes de `from_numpy`:** si es float64, el tensor será float64 → 2× PCIe BW y la red espera float32.
7.  **No hacer `contiguous()` antes de `.to(device)` si hiciste `permute` en CPU:** el DMA de un tensor no-contiguo hace gather lento. Haz permute en GPU tras la copia.

---

## 9. Checklist de implementación

- [ ] `SyncVectorEnv` con `num_envs` tal que `num_envs*rollout_steps >= 1024`
- [ ] Buffers `torch.zeros(..., pin_memory=True)` una sola vez al inicio
- [ ] Loop con `buffer[t].copy_(torch.from_numpy(obs))`, sin `torch.tensor`
- [ ] Inferencia batched: `policy(torch.from_numpy(obs_batch))` en CPU si MLP pequeña
- [ ] Fuera del loop: `buffer.to(device, non_blocking=True)` una vez por buffer
- [ ] `reshape(-1, ...)` en GPU y entrenar con `DataLoader` o índices en GPU
- [ ] `torch.cuda.synchronize()` solo para profiling, no en producción

---

## 10. Conexiones

* **[[04 - Aprendizaje por Refuerzo#5. Policy Gradient y PPO]]:** PPO es on-policy → el rollout masivo encaja natural (GAE sobre batch `T*N`). DQN es off-policy → replay + sampling batched (sección 4.2).
* **[[05 - Redes Neuronales y Deep Learning#3. Backpropagation]]:** el backward es donde GPU gana órdenes de magnitud (GEMM). Sin bulk transfer, el backward espera.
* **[[Algoritmia y complejidad]]:** coste amortizado `O(1)` por muestra vs `O(1)` con constante `T_launch` grande.
* **Fundamentos de Computadores (CPU vs GPU, PCIe):** latencia vs throughput, DMA, page-locked memory.
* **Práctica - MarioIA con RL:** reemplaza el loop secuencial de `train_dqn_state.py` por este patrón vectorizado para ganar 5-10× wall-clock en el mismo hardware.



| a | b |
|---|---|
| 1 | 2 |
| $(x,y)\in [0,1]\times[0,1]$ | test |


