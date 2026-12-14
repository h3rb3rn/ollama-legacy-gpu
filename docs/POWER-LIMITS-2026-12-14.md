# Minimum power limit on every GPU (measured 2026-12-14)

**Tip:** on inference hosts with many older GPUs, set every GPU to the lowest power limit the
driver allows. It lowers the peak draw and the heat on the cards at a moderate loss of compute.
It does not lower idle draw.

## Install (persistent across reboots)

```bash
sudo install -m 755 scripts/host/gpu-min-power.sh /usr/local/sbin/gpu-min-power.sh
sudo install -m 644 scripts/host/gpu-min-power.service /etc/systemd/system/gpu-min-power.service
sudo systemctl daemon-reload
sudo systemctl enable --now gpu-min-power.service
nvidia-smi --query-gpu=name,power.limit,power.min_limit --format=csv
```

The script reads each GPU's own minimum (`power.min_limit`), so it works on mixed hosts.
Disable older power-limit units first, otherwise they can override it.

Undo: `sudo systemctl disable gpu-min-power.service`, then reboot (the limits fall back to the
default).

| GPU | Default | Minimum |
|---|---|---|
| Tesla M10 (per GPU) | 53 W | 26.5 W |
| Tesla M60 (per GPU) | 150 W | 112.5 W |
| Tesla K80 (per GPU) | 149 W | 100 W |
| P106-100 | 120 W | 60 W |
| GTX 1060 6GB | 120 W | 60 W |
| RTX 2060 12GB | 184 W | 125 W |
| RTX 3060 | 170 W | 100 W |

Board partners ship different values; `nvidia-smi` is authoritative.

## Method

- Synthetic FMA compute load on all GPUs of a host at once, one process per GPU; 20 s idle,
  then 45 s of samples under load, every 2 s.
- **This is not LLM inference.** Token rates can change differently; the throughput column is
  the synthetic compute rate (GFLOP/s summed over the GPUs).
- Three figures: minimum / mean / maximum, in watts, summed over all GPUs (`nvidia-smi`).
  Server figures come from the BMC (`ipmitool dcmi power reading`), wall figures from a
  metering socket.

## Results

### 12 × Tesla M10 (53 W → 26.5 W per GPU)

| | before | after |
|---|---|---|
| Sum of limits | 636 W | 318 W |
| GPUs idle (min/mean/max) | 203 / 203 / 203 | 102 / 152 / 207 |
| GPUs under load | 446 / 450 / 453 | 314 / 315 / 316 |
| Server (BMC) idle | 183 / 228 / 253 | 147 / 208 / 266 |
| Server (BMC) under load | 519 / 527 / 533 | 385 / 387 / 389 |
| Compute | 16520 | 13205 (−20 %) |

Under load: GPUs −135 W (−30 %), server −140 W (−27 %). The idle samples after the change were
taken right after the service restart and scatter; they are no evidence of an idle saving.

### Mixed host: 3 × RTX 2060, 2 × RTX 3060, GTX 1060, 2 × M60, 4 × M10

| | before | after |
|---|---|---|
| Sum of limits | 1207 W | 966 W |
| GPUs idle (min/mean/max) | 181 / 182 / 182 | 184 / 186 / 188 |
| GPUs under load | 1017 / 1035 / 1051 | 905 / 921 / 933 |
| Server (BMC) idle | 251 / 256 / 264 | 271 / 279 / 291 |
| Server (BMC) under load | 1147 / 1169 / 1192 | 1047 / 1057 / 1065 |
| Compute | 67478 | 64325 (−5 %) |

| GPU type | mean W per GPU under load | compute |
|---|---|---|
| RTX 2060 | 132 → 123 | −3 % |
| RTX 3060 | 113 → 100 | −4 % |
| Tesla M60 | 94 → 94 (already at its minimum) | ±0 % |
| Tesla M10 | 37 → 26 | −20 % |
| GTX 1060 | 77 → 61 | −7 % |

### 4 × Tesla M10 as eGPU (27–38 W → 26.5 W per GPU)

| | before | after |
|---|---|---|
| Sum of limits | 124 W | 106 W |
| GPUs idle (min/mean/max) | 33 / 33 / 33 | 33 / 33 / 34 |
| GPUs under load | 121 / 122 / 123 | 104 / 105 / 106 |
| At the wall under load | 160–161 | 139–141 |
| Compute | 5060 | 4565 (−10 %) |

This host was already partly limited before.

### 2 × Tesla K80 GPUs (one card), 137 W with auto boost → 100 W at fixed 562 MHz

| | before | after |
|---|---|---|
| Sum of limits (2 GPUs) | 274 W | 200 W |
| GPUs idle (min/mean/max) | 56 / 57 / 57 | 56 / 57 / 58 |
| GPUs under load | 262 / 265 / 267 | 180 / 181 / 182 |
| Compute | 6172 | 4093 (−34 %) |

Under load −84 W (−32 %), but compute falls by a third: **on K80 this is not a moderate loss.**
The cost comes with the fixed application clock. It is set because one card of ours failed
under load with auto boost enabled and has been stable at 562 MHz / 100 W since (four GPUs,
15 minutes of `qwen3.6:35b` with a 262144 context, no Xid). If your card is healthy, try the
100 W limit alone and leave auto boost on.

```bash
sudo nvidia-smi -i <K80 UUIDs> --auto-boost-default=0
sudo nvidia-smi -i <K80 UUIDs> -ac 2505,562
```
