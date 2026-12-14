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

Under load −84 W (−32 %), but compute falls by a third: **on K80 the 100 W minimum is not a
good setting.** At 100 W the card repeatedly drops its **memory clock** from 2505 to 324 MHz
under real LLM load, whatever the core clock is set to.

### K80: real model, one GPU (Llama 3.1 8B Q4_K_M, context 8192, mean of two runs)

| Limit and clock | prompt t/s | decode t/s | mean W | memory clock dropped |
|---|---|---|---|---|
| 100 W, fixed 562 MHz | 70 | 7.4 | 93 | yes |
| 100 W, auto boost | 73 | 8.1 | 98 | yes |
| **110 W, fixed 562 MHz** | 93 | 7.4 | 93 | never |
| 120 W, fixed 562 MHz | 93 | 7.4 | 93 | never |
| 110 W, auto boost | 103 | 8.7 | 107 | 1 % of samples |
| 120 W, auto boost | 112 | 9.2 | 117 | never |
| 130 W, auto boost | 119 | 9.6 | 128 | never |
| 137 W, auto boost | 125 | 9.9 | 132 | never |
| 149 W (default), auto boost | 128 | 10.1 | 144 | never |

**110 W is the lowest limit we measured at which the memory clock stays up:** with a fixed
562 MHz it costs no more power on average than 100 W and reads prompts about a third faster.
Check the memory clock under load before you keep a limit:

```bash
nvidia-smi --query-gpu=clocks.mem,clocks.sm,power.draw --format=csv -l 1
```

### K80: four GPUs at 110 W, fixed 562 MHz

16 minutes of `qwen4:35b-a3b` (Q4_K_M, context 262144) across all four GPUs: the memory clock
stayed at 2505 MHz in every sample under load (the one 324 MHz sample was the first, before the
model was loaded), no Xid, no fatal error, and the three requests with a checkable answer were
correct. Mean draw per GPU under load 58–84 W, peak 103 W, at most 60 °C. About 51 t/s prompt
and 5–6 t/s decode.

The fixed clock is set on our hosts because one card failed under load with auto boost
enabled; it has been stable at 562 MHz / 100 W since (four GPUs, 15 minutes of
`qwen3.6:35b` with a 262144 context, no Xid). If your card is healthy, keep auto boost on.

```bash
sudo nvidia-smi -i <K80 UUIDs> --auto-boost-default=0
sudo nvidia-smi -i <K80 UUIDs> -ac 2505,562
```
