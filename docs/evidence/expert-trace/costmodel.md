### Mittlere Trefferquote ueber die 4 Klassen (Decode)

| Strategie | 10 % | 20 % | 30 % | 40 % | 50 % | 70 % | 90 % |
|---|---|---|---|---|---|---|---|
| static self (profile = first half of same class) | 62.3 | 77.7 | 86.3 | 90.9 | 93.6 | 96.6 | 99.0 |
| static transfer (profile = pooled other 3 classes) | 39.7 | 55.5 | 66.3 | 74.3 | 80.6 | 89.4 | 96.1 |
| LRU per layer (2nd half of trace) | 67.6 | 81.1 | 89.0 | 93.4 | 95.7 | 97.6 | 98.1 |
| SLRU global (2nd half of trace) | 67.3 | 83.9 | 91.5 | 95.5 | 97.5 | 98.1 | 98.1 |

Expertengroesse 35B (Layer 0-39 Mittel): 1.905 MB; 125B: 3.277 MB

### 35B (qwen3.6, Q4_K_M) auf 4x M10, hypothetisches Tiering
(L=40, k=8, Experte 1.90 MB, Misses/Token = k*L*(1-h); Host-GPU 0.194 GB/s; t0 = 140 ms)

| Cache-Anteil | Strategie | Trefferquote | Misses/Token | MB/Token | Copy: s/Token | tok/s (t0+Copy) | CPU-Exec: ms/Token | tok/s (t0+CPU) |
|---|---|---|---|---|---|---|---|---|
| 30 % | static transfer | 66.3 % | 107.9 | 206 | 1.06 | 0.83 | 21 | 6.2 |
| 30 % | LRU per layer | 89.0 % | 35.2 | 67 | 0.35 | 2.06 | 7 | 6.8 |
| 30 % | SLRU global | 91.5 % | 27.1 | 52 | 0.27 | 2.46 | 5 | 6.9 |
| 50 % | static transfer | 80.6 % | 62.0 | 118 | 0.61 | 1.34 | 12 | 6.6 |
| 50 % | LRU per layer | 95.7 % | 13.6 | 26 | 0.13 | 3.65 | 3 | 7.0 |
| 50 % | SLRU global | 97.5 % | 8.0 | 15 | 0.08 | 4.58 | 2 | 7.1 |
| 70 % | static transfer | 89.4 % | 33.8 | 64 | 0.33 | 2.12 | 6 | 6.8 |
| 70 % | LRU per layer | 97.6 % | 7.8 | 15 | 0.08 | 4.61 | 1 | 7.1 |
| 70 % | SLRU global | 98.1 % | 6.2 | 12 | 0.06 | 4.98 | 1 | 7.1 |
| 90 % | static transfer | 96.1 % | 12.5 | 24 | 0.12 | 3.80 | 2 | 7.0 |
| 90 % | LRU per layer | 98.1 % | 6.2 | 12 | 0.06 | 4.97 | 1 | 7.1 |
| 90 % | SLRU global | 98.1 % | 6.2 | 12 | 0.06 | 4.98 | 1 | 7.1 |

### 125B (qwen3.8-flash-next 125b-a6b, Q4_K_M), Extrapolation der 35B-Kurven
(L=48, k=10, Experte 3.28 MB, Misses/Token = k*L*(1-h); Host-GPU 0.194 GB/s; t0 = 250 ms)

| Cache-Anteil | Strategie | Trefferquote | Misses/Token | MB/Token | Copy: s/Token | tok/s (t0+Copy) | CPU-Exec: ms/Token | tok/s (t0+CPU) |
|---|---|---|---|---|---|---|---|---|
| 50 % | static transfer | 80.6 % | 93.0 | 305 | 1.57 | 0.55 | 30 | 3.6 |
| 50 % | LRU per layer | 95.7 % | 20.4 | 67 | 0.35 | 1.68 | 7 | 3.9 |
| 50 % | SLRU global | 97.5 % | 12.0 | 39 | 0.20 | 2.21 | 4 | 3.9 |
| 70 % | static transfer | 89.4 % | 50.7 | 166 | 0.86 | 0.90 | 17 | 3.8 |
| 70 % | LRU per layer | 97.6 % | 11.7 | 38 | 0.20 | 2.23 | 4 | 3.9 |
| 70 % | SLRU global | 98.1 % | 9.3 | 30 | 0.16 | 2.46 | 3 | 4.0 |
| 90 % | static transfer | 96.1 % | 18.8 | 62 | 0.32 | 1.76 | 6 | 3.9 |
| 90 % | LRU per layer | 98.1 % | 9.3 | 31 | 0.16 | 2.45 | 3 | 4.0 |
| 90 % | SLRU global | 98.1 % | 9.3 | 30 | 0.16 | 2.46 | 3 | 4.0 |

### Prefill (512er Batches, Fetch-Modell)

toolcall: unique Experten/Batch/Layer = 196 von 256
| Cache-Anteil | zu holen/Batch/Layer | MB/Batch (40 Layer) | s/Batch | ms/Token |
|---|---|---|---|---|
| 10 % | 175 | 13307 | 68.6 | 134 |
| 20 % | 153 | 11641 | 60.0 | 117 |
| 30 % | 131 | 9944 | 51.3 | 100 |
| 40 % | 110 | 8349 | 43.0 | 84 |
| 50 % | 88 | 6697 | 34.5 | 67 |
| 70 % | 48 | 3646 | 18.8 | 37 |
| 90 % | 14 | 1101 | 5.7 | 11 |
longctx: unique Experten/Batch/Layer = 205 von 256
| Cache-Anteil | zu holen/Batch/Layer | MB/Batch (40 Layer) | s/Batch | ms/Token |
|---|---|---|---|---|
| 10 % | 182 | 13884 | 71.6 | 140 |
| 20 % | 160 | 12154 | 62.7 | 122 |
| 30 % | 136 | 10388 | 53.5 | 105 |
| 40 % | 115 | 8728 | 45.0 | 88 |
| 50 % | 92 | 7043 | 36.3 | 71 |
| 70 % | 51 | 3877 | 20.0 | 39 |
| 90 % | 15 | 1181 | 6.1 | 12 |
