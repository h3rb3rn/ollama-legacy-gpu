# Aufgabe U: 33/34 Layer auf M10/M60, Ursache, Korrektur, Ausgabeschicht/Embedding auf der CPU

Stand: ENDBERICHT, 2026-12-02. Rohdaten, Skripte und Logs: `~/bonsai-port/handoff/layers/raw/` (`n02/` M60, `n04/` M10, `lay.py`, `ext.py`, `probe.py`, `mkspec.py`, `regr3.py`). Es wurde nichts gepusht, `~/bonsai-port/repo` und `/opt/deployment/ollama/fork/repo` sind unverändert.

Images: FORK = `ghcr.io/h3rb3rn/ollama-legacy@sha256:6705ffee...43296f` (Ollama 0.40.18 + Fork-Schichten), STOCK = `ollama/ollama:0.40.18`. Hardware: M60 = Chip GPU 8 / GPU 9 auf N02 (EPYC 3151, 4 Kerne), M10 = Chip `GPU-f668b685...` auf N04 (EPYC 3151, 4 Kerne). Testcontainer mit privatem Datenverzeichnis, Modelle ro (bzw. eigene Kopie), `OLLAMA_NOPRUNE=true`, FA=1, NUM_PARALLEL=1, MAX_LOADED_MODELS=1, Batch/UBatch 512. "Fork Standard" = Image ohne `OLLAMA_AUTO_OPTIMIZE=0` und ohne `GPU_AUTODETECT=0` (Entrypoint + Proxy auf 11434, Standardwerte der Nutzer); die Layer-Entscheidung hängt allerdings nicht von diesen Schaltern ab (siehe Ursache).

## 1. Kurzfazit

1. **Ursache des 33/34-Befunds (Teil 1, belegt):** Das Fork-Image enthält `libggml-cuda.so` **doppelt** (`/usr/lib/ollama/libggml-cuda.so` und `/usr/lib/ollama/cuda_v12/libggml-cuda.so`); `llama-server` lädt beide, die GPU erscheint doppelt (`device_info: CUDA0` zweimal). Dadurch wird der mtmd-Worst-Case-Speicher der Vision-Projektion (`--mmproj`, auch bei reinen Textanfragen) dem GPU-Fit-Ziel mit **1261 MiB statt 24 MiB** (Stock) zugeschlagen: Ziel-Reserve 3156 MiB statt 1919 MiB bei qwen3.5:9b, der Fit streicht daraufhin Layer. Die zusätzliche Eingabe-Embedding-Platzierung auf der GPU (Fork-Patch, +545 MiB) verschärft das. Mit **ausgeblendeter Basis-Bibliothek** ist die Fit-Entscheidung identisch zu Stock (Ziel 1919 MiB, 34/34), ohne `num_gpu`. Die Overhead-Skalierung (`OLLAMA_LAYER_OVERHEAD_SCALE`), `OLLAMA_GPU_OVERHEAD`, Tier-Fitting und Dynamic-Pool sind für die 1-GPU-Entscheidung **nicht** ursächlich (Belege Abschnitt 2).
2. **Gewinn bei voller GPU-Auslagerung (M60, qwen3.5:9b, Fork Standard im ruhigen Zweitlauf gegen Lib-Fix/`num_gpu=99`):** Decode f16 ctx 4096/8192/16384: 13,9 -> 17,3 (+24 %), 12,9 -> 17,3 (+35 %), 11,2 -> 17,3 (+55 %); KV q4_0: 13,9 -> 16,6 (+19 %), 13,5 -> 16,9 (+25 %), 12,7 -> 17,0 (+34 %). Prefill f16: +28 %, +55 %, +110 %; q4_0: +27 %, +28 %, +56 %. Der Gewinn wächst mit dem Kontext, weil der Fit bei größerem KV mehr Layer (bis zu 4 von 34) auf die CPU schiebt (30/34 bei f16/16k). qwen3.5:4b, mistral:7b, olmo-3:7b (q4_0) sind schon im Standard voll auf der GPU (olmo-3:7b f16 ctx 8192: 32/33, +15 % bis +24 % Decode bei voller Auslagerung). Auf M10 ist der Decode-Gewinn klein (der CPU-Layer kostet bei der langsamen GPU kaum Zeit): 5,3 -> 5,4 tok/s, Prefill +9 % bis +33 %. Der Erstlauf der q4_0-Zeilen mit CPU-Layer (2,2 bis 4,5 tok/s) war durch Parallellast auf N02 verfälscht und ist durch den Zweitlauf ersetzt. **Kein CUDA-OOM bei erzwungener Vollauslagerung** in 2x 5,7k-8k-Token-Prefill, außer olmo-3:7b f16 bei ctx 16384 (dort bricht nur der erzwungene Lauf mit HTTP 500/CUDA-OOM ab; Fork-Standard und Lib-Fix wählen 28/33 und laufen).
3. **Die 'Ausgabeschicht' bleibt bei `num_gpu = n-1` auf der GPU** (Log: `offloading output layer to GPU` in allen Varianten n-1, n-2, n-3). Was bei `num_gpu = n-1` auf den Host wandert, ist das **Eingabe-Embedding (`token_embd`) plus Transformer-Layer 0**: Bonsai PTQ1_0 347 MiB = 265 MiB Embedding + 82 MiB Layer 0 (genau der Wert des Nutzers, 5705 -> 5358 MiB). Der echte Ausgabe-Tensor (`output.weight`) lässt sich nur per `LLAMA_ARG_OVERRIDE_TENSOR=output\.weight=CPU` auslagern (370 MiB bei PTQ1_0) und kostet auf M60 **-46 % Decode**.
4. **Beste Variante: nur das Embedding auf dem Host lassen, alle Layer auf der GPU** (`LLAMA_INPUT_LAYER_GPU=0`, Stock-Verhalten): spart 265 MiB (PTQ1_0) bis 546 MiB (qwen3.5:9b) VRAM, **Decode/Prefill unverändert (-1 % bis -2 %), Greedy-md5 identisch zu 'alle auf GPU'**, max. Kontext M60 PTQ1_0 q4_0 75776 -> 88064 (+12k), PQ2_0 q4_0 22528 -> 36864 (+14k). `num_gpu=n-1` bringt noch etwas mehr Kontext (90112 / 40960), kostet aber -20 % bis -29 % Decode und ändert die Ausgabe (md5 != A bei 4 von 5 Modellen). Auf der Tesla ist die Auslagerung von Layer 0 also nicht zu empfehlen, nur das Embedding.

## 2. Ursache (Teil 2)

### 2.1 Was die 33/34-Zuordnung wirklich ist

Log qwen3.5:9b (M60, f16, ctx 4096), Fork Standard: `offloading output layer to GPU`, `offloading 32 repeating layers to GPU`, `offloaded 33/34 layers`, `CUDA0 model buffer 4587,70 MiB`, `CUDA_Host model buffer 675,30 MiB`. Stock: `34/34`, CUDA0 4717,38 MiB + Host 545,62 MiB (Stock hält das Embedding immer auf dem Host, ohne es als 'Layer' zu zählen). 675,30 MiB = 545,6 MiB Embedding + 129,7 MiB **Transformer-Layer 0**. Die Ausgabeschicht ist auf der GPU. Deutung (aus den Puffergrößen abgeleitet, nicht im Quelltext verifiziert): Beim Fork zählt der letzte Slot (34) das Eingabe-Embedding mit (Patch `patch-llama-input-gpu.py`: "keeps all weights in VRAM"); bei `n_gpu_layers = 33` fehlt dieser Slot, und weil die Slots von hinten belegt werden, fällt zusätzlich Layer 0 weg.

### 2.2 Warum der Fit nur 33 wählt (Fit-Log, gleiche Eingabe)

| Lauf (qwen3.5:9b, ctx 4096, M60, `LLAMA_ARG_FIT_TARGET` nicht gesetzt, soweit nicht genannt) | projizierter Bedarf | Ziel-Reserve (target) | Ergebnis |
|---|---|---|---|
| Stock 0.40.18 | 5003 MiB | 1919 MiB | 34/34 |
| Fork Standard (Basis-Bibliothek doppelt) | 5549 MiB | **3156 MiB** | 33/34 |
| Fork, `OLLAMA_GPU_OVERHEAD=0 / 256 MiB / 1 GiB`, `GPU_AUTODETECT=0` (CUDA_VISIBLE_DEVICES gesetzt) | 5549 MiB | 3156 MiB (unverändert) | 33/34 |
| Fork, `LLAMA_INPUT_LAYER_GPU=0` | 5004 MiB | 3156 MiB | 33/34 (nur noch 117 MiB zu viel) |
| Fork, `OLLAMA_NUM_GPU=99` (Umgebungsvariable) | 5549 MiB | 3156 MiB | 33/34 (**wirkungslos**: Ollama 0.40.18 liest nur die API-Option `num_gpu`) |
| Fork, `LLAMA_ARG_MMPROJ_OFFLOAD=false` | 5549 MiB | 1895 MiB | 34/34 |
| Fork, `LLAMA_ARG_FIT_TARGET=0 / 512 / 1024` | 5549 MiB | 1261 / 1773 / 2285 MiB | 34/34 |
| Stock, `LLAMA_ARG_FIT_TARGET=0` | 5003 MiB | 24 MiB | 34/34 |
| **Fork mit ausgeblendeter Basis-Bibliothek** (`-v /dev/null:/usr/lib/ollama/libggml-cuda.so:ro`) | 5549 MiB | **1919 MiB (wie Stock)** | **34/34** |

Ableitung: `llama-server` addiert den mtmd-Worst-Case der Vision-Projektion (`[mtmd] estimated worst-case memory usage of mmproj is 1286 MiB`) zum Fit-Ziel (`tools/server/server-context.cpp`, nur den Teil, der auf dem GPU-Gerät liegt). Stock bucht davon 24 MiB auf die GPU (Rest Host), der Fork 1261 MiB. Der einzige Unterschied im Start-Log ist die doppelte Registrierung der CUDA-Bibliothek/GPU im Fork (`load_backend: loaded CUDA backend from /usr/lib/ollama/libggml-cuda.so` und danach `.../cuda_v12/libggml-cuda.so`; `device_info` listet `CUDA0` zweimal; Stock lädt nur `cuda_v12`). Ausblenden der Basis-Kopie stellt das Stock-Ziel exakt wieder her; das ist der experimentelle Beleg. Den genauen Mechanismus (warum die zweite Registrierung die mmproj-Gewichte auf die GPU bucht) habe ich nicht im Quelltext verifiziert (die Ollama-Seite liegt nicht lokal vor).
Herkunft der Doppelung: `dockerfiles/Dockerfile.cuda12-maxwell`, Schritt "Collect all runtime files": `find /src/build/llama-server-cuda_v12/bin ... -exec cp -P {} /runtime/ \;` kopiert die (ungestrippte) `libggml-cuda.so` zusätzlich nach `/runtime/`, während `cp -aT /src/dist/lib/ollama /runtime` bereits `cuda_v12/libggml-cuda.so` mitbringt (md5 verschieden, da gestrippt/ungestrippt; 1,36 GB doppelt im Image). Das ist **kein Skript-Patch** (`scripts/*.py`), sondern eine Dockerfile-Zeile, daher nur Vorschlag (Abschnitt 6).

Nicht ursächlich (geprüft): `OLLAMA_LAYER_OVERHEAD_SCALE` und die Patche `patch-llama-tier-fitting.py` / `patch-ollama-dynamic-pool.py` greifen bei einem sichtbaren Chip nicht (Dynamic-Pool-Meldung erscheint nicht, `OLLAMA_FAST_POOL_VRAM_GB=0`, `OLLAMA_FORCE_GPU_LAYERS` ungesetzt; Log zeigt den Standard-Fit-Pfad `common_params_fit_impl`). `OLLAMA_GPU_OVERHEAD` (Entrypoint-Standard 256 MiB) ändert das Ziel nicht (3156 MiB bei 0, 256 MiB und 1 GiB). Hinweis Randfall: `OLLAMA_GPU_AUTODETECT=0` ohne gesetztes `CUDA_VISIBLE_DEVICES` beendet den Entrypoint sofort (`CUDA_VISIBLE_DEVICES: unbound variable`, `set -u`, Zeile 84).

## 3. Messung: Standard gegen erzwungene Vollauslagerung gegen Lib-Fix gegen Stock (Teil 1)

Zellen: `Layer / Decode tok/s / Prefill tok/s`. Decode = bestes von 2 (150 Token, greedy), Prefill = bestes von 2 (~2200-3100 Token). "num_gpu=99" = API-Option `options.num_gpu=99` (Fork Standard); für diese Zeilen und alle Lib-Fix-Zeilen mit ctx >= 8192 zusätzlich Stabilitätslauf: 2 Prefills hintereinander mit 5,7k bis 7,9k Token (Id-Präfix wechselt, kein Cache-Treffer). OOM in der Stabilität: siehe 'FEHLER'.

### 3.1 M60 (N02, GPU 8)

| Modell | ctx | KV | Fork Standard: Layer, Decode, Prefill | Fork Standard + num_gpu=99 | Fork + Lib-Fix | Stock 0.40.18 |
|---|---|---|---|---|---|---|
| mistral:7b | 8192 | f16 | 33/33 / 23.0 / 162.5 | 33/33 / 22.99 / 162.2 | 33/33 / 23.1 / 162.5 | 33/33 / 17.63 / 158.0 |
| mistral:7b | 16384 | f16 | 33/33 / 22.97 / 151.8 | 33/33 / 23.04 / 151.4 | 33/33 / 22.58 / 150.9 | 33/33 / 18.22 / 148.9 |
| mistral:7b | 8192 | q4_0 | 33/33 / 21.97 / 161.4 | 33/33 / 21.96 / 161.6 | 33/33 / 22.01 / 161.9 | 33/33 / 17.62 / 158.6 |
| mistral:7b | 16384 | q4_0 | 33/33 / 22.04 / 150.3 | 33/33 / 22.01 / 150.5 | 33/33 / 21.81 / 149.8 | 33/33 / 17.65 / 147.6 |
| olmo-3:7b | 8192 | f16 | 32/33 / 18.08 / 85.8 | 33/33 / 22.2 / 103.9 | 33/33 / 21.87 / 102.9 | 33/33 / 17.99 / 100.9 |
| olmo-3:7b | 16384 | f16 | 28/33 / 13.83 / 53.1 | FEHLER (CUDA-OOM beim Laden/Lauf) | 28/33 / 13.78 / 52.9 | 28/33 / 1.99 / 38.7 |
| olmo-3:7b | 8192 | q4_0 | 33/33 / 21.6 / 139.6 | 33/33 / 21.62 / 139.5 | 33/33 / 21.39 / 137.9 | 33/33 / 17.21 / 137.2 |
| olmo-3:7b | 16384 | q4_0 | 33/33 / 21.57 / 139.4 | 33/33 / 21.61 / 139.2 | 33/33 / 21.32 / 138.0 | 33/33 / 17.32 / 137.4 |
| qwen3.5:4b | 8192 | f16 | 34/34 / 25.01 / 278.7 | 34/34 / 25.04 / 278.5 | 34/34 / 25.69 / 277.8 | 34/34 / 21.03 / 262.3 |
| qwen3.5:4b | 8192 | q4_0 | 34/34 / 25.05 / 277.8 | 34/34 / 24.81 / 279.1 | 34/34 / 24.62 / 278.1 | 34/34 / 20.14 / 273.6 |
| qwen3.5:9b | 4096 | f16 | 33/34 / 13.93 / 120.0 | 34/34 / 17.03 / 153.6 | 34/34 / 17.34 / 153.9 | 34/34 / 7.92 / 139.1 |
| qwen3.5:9b | 8192 | f16 | 32/34 / 12.85 / 99.0 | 34/34 / 17.04 / 153.8 | 34/34 / 17.31 / 153.5 | 34/34 / 7.71 / 141.3 |
| qwen3.5:9b | 16384 | f16 | 30/34 / 11.17 / 73.3 | 34/34 / 17.11 / 153.8 | 34/34 / 16.96 / 151.8 | 34/34 / 8.5 / 138.1 |
| qwen3.5:9b | 4096 | q4_0 | 33/34 / 13.93 / 119.9 | 34/34 / 16.84 / 153.5 | 34/34 / 16.64 / 152.6 | 34/34 / 13.85 / 152.1 |
| qwen3.5:9b | 8192 | q4_0 | 33/34 / 13.49 / 119.7 | 34/34 / 16.84 / 153.5 | 34/34 / 16.86 / 153.4 | 34/34 / 13.77 / 151.4 |
| qwen3.5:9b | 16384 | q4_0 | 32/34 / 12.66 / 98.5 | 34/34 / 16.86 / 153.7 | 34/34 / 16.64 / 151.0 | 34/34 / 13.78 / 151.2 |

Hinweise: (a) Die Spalte 'Fork Standard' stammt aus einem ruhigen Zweitlauf (`raw/n02/rerun/`, nichts anderes auf N02 aktiv); der Erstlauf lief teils parallel zu Tests auf dem zweiten Chip (4 CPU-Kerne gemeinsam) und lieferte für q4_0 mit CPU-Layer verfälschte 2,2 bis 4,5 tok/s (Zweitlauf 12,7 bis 13,9). Die f16-Werte des Zweitlaufs liegen 7 bis 13 % unter dem Erstlauf (z. B. 13,9 gegen 15,4); die Streuung zwischen Läufen mit CPU-Layer beträgt also etwa 10 %. Stand: Zweitlauf eingearbeitet. (b) Stock ist auf M60 bei f16-KV langsamer als der Fork (qwen3.5:9b 7,7 gegen 17,3 tok/s): Stock hat keine Maxwell-Kernel; das ist ein Vorteil des Forks und kein Fehler der Messung. (c) olmo-3:7b f16 ctx 16384: erzwungenes `num_gpu=99` bricht ab (HTTP 500, CUDA-OOM); der Fit (Standard wie Lib-Fix) wählt 28/33 und läuft stabil.

### 3.2 M10 (N04, ein Chip von `ollama-m10`)

| Modell | ctx | KV | Fork Standard: Layer, Decode, Prefill | Fork Standard + num_gpu=99 | Fork + Lib-Fix | Stock 0.40.18 |
|---|---|---|---|---|---|---|
| mistral:7b | 8192 | f16 | 33/33 / 6.19 / 53.4 | 33/33 / 6.18 / 52.9 | 33/33 / 6.19 / 52.9 | 33/33 / 4.84 / 52.9 |
| mistral:7b | 16384 | f16 | 33/33 / 6.16 / 50.4 | 33/33 / 6.15 / 50.5 | 33/33 / 6.16 / 51.1 | 33/33 / 4.86 / 50.0 |
| mistral:7b | 8192 | q4_0 | 33/33 / 6.27 / 52.0 | 33/33 / 6.27 / 52.5 | 33/33 / 6.27 / 52.5 | 33/33 / 4.81 / 52.5 |
| mistral:7b | 16384 | q4_0 | 33/33 / 5.12 / 50.2 | 33/33 / 6.24 / 50.1 | 33/33 / 6.25 / 50.4 | 33/33 / 4.82 / 49.5 |
| qwen3.5:4b | 8192 | f16 | 34/34 / 8.8 / 96.4 | 34/34 / 8.85 / 96.4 | 34/34 / 8.79 / 96.5 | 34/34 / 6.82 / 96.6 |
| qwen3.5:4b | 8192 | q4_0 | 34/34 / 8.72 / 96.8 | 34/34 / 8.73 / 96.8 | 34/34 / 8.7 / 97.3 | 34/34 / 6.66 / 96.8 |
| qwen3.5:9b | 4096 | f16 | 33/34 / 5.38 / 47.8 | 34/34 / 5.39 / 52.2 | 34/34 / 5.39 / 52.3 | 34/34 / 4.19 / 52.2 |
| qwen3.5:9b | 8192 | f16 | 32/34 / 5.32 / 44.2 | 34/34 / 5.41 / 52.5 | 34/34 / 5.42 / 52.3 | 34/34 / 4.19 / 52.4 |
| qwen3.5:9b | 16384 | f16 | 30/34 / 5.23 / 39.2 | 34/34 / 5.4 / 52.4 | 34/34 / 5.39 / 52.3 | 34/34 / 4.18 / 52.3 |
| qwen3.5:9b | 4096 | q4_0 | 33/34 / 5.33 / 47.8 | 34/34 / 5.38 / 52.1 | 34/34 / 5.39 / 52.4 | 34/34 / 4.2 / 52.1 |
| qwen3.5:9b | 8192 | q4_0 | 33/34 / 5.31 / 47.7 | 34/34 / 5.4 / 52.6 | 34/34 / 5.41 / 52.6 | 34/34 / 4.17 / 52.3 |
| qwen3.5:9b | 16384 | q4_0 | 32/34 / 5.2 / 44.3 | 34/34 / 5.37 / 52.5 | 34/34 / 5.37 / 52.6 | 34/34 / 4.17 / 52.2 |

Alle M10-Läufe haben 8088 MiB freien VRAM im Log (sauber). Auf M10 kostet ein CPU-Layer kaum Decode-Zeit, weil die GPU selbst langsam ist (qwen3.5:9b 5,3 gegen 5,4 tok/s), der Prefill verliert 9 bis 25 %. Stock ist auf M10 ebenfalls langsamer als der Fork (4,2 gegen 5,4 tok/s).

### 3.3 Greedy-md5 gegen Stock (Lib-Fix gegen Stock 0.40.18, M60, temperature 0, seed 1, 100 Token, 3 Prompts, `regr3.py`)

| KV | qwen3.5:9b | qwen3.5:4b | mistral:7b | olmo-3:7b | llama3.2:3b | gesamt |
|---|---|---|---|---|---|---|
| f16 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | **15/15 identisch** |
| q4_0 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | **15/15 identisch** |

(Fork Standard gegen Stock lag bei 14/15 wegen qwen3.5:9b, siehe `handoff/stock/RESULT.md`; mit Lib-Fix verschwindet auch diese Abweichung.)

## 4. 'Ausgabeschicht' und Embedding auf der CPU: wo es VRAM spart (M60, Layer-Probe)

Methode: `LLAMA_ARG_FIT=off`, KV q4_0, ctx 4096, `num_gpu` = 99 (alle), n-1, n-2, n-3; ausgewertet: Log-Zeilen `offloaded`, `offloading output layer`, `CUDA0 model buffer size`, `CUDA_Host model buffer size` (Rohdaten `raw/n02/probe-*.jsonl`).

| Modell | Layer n | CUDA-Modellpuffer bei n (MiB) | bei n-1 | Host bei n-1 | Ersparnis n-1 (MiB) | Schritt je weiterer Layer | daraus: Eingabe-Embedding | Ausgabeschicht auf GPU? |
|---|---|---|---|---|---|---|---|---|
| bonsai-ptq1 | 66 | 5706 | 5358 | 347.15 | 347 | 82 | 265 | ja (in allen Varianten n-1..n-3) |
| bonsai-pq2 | 66 | 6907 | 6486 | 421.09 | 421 | 99 | 322 | ja (in allen Varianten n-1..n-3) |
| qwen3.5:9b | 34 | 5263 | 4588 | 675.30 | 675 | 130 | 546 | ja (in allen Varianten n-1..n-3) |
| qwen3.5:4b | 34 | 2514 | 2447 | 563.82 | 66 | 66 | 0 | ja (in allen Varianten n-1..n-3) |
| mistral:7b | 33 | 4170 | 3965 | 204.50 | 205 | 132 | 72 | ja (in allen Varianten n-1..n-3) |

Lesart: 'Ersparnis n-1' = VRAM-Gewinn von `num_gpu = n-1` (Embedding + Layer 0). 'Schritt' = ein Transformer-Layer. **Beim tied-Modell qwen3.5:4b (Embedding = Ausgabegewicht) spart `n-1` nur den Layer (66 MiB), weil die GPU-Kopie für die Ausgabe-Projektion bleibt und das Embedding zusätzlich auf den Host kommt** (Host 564 MiB).
Einzel-Tensoren zum Vergleich (aus den Konfigurationen C/D, Abschnitt 5): Embedding allein (`LLAMA_INPUT_LAYER_GPU=0`): PTQ1_0 -265 MiB, PQ2_0 -322 MiB, qwen3.5:9b -546 MiB; `output.weight=CPU` (nur Ausgabetensor): PTQ1_0 -370 MiB, PQ2_0 -449 MiB, qwen3.5:9b -868 MiB.

Mit `LLAMA_INPUT_LAYER_GPU=0` zusätzlich zum Lib-Fix (Fork, M60, ctx 8192/16384, Stabilität mit 2x 5,7k-7,9k Token, kein OOM):

| Modell | ctx | KV | Layer | Decode tok/s | Prefill tok/s | Stab (2 Läufe) | OOM |
|---|---|---|---|---|---|---|---|
| olmo-3:7b | 8192 | f16 | 33/33 | 21.87 | 102.9 | [6869, 6869] | nein |
| olmo-3:7b | 16384 | f16 | 28/33 | 13.78 | 52.9 | [6869, 6869] | nein |
| qwen3.5:9b | 16384 | f16 | 34/34 | 16.96 | 151.8 | [5722, 5722] | nein |
| mistral:7b | 16384 | f16 | 33/33 | 22.58 | 150.9 | [7915, 7915] | nein |
| olmo-3:7b | 8192 | q4_0 | 33/33 | 21.39 | 137.9 | [6869, 6869] | nein |
| olmo-3:7b | 16384 | q4_0 | 33/33 | 21.32 | 138.0 | [6869, 6869] | nein |
| qwen3.5:9b | 16384 | q4_0 | 34/34 | 16.64 | 151.0 | [5722, 5722] | nein |
| mistral:7b | 16384 | q4_0 | 33/33 | 21.81 | 149.8 | [7915, 7915] | nein |

Gegenüber Lib-Fix allein wird olmo-3:7b f16 ctx 8192 von 32/33 (Decode 19,6) auf 33/33 (21,9 tok/s) gehoben; die übrigen Zeilen sind unverändert.

## 5. Maximaler Kontext, Decode, Prefill, md5 (M60)

Konfigurationen (Fork, KV q4_0, `LLAMA_ARG_FIT=off`, `OLLAMA_AUTO_OPTIMIZE=0`, `BACKEND_SAMPLING=1`, sofern nicht genannt): **A** alle Layer auf der GPU (`options.num_gpu=99`), **B** `options.num_gpu = n-1` (n = 66 Bonsai, 34 qwen3.5, 33 mistral), **C** `LLAMA_INPUT_LAYER_GPU=0` + `num_gpu=99`, **D** `LLAMA_ARG_OVERRIDE_TENSOR=output\.weight=CPU` + `num_gpu=99`.

### 5.1 Maximaler Kontext ohne CUDA-OOM (M60, Bonsai, KV q4_0)

Suche: Start bei den Werten von Agent K, Galopp +8192 (PTQ1_0) bzw. +4096 (PQ2_0), danach Bisektion in 2048-Schritten; jeder Probe-Lauf = Laden bei diesem num_ctx + Prefill mit 4271 Token; der Endwert ist mit **3 Läufen hintereinander** (je 4272 Token, wechselnder Id-Präfix) bestätigt. Fehlschläge: HTTP 500 beim Laden/ersten Prefill (CUDA-OOM). Zum Vergleich Agent K (Prompt ~1500 Token, andere Konfiguration): PTQ1_0 q4_0 65k (M60) bis 78k (M10), PQ2_0 q4_0 20-22k.

| Modell | Konfiguration | max. Kontext ohne CUDA-OOM (3 Läufe verifiziert) | erster Fehlschlag | Gewinn gegen A |
|---|---|---|---|---|
| bonsai-pq2 | A alle Layer GPU | 22528 | 24576 |  |
| bonsai-pq2 | B num_gpu=n-1 | 40960 | 43008 | +18432 (+82 %) |
| bonsai-pq2 | C Embedding auf Host (LLAMA_INPUT_LAYER_GPU=0) | 36864 | 38912 | +14336 (+64 %) |
| bonsai-ptq1 | A alle Layer GPU | 75776 | 77824 |  |
| bonsai-ptq1 | B num_gpu=n-1 | 90112 | 92160 | +14336 (+19 %) |
| bonsai-ptq1 | C Embedding auf Host (LLAMA_INPUT_LAYER_GPU=0) | 88064 | 90112 | +12288 (+16 %) |

(d) Prefill nahe der alten Grenze: Der Compute-Buffer fällt auf der Tesla **nicht** in den Host-RAM (Log: `CUDA0 compute buffer` 420-550 MiB bei 65k-90k, `CUDA_Host compute buffer` nur 84-136 MiB pinned, wächst linear mit dem Kontext); die Grenze ist ein hartes OOM beim Laden, kein stiller Spill. Prefill-Rate an den Grenzen: A 40,8-42,1 tok/s, B 33,4-38,9 tok/s, C 36,9-42,2 tok/s (PTQ1_0, 4272 Token); ein Einbruch wie 326 -> 20,9 tok/s beim Nutzer (Blackwell) tritt hier nicht auf.

### 5.2 Geschwindigkeit bei ctx 8192 (M60, KV q4_0, 3 Läufe, Median; Decode 150 Token greedy, Prefill 1982 Token)

| Modell | Konfiguration | Layer GPU | CUDA-Modellpuffer MiB | Decode tok/s (Median von 3) | Prefill tok/s (~2000 Tok) | Greedy-md5 (150 Tok) |
|---|---|---|---|---|---|---|
| bonsai-ptq1 | A alle Layer GPU (num_gpu=99) | 66/66 | 5706 | 8.25 | 42.3 | 3545c41a70a7 |
| bonsai-ptq1 | B num_gpu=n-1 (Layer 0 + Embedding auf CPU) | 65/66 | 5358 | 6.42 (-22 %) | 40.1 (-5 %) | 3545c41a70a7 = A |
| bonsai-ptq1 | C LLAMA_INPUT_LAYER_GPU=0 (nur Embedding auf Host) | 66/66 | 5440 | 8.18 (-1 %) | 42.1 (-0 %) | 3545c41a70a7 = A |
| bonsai-ptq1 | D output.weight=CPU (Tensor-Override) | 66/66 | 5335 | 4.45 (-46 %) | 40.3 (-5 %) | 3545c41a70a7 = A |
| bonsai-pq2 | A alle Layer GPU (num_gpu=99) | 66/66 | 6907 | 12.84 | 37.9 | 6cb7344cfda8 |
| bonsai-pq2 | B num_gpu=n-1 (Layer 0 + Embedding auf CPU) | 65/66 | 6486 | 9.17 (-29 %) | 41.5 (+9 %) | 3545c41a70a7 != A |
| bonsai-pq2 | C LLAMA_INPUT_LAYER_GPU=0 (nur Embedding auf Host) | 66/66 | 6585 | 12.61 (-2 %) | 44.1 (+16 %) | 6cb7344cfda8 = A |
| bonsai-pq2 | D output.weight=CPU (Tensor-Override) | 66/66 | 6457 | 6.18 (-52 %) | 41.8 (+10 %) | 3545c41a70a7 != A |
| qwen3.5:9b | A alle Layer GPU (num_gpu=99) | 34/34 | 5263 | 19.17 | 154.7 | 5ec3f2fbafbe |
| qwen3.5:9b | B num_gpu=n-1 (Layer 0 + Embedding auf CPU) | 33/34 | 4588 | 15.26 (-20 %) | 121.6 (-21 %) | 30562c02c883 != A |
| qwen3.5:9b | C LLAMA_INPUT_LAYER_GPU=0 (nur Embedding auf Host) | 34/34 | 4717 | 18.74 (-2 %) | 152.3 (-2 %) | 5ec3f2fbafbe = A |
| qwen3.5:9b | D output.weight=CPU (Tensor-Override) | 34/34 | 4395 | 11.13 (-42 %) | 138.1 (-11 %) | 1eeb3e8a0f9d != A |
| mistral:7b | A alle Layer GPU (num_gpu=99) | 33/33 | 4170 | 22.13 | 163.5 | bb778dd193db |
| mistral:7b | B num_gpu=n-1 (Layer 0 + Embedding auf CPU) | 32/33 | 3965 | 16.48 (-26 %) | 141.9 (-13 %) | 4165a651aa32 != A |
| qwen3.5:4b | A alle Layer GPU (num_gpu=99) | 34/34 | 2514 | 30.08 | 281.1 | cb51f2820364 |
| qwen3.5:4b | B num_gpu=n-1 (Layer 0 + Embedding auf CPU) | 33/34 | 2447 | 23.51 (-22 %) | 241.9 (-14 %) | 49704041fb61 != A |

Klammern: Abweichung gegen A. Unter 'Greedy-md5' stehen die Hashes von 150-Token-Ausgaben; **'= A' bedeutet bit-identischer Text.** Beobachtung am Rande: B und D liefern bei PQ2_0 denselben Hash wie PTQ1_0 (3545c41a70a7) und nicht den PQ2_0-A-Hash; sobald Rechenschritte auf der CPU laufen, ändern sich die Ergebnisse (die GPU-PQ2_0-Kernel und die CPU-Kernel sind nicht bit-gleich); das sollte separat untersucht werden und ist hier nur festgestellt.

Backend-Sampling (`LLAMA_ARG_BACKEND_SAMPLING` 1 gegen 0), Bonsai, ctx 8192, 3 Läufe:

| Modell | Konfiguration | Decode BACKEND_SAMPLING=1 | =0 | Prefill =1 | =0 |
|---|---|---|---|---|---|
| bonsai-ptq1 | A | 8.25 | 7.93 | 42.3 | 42.3 |
| bonsai-ptq1 | B | 6.42 | 6.05 | 40.1 | 40.1 |
| bonsai-ptq1 | C | 8.18 | 7.87 | 42.1 | 42.2 |
| bonsai-ptq1 | D | 4.45 | 4.5 | 40.3 | 40.2 |
| bonsai-pq2 | A | 12.84 | 12.08 | 37.9 | 38.0 |
| bonsai-pq2 | B | 9.17 | 8.96 | 41.5 | 41.5 |
| bonsai-pq2 | C | 12.61 | 11.89 | 44.1 | 44.2 |
| bonsai-pq2 | D | 6.18 | 6.32 | 41.8 | 41.7 |

Backend-Sampling bringt 2-6 % Decode in A/B/C; bei D (Ausgabetensor auf der CPU) ist es egal. Der Prefill hängt nicht davon ab.

## 6. Korrektur für Teil 1 und Konfigurationsempfehlung

**Empfehlung für Einzel-GPU-Instanzen (M10/M60, 8 GiB):**

1. **Basis-`libggml-cuda.so` ausblenden** (löst 33/34; belegt: Fit wie Stock, 34/34 ohne `num_gpu`, Decode = erzwungenes `num_gpu=99`, md5 15/15 gleich Stock, kein OOM in 2x 5,7k-7,9k Token):
   ```yaml
   services:
     ollama-m60-gpu8:
       volumes:
         - /dev/null:/usr/lib/ollama/libggml-cuda.so:ro   # doppelte CUDA-Bibliothek ausblenden
   ```
   Nachweis, dass der Start unbeeinträchtigt ist: GPU-Erkennung (`inference compute ... CUDA0 Tesla M60`) und Laden funktionieren. Für Multi-GPU-Pools **nicht getestet** (nur ein Chip freigegeben); dort das Verhalten vor dem Ausrollen prüfen.
2. **Zusätzlich `LLAMA_INPUT_LAYER_GPU=0`** (Embedding auf dem Host, wie Stock): +265 bis +546 MiB VRAM frei, Geschwindigkeit/Ausgabe unverändert (Abschnitte 4/5), macht knappe Fälle voll (olmo-3:7b f16 ctx 8192: 32/33 -> 33/33) und bringt +12k (PTQ1_0) bzw. +14k (PQ2_0) Kontext. Empfohlen für Bonsai und alle Modelle mit großem Vokabular (248k Tokens).
3. **Nicht empfohlen** auf M10/M60: `num_gpu = n-1` (Layer 0 auf der CPU): Decode -20 % bis -29 % (M60), md5 ändert sich; nur sinnvoll, wenn die letzten +2k..+4k Kontext wichtiger sind als Tempo; und `output.weight=CPU` (Decode -42 % bis -52 % auf M60).
4. `LLAMA_ARG_FIT=off` ist für diese Empfehlung **nicht nötig** (und mit `num_gpu`-Optionen nur bei gezielter Layer-Steuerung); ohne es bleibt die Fit-Logik als Sicherheitsnetz für große Modelle aktiv (olmo-3:7b f16 ctx 16384 läuft mit Fit auf 28/33, mit erzwungenem `num_gpu=99` bricht es per OOM ab).
5. Wer dennoch `num_gpu` setzen will: per **API-Option `options.num_gpu`** (wirkt) oder per **Modelfile `PARAMETER num_gpu 99`** (entspricht der API-Option; nicht separat getestet). Die **Umgebungsvariable `OLLAMA_NUM_GPU` hat in 0.40.18 keine Wirkung** (gemessen: 33/34 bleibt).
6. Optional als Absicherung ohne Dateien im Image zu ändern: `LLAMA_ARG_FIT_TARGET=512` (belegt: 34/34, Ziel 1773 MiB) oder `LLAMA_ARG_MMPROJ_OFFLOAD=false` (34/34, Vision-Encoder auf CPU); beides sind Umgehungen der Ursache, das Ausblenden der Bibliothek ist sauberer.

**Dauerhafte Korrektur (Vorschlag, nicht angewendet):** `~/bonsai-port/handoff/layers/Dockerfile-single-cuda-lib.diff` (eine Zeile in `Dockerfile.cuda12-maxwell`: `rm -f /runtime/libggml-cuda.so` nach dem Einsammeln). Mit `patch --dry-run -p1` gegen eine Kopie geprüft. Die entsprechenden Zeilen in `Dockerfile.cuda13-rtx`/`cuda11-legacy` sind nicht geprüft (dort nicht gebaut/getestet). Kein Skript-Patch möglich (`scripts/*.py` wirken auf den Quelltext, nicht auf das Einsammeln der Laufzeitdateien), deshalb ohne Test-Datei in `handoff/layers/`.

## 7. Tabelle 'wann lohnt es sich' (Ausgabeschicht/Embedding/Layer 0 auf der CPU)

| Fall | M60 | M10 |
|---|---|---|
| Nur Embedding auf Host (`LLAMA_INPUT_LAYER_GPU=0`) | lohnt sich fast immer: -1 % bis -2 % Tempo, md5 gleich, +12k..+14k Kontext (Bonsai) | lohnt sich: 0 % bis -1 % Tempo, md5 gleich (Bonsai, 100 Token); Kontextgewinn nicht gemessen (nur A/B), VRAM-Ersparnis identisch (265 bis 322 MiB) |
| `num_gpu = n-1` (Embedding + Layer 0) | nur wenn Kontext vor Tempo geht: -20..-29 % Decode, md5 ändert sich | mäßig: Decode 0 % bis -6 %, Prefill -1 % bis -8 %, +14k (PTQ1_0: 77824 -> 92160) bzw. +18k (PQ2_0: 24576 -> 43008) Kontext; md5 bei qwen3.5:9b/mistral:7b ändert sich, bei Bonsai (100 Token) nicht. Auf M10 vertretbar, wenn Kontext knapp ist |
| `output.weight` auf CPU | nein (-42..-52 % Decode) | nur bei Bedarf: Decode -5 % bis -11 % (Bonsai), Prefill -1 % bis -3 %; spart 370/449 MiB |
| tied-Embedding-Modelle (qwen3.5:4b) | bringt nichts (66 MiB) | -- |
| Blackwell/schnelle GPU (Nutzer) | Bei x1-PCIe und langsamer CPU hier nicht übertragbar; die Messung des Nutzers (Decode unverändert, Prefill-Spill vermieden) betrifft den Compute-Buffer-Spill, den es auf Tesla nicht gibt | -- |

## 8. M10 (N04): Embedding/Ausgabeschicht/Layer 0 (Bonsai PTQ1_0/PQ2_0, qwen3.5:9b, mistral:7b)

Messung auf einem M10-Chip (Prefill ~1000 Token statt 2000 wegen ~14 tok/s, Decode 100 Token, 3 Läufe, Median, ctx 8192, KV q4_0, `LLAMA_ARG_FIT=off`, `BACKEND_SAMPLING=1`). Auf der langsamen M10-GPU (PTQ1_0 2,6 tok/s) fällt die CPU-Arbeit kaum ins Gewicht; die CPU-Varianten kosten dort nur 1 % bis 11 %. Wegen des Zeitaufwands (Prefill 4k Token ca. 5 min) wurde die Kontextsuche auf M10 nur für A und B gemacht; C und die Backend-Sampling-Variante sind auf M10 nicht gemessen.

| Modell | Konfiguration | Layer GPU | CUDA-Modellpuffer MiB | Decode tok/s (Median von 3) | Prefill tok/s (~2000 Tok) | Greedy-md5 (150 Tok) |
|---|---|---|---|---|---|---|
| bonsai-ptq1 | A alle Layer GPU (num_gpu=99) | 66/66 | 5706 | 2.61 | 14.0 | f752b5fe300e |
| bonsai-ptq1 | B num_gpu=n-1 (Layer 0 + Embedding auf CPU) | 65/66 | 5358 | 2.46 (-6 %) | 13.8 (-1 %) | f752b5fe300e = A |
| bonsai-ptq1 | C LLAMA_INPUT_LAYER_GPU=0 (nur Embedding auf Host) | 66/66 | 5440 | 2.59 (-1 %) | 14.0 (+0 %) | f752b5fe300e = A |
| bonsai-ptq1 | D output.weight=CPU (Tensor-Override) | 66/66 | 5335 | 2.31 (-11 %) | 13.8 (-1 %) | f752b5fe300e = A |
| bonsai-pq2 | A alle Layer GPU (num_gpu=99) | 66/66 | 6907 | 3.48 | 15.9 | f752b5fe300e |
| bonsai-pq2 | B num_gpu=n-1 (Layer 0 + Embedding auf CPU) | 65/66 | 6486 | 3.29 (-5 %) | 15.0 (-6 %) | f752b5fe300e = A |
| bonsai-pq2 | C LLAMA_INPUT_LAYER_GPU=0 (nur Embedding auf Host) | 66/66 | 6585 | 3.47 (-0 %) | 15.6 (-2 %) | f752b5fe300e = A |
| bonsai-pq2 | D output.weight=CPU (Tensor-Override) | 66/66 | 6457 | 3.32 (-5 %) | 15.4 (-3 %) | f752b5fe300e = A |
| qwen3.5:9b | A alle Layer GPU (num_gpu=99) | 34/34 | 5263 | 5.45 | 52.8 | 7ddb4345f8a4 |
| qwen3.5:9b | B num_gpu=n-1 (Layer 0 + Embedding auf CPU) | 33/34 | 4588 | 5.43 (-0 %) | 48.8 (-8 %) | 849738cf092e != A |
| mistral:7b | A alle Layer GPU (num_gpu=99) | 33/33 | 4170 | 6.25 | 53.5 | 6d0b9a2e2eb8 |
| mistral:7b | B num_gpu=n-1 (Layer 0 + Embedding auf CPU) | 32/33 | 3965 | 6.06 (-3 %) | 49.9 (-7 %) | 8907dc7ff8c9 != A |

### 8.1 Maximaler Kontext M10

Wegen der Rechenzeit (Prefill von 4272 Token dauert auf dem M10 ca. 5 min je Lauf) wird bei den Bisektions-Probes nach 240 s ohne Fehler als bestanden gewertet ('early pass': Laden und etwa 3300 von 4127 Token ohne CUDA-OOM, nur Probes); der Endwert ist wie auf M60 mit 3 vollen Läufen (je 4127 Token) verifiziert. Referenz Agent K (M10, Prompt ~1500 Token, Lauf): PTQ1_0 q4_0 77824 (hier A: 77824, gleich), PQ2_0 q4_0 22528 (hier A: 24576).

| Modell | Konfiguration | max. Kontext ohne CUDA-OOM (3 Läufe verifiziert) | erster Fehlschlag | Gewinn gegen A |
|---|---|---|---|---|
| bonsai-pq2 | A alle Layer GPU | 24576 | 26624 |  |
| bonsai-pq2 | B num_gpu=n-1 | 43008 | 45056 | +18432 (+75 %) |
| bonsai-ptq1 | A alle Layer GPU | 77824 | 79872 |  |
| bonsai-ptq1 | B num_gpu=n-1 | 92160 | 94208 | +14336 (+18 %) |

## 9. Methodik und bekannte Einschränkungen

* **Fremdzugriff auf die N04-Produktion:** Die Instanz `ollama-m10` wurde ca. um 14:41 UTC (Clients) neu mit `qwen3.6:35b` beladen, was auf dem Test-Chip 605 MiB belegte (Log: `7483 MiB free` statt 8088). Betroffen waren der Rest von `fork-fix-q4_0` und `stock-q4_0`; diese Läufe wurden nach erneutem Entladen komplett wiederholt (`n04/*.contaminated.jsonl` = verworfen). Alle in diesem Bericht gezeigten M10-Läufe haben 8088 MiB frei.
* **Parallele Last auf N02:** Der Chip GPU 9 wurde teils parallel zu GPU 8 genutzt; da N02 nur 4 Kerne hat, kann das CPU-lastige Konfigurationen (Layer auf der CPU) verfälschen. Die Geschwindigkeitswerte in Abschnitt 5.2 (A-C, bs=1) wurden deshalb in einem ruhigen Wiederholungslauf neu gemessen (`n02/ext-speed-rerun.jsonl`); die Zeilen D und die Backend-Sampling-Läufe stammen aus dem Erstlauf (nach Ende der Parallelarbeit, Werte reproduzieren die ruhigen Läufe innerhalb 2 %).
* Prefill-Werte der ersten Tabelle sind 'bestes von 2' (Agent T bzw. `lay.py`), die der Ausgabeschicht-Tabellen Mediane von 3.
* 'Fork Standard' wurde mit Proxy/Autodetect (Standardwerte) getestet; OLLAMA_FLASH_ATTENTION=1 war gesetzt (Produktionsstand). Ohne diese Variable wählt der Entrypoint auf Maxwell FA=0.
* Offen/nicht getestet: Multi-GPU-Pools mit ausgeblendeter Basis-Bibliothek, `Dockerfile.cuda13-rtx`, Modelfile-Variante von `num_gpu`, das Verhalten von `num_gpu=n-1` **mit** aktivem Fit (nicht geprüft; der Nutzer berichtet, dass der Fit dann alle Layer zurückholt).
* Aufräumen: Testcontainer `lay-*`, `stk-*` und alle Testdaten (`/tmp/layers`, `/tmp/stk`, Bonsai-Kopien) wurden am Ende entfernt.
