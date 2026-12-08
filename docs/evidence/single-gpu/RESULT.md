# Einzel-GPU-Messung (Modell + KV-Cache vollständig auf EINER GPU)

Stand: 2026-12-02. Image `ghcr.io/h3rb3rn/ollama-legacy@sha256:42e4e0af5643c094fc02cdb87d40a2df6802a3bf6fcb3a96bb1171b048cfe2f4` (Produktionsstand, Ollama v0.40.18, Bonsai-Schichten 001-016), `LLAMA_ARG_BACKEND_SAMPLING=1`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_SCHED_SPREAD=false`, Batch/Ubatch 512, `OLLAMA_DRAFT_NUM_PREDICT=0` (kein MTP-Draft). Pro Test ein Container mit genau einer GPU (`--gpus device=<UUID>`), eigenem Port und privatem Datenverzeichnis. Rohdaten: `raw/` (JSONL), Werkzeuge: `tools/` (`sg.py` Treiber, `multi.py` Mehrinstanz-Test, `agg.py` Tabellen).

## Kurzfazit

* **Decode/Prefill hängen praktisch nicht vom KV-Typ und nicht von der konfigurierten Kontextgröße ab** (2048 bis 16384, f16/q8_0/q4_0): Abweichungen sind <5 % und liegen im Rauschen. Der KV-Typ entscheidet über den **VRAM-Bedarf und damit den maximal möglichen Kontext**, nicht über die Geschwindigkeit. (Einschränkung: gemessen wurde mit gefülltem Kontext von nur ~150 bis ~2000 Token; der Einfluss eines *tief gefüllten* Kontexts auf Decode wurde nicht gemessen.)
* **Einzelchip schlägt Pool auf Pro-Chip-Basis klar:** Bonsai PQ2_0 auf EINEM M60-Chip 10,3 tok/s (Pool 4xM60: 11,1, 2xM60: 10,9). Der Pool bringt bei Bonsai also nur +6 bis +8 % für 2 bis 4 Mal so viele Chips. Der Aggregat-Durchsatz gleichzeitiger Einzelinstanzen skaliert dagegen linear (siehe Mehrinstanz-Test: 4 M10-Instanzen 3,98x, 2 M60-Instanzen 2,0x).
* **Auf einen 8-GiB-Chip passen:** Bonsai PTQ1_0 bis ~65k (q4_0) bzw. ~25k (f16) Kontext, Bonsai PQ2_0 nur bis ~20k (q4_0), ~12k (q8_0), ~7k (f16); qwen3.5:9b bis ~80k (q4_0); alle kleinen Modelle (4b, gemma3:4b, llama3.2:3b, phi4-mini) problemlos 16k und mehr.

## 1. Tesla M10 (cc 5.0, 1 Chip = 8 GiB, N04, Chips der Instanz ollama-m10)

Alle 4 Chips der Instanz `ollama-m10` wurden als vier getrennte Container genutzt (ollama-m10 vorher entladen, danach `qwen3.6:35b` neu geladen; `/api/ps` zeigt wieder voll im VRAM). Prefill-Prompt auf M10: ~980 Token (2000 Token wären bei ~14 tok/s 140 s je Lauf).

### 1.1 Maximaler Kontext je Modell und KV-Typ (M10)

"nur Laden" = Ollama lädt alle Layer auf die GPU (Probe-Leiter 4096, 8192, ... 131072, dann zwei Bisektionsschritte). "mit Prefill verifiziert" = zusätzlich ein echter Lauf mit ~1500 Token Prompt ohne CUDA-OOM (der Compute-Buffer wird teils erst im Lauf angelegt; Laden allein überschätzt den Kontext um 5 bis 25 %). Bei den kleinen Modellen wurde nur bis 16384 mit Lauf verifiziert (Spalte "-" = nicht verifiziert).

| Modell | KV | max ctx nur Laden (alle Layer GPU) | max ctx mit echtem Prefill-Lauf (~1500 Tok) verifiziert | erster Fehlschlag |
|---|---|---|---|---|
| Bonsai 2.5 27B PTQ1_0 | f16 | 28672 | 25600 | Laden 32768 (65/66 Layer); Lauf-OOM (CUDA) ab 28672 |
| Bonsai 2.5 27B PTQ1_0 | q8_0 | 49152 | 45056 | Laden 57344 (65/66 Layer); Lauf-OOM (CUDA) ab 49152 |
| Bonsai 2.5 27B PTQ1_0 | q4_0 | 81920 | 77824 | Laden 98304 (64/66 Layer); Lauf-OOM (CUDA) ab 81920 |
| Bonsai 2.5 27B PQ2_0 | f16 | 8192 | 7168 | Laden 10240 (65/66 Layer); Lauf-OOM (CUDA) ab 8192 |
| Bonsai 2.5 27B PQ2_0 | q8_0 | 16384 | 13312 | Laden 20480 (65/66 Layer); Lauf-OOM (CUDA) ab 14336 |
| Bonsai 2.5 27B PQ2_0 | q4_0 | 28672 | 22528 | Laden 32768 (65/66 Layer); Lauf-OOM (CUDA) ab 25600 |
| qwen3.5:9b | f16 | 40960 | 34816 | Laden 49152 (33/34 Layer); Layer-Offload bei Wiederholung unvollst. ab 36864 |
| qwen3.5:9b | q8_0 | 57344 | 51200 | Laden 65536 (33/34 Layer); Layer-Offload bei Wiederholung unvollst. ab 57344 |
| qwen3.5:9b | q4_0 | 81920 | 81920 | Laden 98304 (33/34 Layer) |
| qwen3.5:4b | f16 | 131072 | 16384 | bis Leiter-Ende ok |
| qwen3.5:4b | q8_0 | 131072 | 16384 | bis Leiter-Ende ok |
| qwen3.5:4b | q4_0 | 131072 | 16384 | bis Leiter-Ende ok |
| gemma3:4b | f16 | 131072 | 16384 | bis Leiter-Ende ok |
| gemma3:4b | q8_0 | 131072 | - | bis Leiter-Ende ok |
| gemma3:4b | q4_0 | 131072 | 16384 | bis Leiter-Ende ok |
| llama3.2:3b | f16 | 49152 | 16384 | Laden 57344 (26/29 Layer) |
| llama3.2:3b | q8_0 | 81920 | - | Laden 98304 (27/29 Layer) |
| llama3.2:3b | q4_0 | 131072 | 16384 | bis Leiter-Ende ok |
| phi4-mini-reasoning:3.8b | f16 | 32768 | 16384 | Laden 40960 (30/33 Layer) |
| phi4-mini-reasoning:3.8b | q8_0 | 65536 | - | Laden 81920 (27/33 Layer) |
| phi4-mini-reasoning:3.8b | q4_0 | 114688 | 16384 | Laden 131072 (30/33 Layer) |

### 1.2 Geschwindigkeit und VRAM (M10), je Kombination 2 Läufe

| Modell | ctx | KV | Status | VRAM nach Lauf (MiB) | Ladezeit s | Decode tok/s (Lauf 1 / 2) | Prefill tok/s (Lauf 1 / 2) | Prompt-Tok |
|---|---|---|---|---|---|---|---|---|
| Bonsai 2.5 27B PTQ1_0 | 2048 | f16 | ok | 6560 | 42.1 | 2.8 / 2.8 | 12.9 / 14.0 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 2048 | q8_0 | ok | 6484 | 35.6 | 2.7 / 2.7 | 13.8 / 11.4 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 2048 | q4_0 | ok | 6452 | 40.6 | 2.8 / 2.8 | 13.9 / 11.3 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | f16 | ok | 6670 | 57.1 | 2.8 / 2.8 | 13.8 / 12.1 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | q8_0 | ok | 6554 | 52.1 | 2.4 / 2.7 | 13.8 / 13.7 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | q4_0 | ok | 6490 | 61.8 | 2.3 / 2.7 | 12.1 / 8.0 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | f16 | ok | 6930 | 35.4 | 2.8 / 2.8 | 14.0 / 10.5 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | q8_0 | ok | 6694 | 38.2 | 2.6 / 2.7 | 13.4 / 14.0 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | q4_0 | ok | 6566 | 56.3 | 2.7 / 2.7 | 12.7 / 10.3 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | f16 | ok | 7470 | 35.0 | 2.8 / 2.8 | 14.0 / 14.0 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | q8_0 | ok | 7017 | 35.5 | 2.8 / 2.8 | 14.0 / 14.0 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | q4_0 | ok | 6740 | 44.2 | 2.8 / 2.8 | 14.0 / 12.1 | 982 |
| Bonsai 2.5 27B PQ2_0 | 2048 | f16 | ok | 7655 | 42.3 | 3.9 / 3.9 | 14.9 / 14.5 | 982 |
| Bonsai 2.5 27B PQ2_0 | 2048 | q8_0 | ok | 7682 | 42.6 | 3.9 / 3.8 | 14.6 / 14.6 | 982 |
| Bonsai 2.5 27B PQ2_0 | 2048 | q4_0 | ok | 7668 | 53.3 | 3.9 / 3.9 | 14.7 / 14.8 | 982 |
| Bonsai 2.5 27B PQ2_0 | 4096 | f16 | ok | 7868 | 75.5 | 3.9 / 3.9 | 15.1 / 12.2 | 982 |
| Bonsai 2.5 27B PQ2_0 | 4096 | q8_0 | ok | 7670 | 55.6 | 3.8 / 3.8 | 13.9 / 14.3 | 982 |
| Bonsai 2.5 27B PQ2_0 | 4096 | q4_0 | ok | 7688 | 89.6 | 3.8 / 3.8 | 13.8 / 11.4 | 982 |
| Bonsai 2.5 27B PQ2_0 | 8192 | f16 | run_failed (CUDA OOM im Lauf) | 7790 (beim Laden) | 55.1 | - | - | - |
| Bonsai 2.5 27B PQ2_0 | 8192 | q8_0 | ok | 7910 | 42.5 | 3.6 / 3.7 | 15.1 / 14.9 | 982 |
| Bonsai 2.5 27B PQ2_0 | 8192 | q4_0 | ok | 7682 | 59.7 | 3.8 / 3.8 | 14.4 / 12.8 | 982 |
| Bonsai 2.5 27B PQ2_0 | 16384 | q8_0 | run_failed (CUDA OOM im Lauf) | 7856 (beim Laden) | 50.7 | - | - | - |
| Bonsai 2.5 27B PQ2_0 | 16384 | q4_0 | ok | 7956 | 68.0 | 3.8 / 3.9 | 15.2 / 15.3 | 982 |
| qwen3.5:9b | 2048 | f16 | ok | 6995 | 37.7 | 6.3 / 6.2 | 51.5 / 51.4 | 982 |
| qwen3.5:9b | 2048 | q8_0 | ok | 6967 | 38.0 | 6.3 / 6.3 | 51.7 / 51.6 | 982 |
| qwen3.5:9b | 2048 | q4_0 | ok | 6951 | 41.6 | 6.3 / 5.5 | 39.0 / 49.7 | 982 |
| qwen3.5:9b | 4096 | f16 | ok | 7061 | 45.5 | 6.2 / 6.2 | 39.7 / 49.4 | 982 |
| qwen3.5:9b | 4096 | q8_0 | ok | 7011 | 53.6 | 5.2 / 6.2 | 31.6 / 41.9 | 982 |
| qwen3.5:9b | 4096 | q4_0 | ok | 6971 | 79.9 | 6.2 / 5.6 | 50.3 / 51.0 | 982 |
| qwen3.5:9b | 8192 | f16 | ok | 7193 | 50.4 | 6.2 / 6.2 | 46.2 / 51.3 | 982 |
| qwen3.5:9b | 8192 | q8_0 | ok | 7075 | 53.5 | 6.2 / 6.2 | 40.2 / 50.8 | 982 |
| qwen3.5:9b | 8192 | q4_0 | ok | 7011 | 39.1 | 6.2 / 6.2 | 40.3 / 47.2 | 982 |
| qwen3.5:9b | 16384 | f16 | ok | 7457 | 39.0 | 4.9 / 5.9 | 35.3 / 36.0 | 982 |
| qwen3.5:9b | 16384 | q8_0 | ok | 7243 | 73.6 | 5.5 / 6.4 | 49.9 / 51.6 | 982 |
| qwen3.5:9b | 16384 | q4_0 | ok | 7115 | 56.6 | 6.3 / 6.4 | 50.7 / 51.5 | 982 |
| qwen3.5:4b | 2048 | f16 | ok | 3814 | 21.2 | 9.7 / 10.5 | 91.6 / 91.5 | 982 |
| qwen3.5:4b | 2048 | q8_0 | ok | 3794 | 20.8 | 10.5 / 10.4 | 91.6 / 63.0 | 982 |
| qwen3.5:4b | 2048 | q4_0 | ok | 3778 | 21.1 | 10.5 / 10.5 | 91.1 / 86.0 | 982 |
| qwen3.5:4b | 4096 | f16 | ok | 3887 | 20.9 | 10.6 / 10.6 | 89.2 / 88.3 | 982 |
| qwen3.5:4b | 4096 | q8_0 | ok | 3832 | 21.8 | 10.5 / 10.5 | 91.6 / 90.4 | 981 |
| qwen3.5:4b | 4096 | q4_0 | ok | 3800 | 21.4 | 10.5 / 9.2 | 64.3 / 73.9 | 982 |
| qwen3.5:4b | 8192 | f16 | ok | 4012 | 27.2 | 8.2 / 10.6 | 60.9 / 91.8 | 982 |
| qwen3.5:4b | 8192 | q8_0 | ok | 3920 | 20.7 | 10.5 / 10.3 | 87.4 / 91.4 | 982 |
| qwen3.5:4b | 8192 | q4_0 | ok | 3848 | 32.2 | 8.6 / 9.1 | 59.1 / 86.0 | 982 |
| qwen3.5:4b | 16384 | f16 | ok | 4276 | 21.4 | 10.3 / 10.5 | 91.4 / 91.0 | 982 |
| qwen3.5:4b | 16384 | q8_0 | ok | 4088 | 32.8 | 8.3 / 10.5 | 88.7 / 91.6 | 982 |
| qwen3.5:4b | 16384 | q4_0 | ok | 3968 | 20.8 | 10.1 / 10.5 | 91.1 / 90.9 | 982 |
| gemma3:4b | 4096 | f16 | ok | 3803 | 21.4 | 11.9 / 11.9 | 100.4 / 100.3 | 980 |
| gemma3:4b | 4096 | q4_0 | ok | 3631 | 22.4 | 11.7 / 11.7 | 106.1 / 71.5 | 980 |
| gemma3:4b | 16384 | f16 | ok | 4049 | 25.6 | 10.3 / 11.8 | 100.4 / 98.9 | 980 |
| gemma3:4b | 16384 | q4_0 | ok | 3719 | 24.5 | 11.6 / 11.6 | 106.3 / 104.7 | 980 |
| llama3.2:3b | 4096 | f16 | ok | 2598 | 12.9 | 14.9 / 14.9 | 115.6 / 115.3 | 950 |
| llama3.2:3b | 4096 | q4_0 | ok | 2280 | 18.4 | 14.7 / 14.3 | 22.9 / 34.9 | 950 |
| llama3.2:3b | 16384 | f16 | ok | 3954 | 12.7 | 14.8 / 14.8 | 115.3 / 115.3 | 950 |
| llama3.2:3b | 16384 | q4_0 | ok | 2692 | 12.9 | 14.7 / 14.6 | 99.2 / 114.3 | 950 |
| phi4-mini-reasoning:3.8b | 4096 | f16 | ok | 3837 | 18.8 | 10.2 / 10.2 | 102.5 / 102.3 | 944 |
| phi4-mini-reasoning:3.8b | 4096 | q4_0 | ok | 3474 | 19.0 | 10.1 / 10.1 | 101.4 / 87.0 | 944 |
| phi4-mini-reasoning:3.8b | 16384 | f16 | ok | 5385 | 18.9 | 10.1 / 10.1 | 102.4 / 102.4 | 944 |
| phi4-mini-reasoning:3.8b | 16384 | q4_0 | ok | 3940 | 19.3 | 10.1 / 10.1 | 101.3 / 101.0 | 944 |

## 2. Tesla M60 (cc 5.2, 1 Chip = 8 GiB, N02, Chips der Endpunkte ollama-m60-gpu8 und gpu9)

Endpunkte blieben idle (Modell entladen, Container liefen). Prefill-Prompt ~980 Token bei ctx 2048, ~1960 Token sonst.

### 2.1 Maximaler Kontext je Modell und KV-Typ (M60)

| Modell | KV | max ctx nur Laden (alle Layer GPU) | max ctx mit echtem Prefill-Lauf (~1500 Tok) verifiziert | erster Fehlschlag |
|---|---|---|---|---|
| Bonsai 2.5 27B PTQ1_0 | f16 | 24576 | 24576 | Laden 28672 (65/66 Layer) |
| Bonsai 2.5 27B PTQ1_0 | q8_0 | 40960 | 40960 | Laden 49152 (65/66 Layer) |
| Bonsai 2.5 27B PTQ1_0 | q4_0 | 65536 | 65536 | Laden 81920 (65/66 Layer) |
| Bonsai 2.5 27B PQ2_0 | f16 | 8192 | 7168 | Laden 10240 (65/66 Layer); Lauf-OOM (CUDA) ab 8192 |
| Bonsai 2.5 27B PQ2_0 | q8_0 | 16384 | 12288 | Laden 20480 (65/66 Layer); Lauf-OOM (CUDA) ab 14336 |
| Bonsai 2.5 27B PQ2_0 | q4_0 | 24576 | 20480 | Laden 28672 (65/66 Layer); Lauf-OOM (CUDA) ab 22528 |
| qwen3.5:9b | f16 | 32768 | 32768 | Laden 40960 (33/34 Layer) |
| qwen3.5:9b | q8_0 | 49152 | 49152 | Laden 57344 (33/34 Layer) |
| qwen3.5:9b | q4_0 | 131072 | 81920 | bis Leiter-Ende ok; Layer-Offload bei Wiederholung unvollst. ab 98304 |
| qwen3.5:4b | f16 | 114688 | 16384 | Laden 131072 (33/34 Layer) |
| qwen3.5:4b | q8_0 | 131072 | 16384 | bis Leiter-Ende ok |
| qwen3.5:4b | q4_0 | 131072 | 16384 | bis Leiter-Ende ok |
| gemma3:4b | f16 | 131072 | 16384 | bis Leiter-Ende ok |
| gemma3:4b | q8_0 | 131072 | - | bis Leiter-Ende ok |
| gemma3:4b | q4_0 | 131072 | 16384 | bis Leiter-Ende ok |
| llama3.2:3b | f16 | 49152 | 16384 | Laden 57344 (26/29 Layer) |
| llama3.2:3b | q8_0 | 81920 | - | Laden 98304 (26/29 Layer) |
| llama3.2:3b | q4_0 | 131072 | 16384 | bis Leiter-Ende ok |
| phi4-mini-reasoning:3.8b | f16 | 32768 | 16384 | Laden 40960 (30/33 Layer) |
| phi4-mini-reasoning:3.8b | q8_0 | 65536 | - | Laden 81920 (27/33 Layer) |
| phi4-mini-reasoning:3.8b | q4_0 | 114688 | 16384 | Laden 131072 (29/33 Layer) |

### 2.2 Geschwindigkeit und VRAM (M60), je Kombination 2 Läufe

| Modell | ctx | KV | Status | VRAM nach Lauf (MiB) | Ladezeit s | Decode tok/s (Lauf 1 / 2) | Prefill tok/s (Lauf 1 / 2) | Prompt-Tok |
|---|---|---|---|---|---|---|---|---|
| Bonsai 2.5 27B PTQ1_0 | 2048 | f16 | ok | 6603 | 67.4 | 7.7 / 7.7 | 36.5 / 38.0 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 2048 | q8_0 | ok | 6548 | 34.7 | 8.4 / 8.4 | 39.8 / 40.2 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 2048 | q4_0 | ok | 6516 | 34.7 | 8.4 / 8.0 | 40.2 / 36.7 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | f16 | ok | 6733 | 40.4 | 8.1 / 8.4 | 39.7 / 39.3 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | q8_0 | ok | 6618 | 58.5 | 7.8 / 7.7 | 40.0 / 39.1 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | q4_0 | ok | 6554 | 61.3 | 7.8 / 7.6 | 39.6 / 38.5 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | f16 | ok | 6993 | 48.1 | 7.7 / 8.4 | 40.4 / 40.4 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | q8_0 | ok | 6758 | 50.0 | 7.9 / 7.8 | 39.6 / 39.4 | 1961 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | q4_0 | ok | 6630 | 56.1 | 7.6 / 7.7 | 39.2 / 39.6 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | f16 | ok | 7513 | 45.8 | 7.9 / 8.1 | 38.6 / 40.0 | 1961 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | q8_0 | ok | 7060 | 49.4 | 8.4 / 8.1 | 40.3 / 39.5 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | q4_0 | ok | 6804 | 35.3 | 8.3 / 8.4 | 41.6 / 40.0 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 2048 | f16 | ok | 7704 | 73.5 | 10.9 / 9.9 | 34.4 / 33.7 | 982 |
| Bonsai 2.5 27B PQ2_0 | 2048 | q8_0 | ok | 7649 | 72.9 | 10.8 / 9.9 | 38.8 / 37.3 | 982 |
| Bonsai 2.5 27B PQ2_0 | 2048 | q4_0 | ok | 7717 | 54.6 | 9.9 / 9.8 | 31.5 / 34.0 | 982 |
| Bonsai 2.5 27B PQ2_0 | 4096 | f16 | ok | 7934 | 56.7 | 11.0 / 10.2 | 42.3 / 41.1 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 4096 | q8_0 | ok | 7719 | 41.4 | 9.7 / 10.8 | 34.8 / 34.7 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 4096 | q4_0 | ok | 7655 | 45.7 | 10.3 / 9.7 | 40.8 / 41.6 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 8192 | f16 | run_failed (CUDA OOM im Lauf) | 7837 (beim Laden) | 71.8 | - | - | - |
| Bonsai 2.5 27B PQ2_0 | 8192 | q8_0 | ok | 7959 | 41.0 | 9.9 / 10.8 | 43.4 / 43.4 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 8192 | q4_0 | ok | 7731 | 62.5 | 10.8 / 10.8 | 16.1 / 17.6 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 16384 | q8_0 | run_failed (CUDA OOM im Lauf) | 7903 (beim Laden) | 42.8 | - | - | - |
| Bonsai 2.5 27B PQ2_0 | 16384 | q4_0 | ok | 8005 | 57.9 | 10.2 / 9.9 | 41.4 / 41.2 | 1962 |
| qwen3.5:9b | 2048 | f16 | ok | 7046 | 37.8 | 17.5 / 17.7 | 133.2 / 145.5 | 982 |
| qwen3.5:9b | 2048 | q8_0 | ok | 7018 | 41.8 | 18.1 / 18.5 | 129.6 / 146.9 | 982 |
| qwen3.5:9b | 2048 | q4_0 | ok | 7002 | 39.1 | 16.5 / 19.6 | 135.3 / 146.3 | 982 |
| qwen3.5:9b | 4096 | f16 | ok | 7112 | 38.2 | 19.9 / 19.2 | 138.2 / 152.6 | 1962 |
| qwen3.5:9b | 4096 | q8_0 | ok | 7054 | 38.1 | 16.8 / 17.3 | 138.6 / 148.7 | 1962 |
| qwen3.5:9b | 4096 | q4_0 | ok | 7022 | 39.3 | 17.7 / 17.5 | 146.2 / 140.0 | 1961 |
| qwen3.5:9b | 8192 | f16 | ok | 7244 | 49.2 | 19.8 / 19.8 | 153.0 / 141.9 | 1961 |
| qwen3.5:9b | 8192 | q8_0 | ok | 7126 | 69.6 | 19.6 / 19.6 | 152.7 / 144.3 | 1962 |
| qwen3.5:9b | 8192 | q4_0 | ok | 7062 | 65.4 | 19.6 / 19.4 | 152.7 / 138.3 | 1962 |
| qwen3.5:9b | 16384 | f16 | ok | 7508 | 37.1 | 17.4 / 19.5 | 136.5 / 148.6 | 1962 |
| qwen3.5:9b | 16384 | q8_0 | ok | 7294 | 49.9 | 17.0 / 19.7 | 150.5 / 141.8 | 1962 |
| qwen3.5:9b | 16384 | q4_0 | ok | 7166 | 37.4 | 17.1 / 17.6 | 137.2 / 150.9 | 1962 |
| qwen3.5:4b | 2048 | f16 | ok | 3865 | 25.3 | 24.6 / 30.7 | 240.3 / 248.7 | 982 |
| qwen3.5:4b | 2048 | q8_0 | ok | 3837 | 20.4 | 24.0 / 24.5 | 196.3 / 210.1 | 982 |
| qwen3.5:4b | 2048 | q4_0 | ok | 3821 | 20.5 | 29.9 / 27.2 | 248.7 / 213.6 | 982 |
| qwen3.5:4b | 4096 | f16 | ok | 3931 | 24.6 | 25.9 / 30.5 | 240.0 / 264.1 | 1962 |
| qwen3.5:4b | 4096 | q8_0 | ok | 3875 | 20.3 | 24.8 / 25.4 | 236.0 / 237.0 | 1962 |
| qwen3.5:4b | 4096 | q4_0 | ok | 3843 | 21.6 | 30.6 / 30.4 | 264.2 / 231.9 | 1962 |
| qwen3.5:4b | 8192 | f16 | ok | 4063 | 21.7 | 24.6 / 25.7 | 228.5 / 244.2 | 1962 |
| qwen3.5:4b | 8192 | q8_0 | ok | 3963 | 22.3 | 30.9 / 30.7 | 264.8 / 228.2 | 1962 |
| qwen3.5:4b | 8192 | q4_0 | ok | 3899 | 41.7 | 30.6 / 29.9 | 265.4 / 262.5 | 1962 |
| qwen3.5:4b | 16384 | f16 | ok | 4327 | 20.2 | 31.1 / 31.1 | 266.8 / 261.1 | 1961 |
| qwen3.5:4b | 16384 | q8_0 | ok | 4139 | 25.2 | 25.5 / 30.5 | 263.4 / 220.2 | 1962 |
| qwen3.5:4b | 16384 | q4_0 | ok | 4011 | 39.8 | 24.6 / 30.2 | 255.0 / 263.1 | 1962 |
| gemma3:4b | 4096 | f16 | ok | 3846 | 20.4 | 29.4 / 30.5 | 242.6 / 266.3 | 1960 |
| gemma3:4b | 4096 | q4_0 | ok | 3675 | 33.6 | 26.0 / 27.4 | 259.8 / 265.1 | 1960 |
| gemma3:4b | 16384 | f16 | ok | 4098 | 22.0 | 32.9 / 30.0 | 267.2 / 242.5 | 1960 |
| gemma3:4b | 16384 | q4_0 | ok | 3762 | 27.5 | 26.4 / 25.6 | 278.1 / 257.9 | 1960 |
| llama3.2:3b | 4096 | f16 | ok | 2641 | 18.5 | 44.6 / 38.2 | 348.6 / 339.8 | 1886 |
| llama3.2:3b | 4096 | q4_0 | ok | 2324 | 14.4 | 34.3 / 42.6 | 334.1 / 361.6 | 1886 |
| llama3.2:3b | 16384 | f16 | ok | 3997 | 23.8 | 38.4 / 37.3 | 340.7 / 336.3 | 1886 |
| llama3.2:3b | 16384 | q4_0 | ok | 2736 | 17.2 | 35.5 / 42.6 | 359.7 / 348.2 | 1886 |
| phi4-mini-reasoning:3.8b | 4096 | f16 | ok | 3880 | 25.6 | 27.6 / 27.5 | 298.5 / 300.5 | 1844 |
| phi4-mini-reasoning:3.8b | 4096 | q4_0 | ok | 3517 | 24.7 | 30.8 / 27.3 | 306.0 / 291.0 | 1844 |
| phi4-mini-reasoning:3.8b | 16384 | f16 | ok | 5428 | 19.9 | 27.9 / 28.1 | 298.2 / 303.4 | 1844 |
| phi4-mini-reasoning:3.8b | 16384 | q4_0 | ok | 3983 | 23.2 | 28.5 / 26.7 | 293.7 / 290.6 | 1844 |

## 3. Mehrere Einzelinstanzen gleichzeitig (Aggregat-Durchsatz, Ladezeit)

Je Instanz ein Chip, eigener Container und Port, ctx 4096, KV q4_0. Zuerst Solo-Referenz (eine Instanz allein geladen und gemessen), dann alle Instanzen gleichzeitig geladen und gleichzeitig mit 150-Token-Decode bzw. ~1000/2000-Token-Prefill belastet (2 Wiederholungen).

| GPU / Modell | Instanzen | Decode je Instanz tok/s (gleichzeitig) | Decode Summe | Solo-Decode | Skalierung | Prefill Summe tok/s | Solo-Prefill | Ladezeit solo -> gleichzeitig |
|---|---|---|---|---|---|---|---|---|
| 4x M10, Bonsai PTQ1_0 | 4 | 2,70 bis 2,75 | **10,9** (10,92 / 10,87) | 2,74 | 3,98x | 53,3 | 13,8 | 34,8 s -> 125,5 s (3,6x) |
| 4x M10, qwen3.5:9b | 4 | 6,30 bis 6,47 | **25,5** (25,52 / 25,51) | 6,37 | 4,0x | 195,9 | 51,7 | 37,0 s -> 135,8 s (3,7x) |
| 2x M60 (gpu8+gpu9), Bonsai PTQ1_0 | 2 | 7,94 bis 8,50 | **16,9 / 16,1** | 8,0 (7,65 / 8,34) | 2,0x | 81,7 / 79,4 | 42,0 | 33,8 s -> 70,5 s (2,1x) |
| 2x M60 (gpu8+gpu9), qwen3.5:9b | 2 | 17,2 bis 19,6 | **39,0 / 34,5** | 19,4 | 1,8 bis 2,0x | 271 / 295 | 150 | 38,7 s -> 75 s (1,9x) |

* **Decode skaliert verlustfrei** (4 M10: 3,98x; 2 M60: bis 2,0x). Die x1-Gen1-Anbindung der Board-Chips spielt für Decode keine Rolle.
* **Laden ist die einzige Port-Konkurrenz:** gleichzeitiges Laden dauert ~N-mal so lange wie Einzelladen (N = Chips am gleichen Board: M10 3,6x bei 4, M60 2,1x bei 2). Ein Kaltstart von 4 M10-Instanzen kostet also ~2 Minuten statt ~35 s. Rolling Restarts (eine Instanz nach der anderen) umgehen das.
* Die Host-CPU (N04 und N02: je 4 Kerne) war bei 4 Instanzen nicht der Engpass, weil M10/M60 GPU-gebunden decodieren. Bei schnellen GPUs wird sie es: siehe Abschnitt 4 (RTX 2060 brach ab, sobald mehrere Instanzen/Ladevorgänge parallel liefen). Für 8 bis 12 Instanzen je Host `LLAMA_ARG_THREADS` auf 1 bis 2 senken; das wurde nicht gemessen.

## 4. RTX 2060 und RTX 3060 (zuletzt, 12 GiB)

RTX 2060: Chip der Instanz `ollama-2060a` (GPU-6cf8a010...). RTX 3060: GPU-6e62055a... aus der Instanz `ollama` (Port 11434, `qwen3.6:35b` vorher entladen, danach neu geladen; `/api/ps`: voll im VRAM). Prefill-Prompt ~1960 Token (ctx 2048: ~980). **gpt-oss:20b passt nicht** (Ollama verlangt einen 13,8-GB-CUDA-Puffer, `cudaMalloc failed: out of memory`, getestet mit q4_0 und f16 bei ctx 4096 auf beiden RTX).

**RTX 2060, saubere Solo-Messung** (nichts anderes lief auf dem Host; **maßgeblich**):

| Modell | ctx | KV | Status | VRAM nach Lauf (MiB) | Ladezeit s | Decode tok/s (Lauf 1 / 2) | Prefill tok/s (Lauf 1 / 2) | Prompt-Tok |
|---|---|---|---|---|---|---|---|---|
| Bonsai 2.5 27B PTQ1_0 | 4096 | f16 | ok | 6432 | 34.7 | 34.3 / 34.3 | 285.7 / 285.3 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | q4_0 | ok | 6256 | 34.9 | 34.0 / 33.8 | 287.0 / 286.2 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 4096 | f16 | ok | 7634 | 41.2 | 23.8 / 23.7 | 320.8 / 319.9 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 4096 | q4_0 | ok | 7458 | 41.4 | 23.7 / 23.5 | 320.2 / 319.5 | 1962 |
| qwen3.5:9b | 4096 | f16 | ok | 6948 | 37.3 | 49.0 / 48.9 | 963.2 / 963.1 | 1962 |
| qwen3.5:9b | 4096 | q4_0 | ok | 6862 | 37.7 | 48.4 / 48.4 | 960.3 / 960.6 | 1962 |

**RTX 2060, Hauptmatrix: nicht belastbar.** Diese Läufe liefen parallel zu 4 M10-Verifikationsläufen, dem RTX-3060-Lauf und einem Modell-Reload auf N04 (4 CPU-Kerne). Decode schwankt für identische Konfigurationen zwischen 11 und 34 tok/s (z. B. Bonsai PTQ1_0 ctx 4096 q8_0: 33,7 / 12,4), die Solo-Messung ist dagegen stabil (34,0 / 34,3). Die RTX-2060-Werte der Tabelle sind daher bei CPU-Konkurrenz nach unten verfälscht; sie belegen nebenbei, dass schnelle GPUs auf einem 4-Kern-Host mit mehreren Instanzen CPU-limitiert werden.

| Modell | ctx | KV | Status | VRAM nach Lauf (MiB) | Ladezeit s | Decode tok/s (Lauf 1 / 2) | Prefill tok/s (Lauf 1 / 2) | Prompt-Tok |
|---|---|---|---|---|---|---|---|---|
| Bonsai 2.5 27B PTQ1_0 | 2048 | f16 | ok | 6302 | 38.8 | 34.3 / 34.2 | 228.5 / 227.4 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 2048 | q8_0 | ok | 6250 | 41.2 | 34.1 / 33.9 | 227.9 / 227.6 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 2048 | q4_0 | ok | 6218 | 34.8 | 12.6 / 18.9 | 167.4 / 221.6 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | f16 | ok | 6410 | 39.9 | 33.8 / 34.2 | 286.6 / 285.8 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | q8_0 | ok | 6320 | 37.8 | 33.7 / 12.4 | 216.4 / 268.6 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | q4_0 | ok | 6256 | 39.1 | 21.6 / 21.4 | 272.6 / 265.9 | 1961 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | f16 | ok | 6310 | 42.0 | 16.7 / 33.6 | 285.4 / 277.9 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | q8_0 | ok | 6332 | 35.2 | 17.7 / 19.9 | 246.4 / 268.6 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | q4_0 | ok | 6332 | 40.8 | 33.9 / 33.6 | 287.0 / 237.3 | 1961 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | f16 | ok | 6506 | 42.8 | 33.8 / 33.4 | 285.3 / 284.2 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | q8_0 | ok | 6506 | 39.3 | 26.9 / 21.4 | 268.6 / 266.9 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | q4_0 | ok | 6506 | 44.6 | 30.4 / 33.6 | 285.6 / 284.9 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 2048 | f16 | ok | 7504 | 43.3 | 23.9 / 19.1 | 250.6 / 172.8 | 982 |
| Bonsai 2.5 27B PQ2_0 | 2048 | q8_0 | ok | 7452 | 44.7 | 14.8 / 17.8 | 232.8 / 222.6 | 982 |
| Bonsai 2.5 27B PQ2_0 | 2048 | q4_0 | ok | 7420 | 47.3 | 15.1 / 12.6 | 205.4 / 181.8 | 982 |
| Bonsai 2.5 27B PQ2_0 | 4096 | f16 | ok | 7634 | 46.3 | 19.0 / 17.7 | 320.8 / 240.4 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 4096 | q8_0 | ok | 7522 | 45.1 | 23.7 / 11.4 | 248.2 / 241.1 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 4096 | q4_0 | ok | 7458 | 45.4 | 23.7 / 23.5 | 320.6 / 304.1 | 1960 |
| Bonsai 2.5 27B PQ2_0 | 8192 | f16 | ok | 7534 | 47.3 | 14.6 / 16.1 | 272.2 / 305.6 | 1961 |
| Bonsai 2.5 27B PQ2_0 | 8192 | q8_0 | ok | 7512 | 47.2 | 14.6 / 18.4 | 273.2 / 306.1 | 1961 |
| Bonsai 2.5 27B PQ2_0 | 8192 | q4_0 | ok | 7534 | 47.9 | 23.7 / 23.4 | 320.4 / 241.6 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 16384 | f16 | ok | 7708 | 46.1 | 23.6 / 14.7 | 296.6 / 295.7 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 16384 | q8_0 | ok | 7708 | 47.3 | 15.8 / 14.6 | 273.0 / 290.5 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 16384 | q4_0 | ok | 7708 | 42.2 | 11.4 / 23.5 | 239.7 / 316.4 | 1962 |
| qwen3.5:9b | 2048 | f16 | ok | 6882 | 37.3 | 48.8 / 48.9 | 748.3 / 748.2 | 981 |
| qwen3.5:9b | 2048 | q8_0 | ok | 6858 | 37.4 | 48.6 / 48.6 | 747.0 / 747.3 | 982 |
| qwen3.5:9b | 2048 | q4_0 | ok | 6842 | 40.4 | 29.8 / 24.1 | 444.5 / 518.3 | 982 |
| qwen3.5:9b | 4096 | f16 | ok | 6948 | 39.3 | 40.9 / 23.3 | 659.9 / 703.8 | 1962 |
| qwen3.5:9b | 4096 | q8_0 | ok | 6894 | 37.4 | 23.4 / 23.0 | 696.4 / 698.7 | 1962 |
| qwen3.5:9b | 4096 | q4_0 | ok | 6862 | 41.2 | 48.5 / 48.3 | 957.8 / 956.1 | 1961 |
| qwen3.5:9b | 8192 | f16 | ok | 6902 | 42.8 | 28.4 / 23.2 | 631.5 / 614.0 | 1962 |
| qwen3.5:9b | 8192 | q8_0 | ok | 7020 | 43.4 | 29.8 / 29.9 | 822.1 / 821.3 | 1962 |
| qwen3.5:9b | 8192 | q4_0 | ok | 7020 | 43.6 | 48.0 / 25.0 | 941.7 / 587.7 | 1962 |
| qwen3.5:9b | 16384 | f16 | ok | 7108 | 37.6 | 48.5 / 48.2 | 905.8 / 941.3 | 1962 |
| qwen3.5:9b | 16384 | q8_0 | ok | 7108 | 37.9 | 48.6 / 48.6 | 941.9 / 941.3 | 1961 |
| qwen3.5:9b | 16384 | q4_0 | ok | 7108 | 38.2 | 48.4 / 48.0 | 940.7 / 892.9 | 1962 |
| qwen3.5:4b | 4096 | f16 | ok | 3868 | 24.5 | 48.6 / 48.6 | 1189.8 / 1188.4 | 1961 |
| qwen3.5:4b | 4096 | q8_0 | ok | 3816 | 24.8 | 46.5 / 47.2 | 1163.6 / 1169.0 | 1962 |
| qwen3.5:4b | 4096 | q4_0 | ok | 3784 | 21.1 | 77.5 / 77.4 | 1308.9 / 884.9 | 1962 |
| qwen3.5:4b | 16384 | f16 | ok | 4032 | 26.5 | 47.5 / 47.2 | 1214.0 / 1311.5 | 1962 |
| qwen3.5:4b | 16384 | q8_0 | ok | 4032 | 21.2 | 47.8 / 46.5 | 1218.1 / 1217.6 | 1962 |
| qwen3.5:4b | 16384 | q4_0 | ok | 4032 | 27.0 | 27.9 / 27.4 | 938.6 / 935.9 | 1962 |
| gpt-oss:20b | 4096 | f16 | load_failed (CUDA OOM im Lauf) | None (beim Laden) | None | - | - | - |
| gpt-oss:20b | 4096 | q4_0 | load_failed (CUDA OOM im Lauf) | None (beim Laden) | None | - | - | - |

**RTX 3060** (lief teils parallel zur 2060, Werte stabil):

| Modell | ctx | KV | Status | VRAM nach Lauf (MiB) | Ladezeit s | Decode tok/s (Lauf 1 / 2) | Prefill tok/s (Lauf 1 / 2) | Prompt-Tok |
|---|---|---|---|---|---|---|---|---|
| Bonsai 2.5 27B PTQ1_0 | 2048 | f16 | ok | 6323 | 34.0 | 38.9 / 39.2 | 236.0 / 244.3 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 2048 | q8_0 | ok | 6271 | 35.9 | 38.8 / 38.8 | 241.9 / 243.3 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 2048 | q4_0 | ok | 6239 | 37.5 | 38.6 / 38.7 | 242.6 / 243.3 | 982 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | f16 | ok | 6453 | 35.8 | 39.2 / 40.6 | 328.1 / 319.6 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | q8_0 | ok | 6341 | 35.8 | 37.7 / 38.9 | 315.1 / 342.3 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 4096 | q4_0 | ok | 6277 | 38.7 | 40.6 / 39.2 | 320.8 / 318.7 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | f16 | ok | 6353 | 37.5 | 41.8 / 42.8 | 343.3 / 342.8 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | q8_0 | ok | 6353 | 34.1 | 42.6 / 38.8 | 309.2 / 316.2 | 1961 |
| Bonsai 2.5 27B PTQ1_0 | 8192 | q4_0 | ok | 6353 | 40.8 | 40.0 / 42.8 | 343.1 / 342.4 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | f16 | ok | 6527 | 37.1 | 42.6 / 42.7 | 343.3 / 342.8 | 1961 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | q8_0 | ok | 6527 | 35.4 | 38.4 / 38.6 | 312.6 / 313.6 | 1962 |
| Bonsai 2.5 27B PTQ1_0 | 16384 | q4_0 | ok | 6527 | 42.3 | 38.9 / 38.7 | 318.0 / 318.2 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 2048 | f16 | ok | 7525 | 42.8 | 30.9 / 30.9 | 260.9 / 270.4 | 982 |
| Bonsai 2.5 27B PQ2_0 | 2048 | q8_0 | ok | 7473 | 42.6 | 32.9 / 32.6 | 295.0 / 294.9 | 982 |
| Bonsai 2.5 27B PQ2_0 | 2048 | q4_0 | ok | 7441 | 42.7 | 32.9 / 32.8 | 294.5 / 294.7 | 982 |
| Bonsai 2.5 27B PQ2_0 | 4096 | f16 | ok | 7655 | 41.1 | 31.1 / 31.2 | 365.5 / 365.6 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 4096 | q8_0 | ok | 7543 | 47.7 | 32.8 / 32.9 | 394.8 / 393.9 | 1960 |
| Bonsai 2.5 27B PQ2_0 | 4096 | q4_0 | ok | 7479 | 45.1 | 32.8 / 32.2 | 391.0 / 347.6 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 8192 | f16 | ok | 7555 | 45.4 | 30.7 / 32.2 | 388.1 / 360.7 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 8192 | q8_0 | ok | 7555 | 43.3 | 30.6 / 31.3 | 354.4 / 394.3 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 8192 | q4_0 | ok | 7555 | 48.8 | 32.8 / 32.9 | 395.4 / 395.1 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 16384 | f16 | ok | 7729 | 45.5 | 29.9 / 30.3 | 357.3 / 353.9 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 16384 | q8_0 | ok | 7729 | 44.2 | 32.9 / 32.6 | 395.3 / 394.8 | 1962 |
| Bonsai 2.5 27B PQ2_0 | 16384 | q4_0 | ok | 7729 | 41.3 | 31.8 / 30.9 | 361.1 / 363.4 | 1962 |
| qwen3.5:9b | 2048 | f16 | ok | 6903 | 39.3 | 57.4 / 57.4 | 891.8 / 891.8 | 982 |
| qwen3.5:9b | 2048 | q8_0 | ok | 6879 | 39.6 | 51.9 / 51.3 | 805.9 / 808.6 | 982 |
| qwen3.5:9b | 2048 | q4_0 | ok | 6863 | 37.2 | 56.9 / 57.4 | 895.9 / 894.2 | 982 |
| qwen3.5:9b | 4096 | f16 | ok | 6969 | 37.1 | 52.5 / 53.7 | 1094.6 / 1219.7 | 1962 |
| qwen3.5:9b | 4096 | q8_0 | ok | 6915 | 38.4 | 51.6 / 54.0 | 1094.8 / 1202.1 | 1962 |
| qwen3.5:9b | 4096 | q4_0 | ok | 6883 | 40.0 | 57.1 / 57.1 | 1213.8 / 1213.5 | 1962 |
| qwen3.5:9b | 8192 | f16 | ok | 7041 | 37.4 | 54.4 / 51.8 | 1083.2 / 1107.9 | 1962 |
| qwen3.5:9b | 8192 | q8_0 | ok | 7041 | 38.1 | 51.6 / 57.4 | 1194.3 / 1201.7 | 1962 |
| qwen3.5:9b | 8192 | q4_0 | ok | 7041 | 37.1 | 51.9 / 51.8 | 1121.4 / 1121.5 | 1962 |
| qwen3.5:9b | 16384 | f16 | ok | 7027 | 42.7 | 57.5 / 57.3 | 1216.6 / 1217.7 | 1962 |
| qwen3.5:9b | 16384 | q8_0 | ok | 7129 | 37.2 | 51.9 / 51.6 | 1124.6 / 1064.6 | 1962 |
| qwen3.5:9b | 16384 | q4_0 | ok | 7129 | 37.8 | 53.1 / 51.8 | 1067.2 / 1113.7 | 1962 |
| qwen3.5:4b | 4096 | f16 | ok | 3887 | 20.6 | 88.5 / 77.4 | 1631.4 / 1432.6 | 1962 |
| qwen3.5:4b | 4096 | q8_0 | ok | 3835 | 20.9 | 77.4 / 74.9 | 1095.9 / 1385.7 | 1962 |
| qwen3.5:4b | 4096 | q4_0 | ok | 3803 | 22.1 | 74.5 / 71.4 | 1373.8 / 1341.1 | 1962 |
| qwen3.5:4b | 16384 | f16 | ok | 4053 | 25.2 | 89.6 / 89.4 | 1609.6 / 1615.1 | 1962 |
| qwen3.5:4b | 16384 | q8_0 | ok | 4053 | 26.0 | 76.4 / 76.2 | 1465.5 / 1475.0 | 1962 |
| qwen3.5:4b | 16384 | q4_0 | ok | 4053 | 27.8 | 89.0 / 89.4 | 1607.2 / 1613.1 | 1962 |
| gpt-oss:20b | 4096 | f16 | load_failed (CUDA OOM im Lauf) | None (beim Laden) | None | - | - | - |
| gpt-oss:20b | 4096 | q4_0 | load_failed (CUDA OOM im Lauf) | None (beim Laden) | None | - | - | - |

## 5. Auswertung

### 5.1 Abhängigkeit von KV-Typ und Kontextgröße

Mittelwerte über alle Läufe je Modell (ctx 2048 bis 16384, Läufe 1 und 2):

| GPU / Modell | Decode f16 / q8_0 / q4_0 | Prefill f16 / q8_0 / q4_0 | Decode ctx 2k / 4k / 8k / 16k |
|---|---|---|---|
| M10 Bonsai PTQ1_0 | 2,79 / 2,67 / 2,69 | 13,2 / 13,5 / 11,8 | 2,75 / 2,63 / 2,71 / 2,77 |
| M10 Bonsai PQ2_0 | 3,90 / 3,77 / 3,82 | 14,2 / 14,6 / 14,1 | 3,87 / 3,84 / 3,71 / 3,83 |
| M10 qwen3.5:9b | 6,04 / 6,05 / 6,08 | 45,1 / 46,2 / 47,5 | 6,16 / 5,95 / 6,21 / 5,90 |
| M60 Bonsai PTQ1_0 | 8,00 / 8,05 / 7,97 | 39,1 / 39,7 / 39,4 | 8,08 / 7,89 / 7,86 / 8,20 |
| M60 Bonsai PQ2_0 | 10,52 / 10,32 / 10,18 | 37,9 / 38,7 / 33,0 | 10,22 / 10,28 / 10,57 / 10,07 |
| M60 qwen3.5:9b | 18,9 / 18,3 / 18,1 | 143,7 / 144,1 / 143,4 | 18,0 / 18,1 / 19,6 / 18,0 |
| RTX 3060 Bonsai PTQ1_0 | 41,0 / 39,1 / 39,7 | 313 / 299 / 306 | 38,8 / 39,4 / 41,5 / 40,0 |
| RTX 3060 qwen3.5:9b | 55,3 / 52,7 / 54,6 | 1090 / 1062 / 1080 | 55,4 / 54,4 / 53,2 / 53,9 |

* **KV-Typ:** auf M10/M60 kein messbarer Unterschied (<=3 % bei Decode, Prefill-Streuung +-10 % ohne Muster). Auf der RTX 3060 liegt q8_0 bei qwen3.5:9b im Mittel ~4 % (einzelne Läufe bis ~10 %) unter f16/q4_0 (51,6 gegenüber 57,4 tok/s bei ctx 2048; Ursache nicht untersucht), bei Bonsai PQ2_0 ist f16 auf der 3060 minimal langsamer (30,9 gegenüber 32,4). Praktisch gilt: **q4_0 ist auf Maxwell die richtige Wahl, weil er kostenlos ist und den meisten Kontext erlaubt.**
* **Kontextgröße:** Decode und Prefill ändern sich zwischen ctx 2048 und 16384 nicht (Schwankungen im Rauschen). Die konfigurierte Kontextgröße kostet nur VRAM, nicht Rechenzeit, solange der Kontext nicht gefüllt wird. Prefill ist bei ctx 2048 mit 980-Token-Prompt auf der 3060 etwas niedriger (243 gegenüber 320 tok/s), weil der Prompt kleiner ist (Anlaufkosten); auf M10/M60 ohne Effekt.
* **VRAM je KV-Typ** (Bonsai PTQ1_0/PQ2_0, 16 Attention-Layer): f16 ~65 MiB, q8_0 ~35 MiB, q4_0 ~19 MiB je 1000 Token Kontext; qwen3.5:9b (hybrid, wenige Attention-Layer): f16 ~33, q8_0 ~18, q4_0 ~10 MiB je 1000 Token. Gewichte: PTQ1_0 5,8 GiB, PQ2_0 7,0 GiB (die GGUF-Dateien enthalten den MTP-Kopf, daher etwas mehr als die genannten 5,5/6,7 GiB), qwen3.5:9b 5,6 GiB. Dazu kommen CUDA-Kontext und Compute-Buffer (~0,4 bis 0,8 GiB). PQ2_0 lässt auf 8 GiB nur ~0,5 GiB für KV frei, daher die kleinen Kontexte.
* **Geladen heißt nicht lauffähig:** PQ2_0 f16 ctx 8192 und PQ2_0 q8_0 ctx 16384 laden komplett (66/66 Layer, 7,8 bis 7,9 GiB), brechen aber im ersten Prefill mit `CUDA error: out of memory` ab (M10 und M60 identisch). Wer dicht an der Grenze fährt, braucht ~10 bis 15 % Reserve (die Tabellen oben nennen den verifizierten Wert).
* Die Probe ist nicht vollständig deterministisch: qwen3.5:9b q4_0 ctx 131072 lud einmal auf M60 komplett (34/34), bei der Wiederholung nicht mehr. Verbindlich ist die Spalte "mit Prefill verifiziert".

### 5.2 Abstand zu den Multi-GPU-Werten (Bonsai, Decode)

| Konfiguration | Decode tok/s | Quelle |
|---|---|---|
| 1x M10 PTQ1_0 | 2,56 | bekannt |
| **1x M10 PTQ1_0, Einzelinstanz** | **2,7** (2,63 bis 2,79) | diese Messung |
| 1x M10 PQ2_0, Einzelinstanz | 3,8 (3,7 bis 3,9) | diese Messung |
| 1x M60 PTQ1_0 | 8,17 | bekannt |
| **1x M60 PTQ1_0, Einzelinstanz** | **7,9 bis 8,1** | diese Messung |
| 2x M60 Pool PQ2_0 | 10,9 | bekannt |
| 4x M60 Pool PQ2_0 | 11,1 | bekannt |
| **1x M60 PQ2_0, Einzelinstanz** | **10,3** (9,7 bis 10,8) | diese Messung |
| RTX 2060 PTQ1_0 / PQ2_0 | 29,3 / 21,3 | bekannt |
| **RTX 2060 Solo PTQ1_0 / PQ2_0** | **34,0 / 23,7** | diese Messung (+16 % / +11 %) |
| RTX 3060 PTQ1_0 | 35,7 | bekannt |
| **RTX 3060 PTQ1_0 / PQ2_0** | **39 bis 42 / 31 bis 33** | diese Messung (+10 bis +17 %) |

* Der Pool bringt gegenüber dem Einzelchip bei Bonsai **praktisch nichts** (+6 % mit 2 Chips, +8 % mit 4 Chips): Die Pipeline-/Transferkosten fressen den Parallelitätsgewinn, weil beim Decode immer nur ein Chip arbeitet. Pro Chip ist der Pool damit 2 bis 4 Mal ineffizienter.
* Die Einzelwerte liegen gleich oder leicht über den früheren Referenzwerten (M10 +5 %, RTX +10 bis +16 %); Ursache nicht untersucht (anderer Image-Stand der Referenzen möglich).
* **Prefill** ist auf M10/M60 der eigentliche Schwachpunkt: Bonsai ~14 tok/s (M10) bzw. ~40 tok/s (M60), also ~70 s (M10) bzw. ~50 s (M60) für einen 2000-Token-Prompt. RTX 2060: ~290 bis 320, RTX 3060: ~320 bis 395 tok/s. Die Prefill-Werte des Pools wurden nicht neu gemessen und sind hier nicht verglichen.
* Zum Rest der Modelle (M10 / M60 / RTX 3060 Decode tok/s): qwen3.5:9b 6,1 / 18,5 / 54; qwen3.5:4b 10,2 / 28 / 80; gemma3:4b 11,6 / 28,5 / nicht gemessen; llama3.2:3b 14,7 / 39,6 / nicht gemessen; phi4-mini-reasoning:3.8b 10,1 / 28 / nicht gemessen.

## 6. Empfehlung

**Für M10 und M60 gilt: Einzelinstanz pro Chip mit kleinem Kontext statt Pool, sobald das Modell mit KV-Cache in 8 GiB passt.**

1. **Agenten / kurze Kontexte (<=8k bis 16k), Bonsai 27B:** Pro M60-Chip eine Instanz (PQ2_0, q4_0, ctx 8192 bis 16384: 10,3 tok/s, 7,4 bis 7,7 GiB; oder PTQ1_0, q4_0, ctx bis 32768 bei 8 tok/s, 6,8 GiB). N02 mit 12 M60-Chips ergäbe 12 parallele Sitzungen mit zusammen ~120 tok/s (12 x 10,3, linear extrapoliert aus dem gemessenen 2x-Test) statt eines Pools mit ~11 tok/s. Das ist ~10x mehr Durchsatz für dieselbe Hardware und ein einzelner Agent sieht keine Einbußen (der Pool war nicht schneller).
2. **M10 (2,7 bis 3,8 tok/s für Bonsai):** für interaktive Nutzung zu langsam. Sinnvoll sind (a) 8 Einzelinstanzen für Batch-/Hintergrundagenten (gemessen 4 x 2,7 = 10,9 tok/s, 8 Instanzen: ~22 bis 30 tok/s aggregiert) oder (b) kleine Modelle auf den M10-Chips: qwen3.5:9b 6,1, gemma3:4b 11,6, llama3.2:3b 14,7 tok/s, jeweils pro Chip (4 Chips aggregiert 25 tok/s für 9b). Prefill von 14 tok/s (Bonsai) bzw. ~50 bis 100 tok/s (9b/4b) verlangt Prompt-Caching und kurze System-Prompts.
3. **Kontextbudget je 8-GiB-Chip** (verifizierter Wert, empfohlen ~75 % davon): PTQ1_0 q4_0 65 bis 78k, q8_0 41 bis 45k, f16 25k; PQ2_0 q4_0 20 bis 22k, q8_0 12 bis 13k, f16 7k; qwen3.5:9b q4_0 ~80k, q8_0 ~49 bis 51k, f16 ~33k. **PQ2_0 ist wegen der 7 GiB Gewichte nur für Kontexte bis ~16k geeignet; für längere Kontexte PTQ1_0 mit q4_0 oder den Pool.**
4. **Pool nur noch einsetzen, wenn** (a) der Kontext die Einzelchip-Grenzen übersteigt (>20k bei PQ2_0, >65k bei PTQ1_0), (b) das Modell > 8 GiB ist (qwen3.6:35b, llama4:scout; Einzelchip unmöglich), oder (c) die Latenz einer einzelnen Anfrage zählt, die Parallelität aber nicht, und der Pool durch MTP/Spekulation (hier nicht gemessen, `OLLAMA_DRAFT_NUM_PREDICT=0`) einen Vorsprung hat.
5. **Betrieb vieler Einzelinstanzen:** (i) Kaltstart/Reload der 4 Chips eines Boards gestaffelt, nicht gleichzeitig (Ladezeit ~N-fach durch den gemeinsamen x1-Port: 35 s solo, 125 s bei 4 gleichzeitig); (ii) Hosts haben nur 4 CPU-Kerne: für 8 bis 12 Instanzen `LLAMA_ARG_THREADS` auf 1 bis 2 reduzieren und vorab prüfen, besonders auf schnellen Karten (RTX 2060 verlor bei CPU-Konkurrenz bis zu 60 % Decode); (iii) einen Lastverteiler mit Sticky-Sessions je Agent einsetzen, damit der Prompt-Cache der Instanz genutzt wird (Prefill ist der teuerste Schritt); (iv) 10 bis 15 % VRAM-Reserve gegenüber den verifizierten Kontextgrenzen lassen (CUDA-OOM im ersten Prefill, siehe 5.1).
6. **RTX (12 GiB):** auf einer 3060 laufen Bonsai PTQ1_0/PQ2_0 mit 16k Kontext (alle KV-Typen, 6,5 bis 7,7 GiB) und qwen3.5:9b mit 54 tok/s problemlos als Einzelinstanz; die Pool-Verteilung lohnt hier nur für das, was nicht auf 12 GiB passt (gpt-oss:20b, qwen3.6:35b).

## 7. Methodik und Einschränkungen

* Je Kombination: ein Lade-Request (`Hallo`, 2 Token; Ladezeit aus `load_duration`), danach 2 Wiederholungen aus Decode (150 Token greedy, `think=false`, kurzer Prompt; alle Läufe erzeugten 150 Token) und Prefill (~980 bzw. ~1960 Token, zufällige Id vorn gegen Prompt-Cache, 8 Ausgabetoken, `prompt_eval_count/prompt_eval_duration`). Die Tabellen zeigen beide Läufe. VRAM: `nvidia-smi --id=<UUID>` nach dem Lauf (Spalte "VRAM nach Lauf") bzw. direkt nach dem Laden (bei Fehlschlägen). "Layer: N/N" aus dem Log (`offloaded N/N layers to GPU`) und `/api/ps` (`size_vram == size`) bestätigten bei allen "ok"-Zeilen die vollständige Einzelgerät-Auslagerung.
* Mehrere GPUs liefen gleichzeitig (jede in eigenem Container); das beeinflusst die langsamen M10/M60 kaum (Streuung der Prefill-Werte um +-10 %), schnelle RTX-Karten aber stark (siehe RTX 2060).
* ctx 2048/16384 wurden nur für Bonsai PTQ1_0/PQ2_0 (soweit passend), qwen3.5:9b und qwen3.5:4b gemessen; gemma3:4b, llama3.2:3b und phi4-mini-reasoning:3.8b nur ctx 4096/16384 mit q4_0 und f16 (auf M10 und M60). Nicht passende Kombinationen (PQ2_0 f16 ab 8192, q8_0 ab 16384) sind in den Tabellen als `run_failed` mit Begründung aufgeführt und wurden nicht erneut gemessen. Bonsai PQ2_0 q4_0 ctx 16384 lief auf M10/M60 (8,0 GiB belegt).
* `phi4-mini` existiert in den Modellbibliotheken nur als `phi4-mini-reasoning:3.8b`; dieses wurde verwendet. `qwen3.5:4b`, `gemma3:4b`, `llama3.2:3b`, `phi4-mini-reasoning:3.8b` lagen nur auf N02; ihre Blobs wurden auf N04 in ein privates Datenverzeichnis kopiert und nach dem Test gelöscht. Die Bonsai-GGUFs wurden per `ollama create` (num_ctx 4096, num_batch 512, temperature 0) in privaten Datenverzeichnissen angelegt (N02: GGUFs von N04 kopiert), Modellbibliotheken sonst nur read-only gemountet.
* Die "bekannten" Referenzwerte stammen aus den Vorgaben der Aufgabe und wurden nicht neu gemessen.
* Aufräumen: alle Testcontainer (`sg-*`, `sgm-*`) und Testdatenverzeichnisse (`/opt/ollama/bonsai-validation/sgtest`, `/opt/ollama/bonsai/sgtest`, Bonsai-/Modellkopien) auf N04 und N02 wurden entfernt. Produktion: `ollama-m10` (11436) und `ollama` (11434) laufen wieder mit `qwen3.6:35b` voll im VRAM, die übrigen Instanzen (ollama-2060a/b, m60-Endpunkte inkl. gpu8) blieben unberührt und gesund. Nichts gepusht, `~/bonsai-port/repo` und `/opt/deployment/ollama/fork/repo` nicht verändert.
