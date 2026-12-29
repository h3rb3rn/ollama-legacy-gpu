# Ollama Trade-off-Parameter (zu-/abschaltbar, nicht ausgebaut)

Alle Hebel sind per Environment-Variable (Container `.env`) oder Request-Option konfigurierbar.
Q4_K_M ist Mindest-Quantisierung (außer Bonsai PQ2/PTQ1). Keine fest verdrahteten Entferungen.

## Leistung / Effizienz
| Parameter | Werte | Effekt | Verzichte auf |
|---|---|---|---|
| Power-Limit (`nvidia-smi -i <idx> -pl <W>`) | 3060: 100–170 W, 2060: 125–184 W | höhere Boost-Clocks → +Compute | Effizienz/Wärme |
| `OLLAMA_CONTEXT_LENGTH` | 262144 (256k) / 1048576 (1M) | 256k = volle GPU-Offload, schneller Decode; 1M = speichereng auf N04 | max. Kontext |
| `OLLAMA_MAX_BATCH_SIZE` / `OLLAMA_NUM_BATCH` / `LLAMA_ARG_BATCH` / `LLAMA_ARG_UBATCH` | 128 / 512 | kleinerer Batch = kleinerer Compute-Puffer = bessere Modell-Offload bei 1M | Prefill-Throughput |

## Features
| Parameter | Werte | Effekt | Verzichte auf |
|---|---|---|---|
| `OLLAMA_DRAFT_NUM_PREDICT` (+ Request `draft_num_predict`) | 0 (aus) / 2–3 (MTP an) | natives MTP-Speculative-Decoding (Nemochonk-NextN) → schneller Decode; Maxwell crasht (Xid 31), RTX testen | Stabilität (Race prüfen) |
| `LLAMA_INPUT_LAYER_GPU` | 1 (GPU) / 0 (CPU) | Embedding auf CPU → VRAM frei für Layer | minimaler Decode-Cost |
| `OLLAMA_SPLIT_MODE` | layer (Default) / row | row = Tensor-Parallelismus; blockiert durch PCIe-P2P (PXB) auf M60/RTX | — (hardware-blockiert) |
| `OLLAMA_KV_CACHE_DISK` | 1 (Default an) / 0 (aus) | KV-Cache auf SSD → Cache-Treffer-Prefill ~1 s | Plattenplatz |
| `OLLAMA_KV_CACHE_TYPE` | q4_0 / q8_0 / f16 | KV-Quantisierung → VRAM | KV-Genauigkeit |

## Modell (kein Q4-Unterschreiten außer Bonsai)
| Parameter | Werte | Effekt |
|---|---|---|
| `OLLAMA_FLASH_ATTENTION` | true / false | FA an = kleinerer Compute-Puffer |
| `OLLAMA_NUM_PARALLEL` | 1 / N | 1 = voller Kontext pro Sequenz; N = mehr Throughput, weniger Kontext/Seq |

## Gemessene Vorher/Nachher-Effekte (N04-RTX, mistral-5-nano Q4_K_M, .249-Traffic blockiert)

Decode Token/s (kurz ~950 / mittel ~35k):
| Konfig | kurz | mittel | Befund |
|---|---|---|---|
| 256k Batch 512 Power-Min (Baseline) | 33,1 | 26,1 | Referenz |
| Power-Max (170/184W) | 33,1 | 26,3 | **kein Gewinn** (bandbreiten-bound) |
| 1M Batch 512 | 6,4 | 16,2 | Compute-Puffer zu groß → teilw. CPU-Offload |
| 1M Batch 128 | **24,9** | **21,0** | Batch-Hebel: kleinerer Puffer → volle Offload |
| MTP an (draft=2, 256k) | 26,1 | 24,1 | **kein Gewinn** (Draft-Overhead > Nutzen bei Nemochonk) |
| Embedding CPU (256k) | **41,0** | **31,1** | **+24 %** (VRAM auf Haupt-GPU frei → bessere Platzierung) |

Embedding-CPU verifiziert (2 Läufe): N04 kurz 41,05 / 40,83 (stabil +24 %), mittel 31,18 (+19 %).
N02 (M60, 9 GPUs): kurz 16,17 / mittel 8,72 → **neutral** (~0 %, Pipeline-Serialisierung dominiert, mehr VRAM-Headroom).
→ `LLAMA_INPUT_LAYER_GPU=0` auf N04 empfohlen (+24 %), auf N02 neutral/schadlos. Auf beiden gesetzt.

Kernaussagen:
- **Power** ist kein Decode-Hebel (Decode bandbreiten-bound); nur sustained Prefill-Compute profitiert.
- **Batch 512→128 bei 1M** ist der große 1M-Hebel (6,4→24,9), wenn der Speicher sauber ist (kein Traffic-Druck).
- **Embedding CPU** (`LLAMA_INPUT_LAYER_GPU=0`) bringt +24 % Decode bei minimalem Cost — empfehlenswert.
- **MTP** lohnt für Nemochonk nicht (Draft-Overhead). Auf Maxwell crasht es ohnehin (Xid 31).
- **Kontext 1M→256k** bleibt der größte N04-Hebel (volle Offload, 33 Token/s).
- Row-Split (Tensor-Parallel) ist durch PCIe-P2P-Topologie (PXB) hardware-blockiert.

Empfohlene Defaults (zu-/abschaltbar): `LLAMA_INPUT_LAYER_GPU=0` (Embedding CPU, +24 %);
bei 1M `OLLAMA_MAX_BATCH_SIZE=128`; 256k für schnellen Decode wenn 1M nicht gebraucht.
