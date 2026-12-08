# Split-Mode "tensor" auf Tesla M60 (N02, GPUs 4-7) — Messergebnis

Datum: 2026-12-01. Image `ghcr.io/h3rb3rn/ollama-legacy@sha256:42e4e0af...cfe2f4` (llama.cpp b12651).
Rohdaten/Logs: `~/bonsai-port/handoff/tensor/logs/`.

## Kurzfazit

**Split-Mode tensor bringt auf M60/M10 nichts.** Der Decode bleibt im Rahmen des Layer-Splits (gpt-oss +9 %, qwen3.5:9b +/- 0, qwen3.6:35b -32 %), der Prefill ist durchgehend langsamer (-34 % bis -45 %). Zwei Modelle liefern nicht mehr bitgleiche Ausgaben. **Nicht einsetzen.**

Zusätzlich gefunden: Im Ollama-Image startet tensor out-of-the-box nur mit einem Bug (siehe unten) und ist dann um Faktor 8 (Decode) bzw. 19 (Prefill) langsamer.

## Setup

- N02, vier M60-Chips der Endpunkte gpu4..gpu7 (2 Karten x 2 Chips; `nvidia-smi topo -m`: PIX innerhalb der Karte, sonst PXB; `nvidia-smi topo -p2p r`: alle Paare "OK"). Peer-Zugriff ist also möglich, `GGML_CUDA_P2P` wurde nicht gesetzt.
- Testcontainer `ttest` per `docker run --gpus device=<4 UUIDs>`, privates Datenverzeichnis, ro-Mounts für blobs/manifests. Env: `OLLAMA_AUTO_OPTIMIZE=0`, `OLLAMA_INTERNAL_PORT=11434`, `OLLAMA_HOST=0.0.0.0:11434`, `OLLAMA_NOPRUNE=true`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q4_0`, `OLLAMA_SCHED_SPREAD=true`, num_ctx 8192, Batch/Ubatch 64 (wie Produktion), `LLAMA_ARG_SPLIT_MODE=layer|tensor`.
- Vor dem Test lief auf gpu4 noch `qwen3.5:4b`; per keep_alive 0 entladen (Container blieben laufen).
- Benchmark: `bench.py` (Decode: 150 Token; Prefill: ~2.2k Token Prompt). Lauf 1 = inkl. Warmup/Kaltstart-Effekte (Decode dort oft niedriger), Lauf 2 = warm.
- Ausgabe-Identität: greedy (temperature 0, seed 1, 120 Token), md5 über den Text.
- Tensor-Läufe mit `LLAMA_ARG_DEVICE=CUDA0,CUDA1,CUDA2,CUDA3` (Workaround für den Doppel-Device-Bug, s. u.).

## Messwerte (tok/s)

| Modell | Modus | Decode L1 | Decode L2 | Prefill L1 | Prefill L2 | md5 identisch zu layer |
|---|---|---|---|---|---|---|
| qwen3.5:9b | layer (Fit nutzt nur 2 Chips) | 12.1 | 19.5 | 100.4 | 104.1 | (Referenz) |
| qwen3.5:9b | tensor, 4 Chips (Workaround) | 13.2 | 20.0 | 68.3 | 68.9 | ja |
| qwen3.5:9b | tensor, 8 "Geräte" (Default, Bug) | 2.5 (150 Tok.) | abgebrochen | ~5.4 | abgebrochen | nicht gemessen |
| gpt-oss:20b | layer | 25.8 | 27.2 | 88.2 | 88.2 | (Referenz) |
| gpt-oss:20b | tensor, 4 Chips | 29.4 | 29.4 | 49.2 | 49.8 | **nein** |
| qwen3.6:35b | layer | 25.0 | 28.7 | 74.0 | 76.5 | (Referenz) |
| qwen3.6:35b | tensor, 4 Chips | 17.7 | 19.5 | 35.8 | 26.2 | **nein** (Text identisch am Anfang, divergiert später) |

Ladezeit (Lauf 1): 9b 34 s layer / 48 s tensor; 20b 101 s / 99 s; 35b 116 s / 132 s.
VRAM pro Chip nach Laden: tensor verteilt gleichmäßig (9b ~2.0 GiB je Chip, 20b ~4.4, 35b ~5.6); layer ist ungleichmäßig (9b nur 2 Chips, 35b 3.5/5.9/5.9/5.6).

## Fehler / Stabilität

- Keine Xid-Meldungen in `dmesg` vor, während und nach den Tests; keine Abstürze, keine CUDA-Fehler in den Container-Logs.
- Architekturen sind laut `llm_arch_supports_sm_tensor` (`src/llama-arch.cpp:1547`, Negativliste, Default `true`) zugelassen: qwen35, qwen35moe/qwen3.6 und gpt-oss sind nicht auf der Sperrliste.
- `llama_params_fit is not implemented for SPLIT_MODE_TENSOR` (Fit/Auto-Layout fehlt bei tensor; harmlos, aber Ollama-Speicherplanung ist dann blind — Meta-Gerät meldet nur "Summe frei").
- Ausgabe weicht bei gpt-oss und qwen3.6:35b von layer ab (andere Reduktionsreihenfolge im AllReduce; bei gpt-oss sichtbar schlechter: die Antwort zerfiel in eine Zahlenliste 1..60 mit Dopplern wie "18 | 18"). Das ist ein Qualitätsrisiko, kein bloßer Rundungseffekt; nicht weiter untersucht (nur 1 Prompt).

## Ursache der Langsamkeit im Default-Start (Bug)

Ollama startet llama-server mit `GGML_BACKEND_PATH=/usr/lib/ollama/cuda_v12/libggml-cuda.so`, zusätzlich wird `/usr/lib/ollama/libggml-cuda.so` geladen; jede GPU ist damit zweimal registriert. Im Layer-Modus filtert `llama_prepare_model_devices` (`src/llama.cpp:~230`) per `device_id` Duplikate heraus ("skipping device CUDA0 ... already using ..."). Der Tensor-Zweig (`src/llama.cpp:~205`) hat diese Prüfung nicht: Log `creating a Meta device for tensor parallelism from 8 devices` (CUDA0..3 je doppelt). Folge: 8 Shards auf 4 Chips, NCCL scheitert (`NCCL init failed (invalid usage)`, dann `internal AllReduce init failed`, Fallback "meta-backend butterfly"), Decode 2.5 tok/s, Prefill ~5.4 tok/s.
Standalone (`llama-server -sm tensor` ohne GGML_BACKEND_PATH) werden korrekt 4 Geräte gesehen; qwen3.5:9b: Decode 18.6, Prefill 63.6 tok/s (identisch zum Workaround-Ergebnis).

### Möglicher kleiner Fix (nicht angewendet; Repo unangetastet)

Im Tensor-Zweig von `llama_prepare_model_devices` (default device selection) dieselbe `device_id`-Deduplizierung wie im Else-Zweig vor `devs.push_back(dev)` einbauen (nur GPU-Typ, `props.device_id` vergleichen). Es ist kein Maxwell-spezifischer Fix nötig, Maxwell-Kernel/AllReduce laufen. Ungebaut, daher unverifiziert; verifiziert ist nur die Wirkung der Dedupe über den Workaround.

Workaround ohne Rebuild: `LLAMA_ARG_DEVICE=CUDA0,CUDA1,CUDA2,CUDA3` (funktioniert, aber die Ollama-GPU-Discovery meldet 8x `llama-server --list-devices failed` und fällt zurück; für Produktion nicht sauber). `OLLAMA_SCHED_SPREAD` hat auf tensor keine Wirkung.

## Bewertung / Empfehlung

- Tensor-Split ist hier nicht schneller: Die M60-Chips hängen nur über PCIe (PXB, kein NVLink); pro Layer sind 2 AllReduce nötig, die Latenz frisst den Parallelitätsgewinn. Bei den kleinen Decode-Kernen (3B aktive Parameter beim MoE) dominieren Sync-Kosten, daher bei qwen3.6:35b sogar -32 %.
- Prefill leidet immer (-34 % bis -45 %), da bei Batch 64 pro Step viel kommuniziert wird.
- Einziger Lichtblick: gpt-oss:20b Decode +9 % (29.4 vs 27.2) — bei verändertem/schlechterem Output und -44 % Prefill nicht verwertbar.
- **Empfehlung: bei Layer-Split bleiben, `LLAMA_ARG_SPLIT_MODE=tensor` nicht setzen.** Wenn tensor später doch interessiert (z. B. mit größerem Ubatch oder RTX-Karten mit schnellerem Interconnect), zuerst den Dedupe-Fix umsetzen und Ausgabequalität (gpt-oss) prüfen.

## Aufräumen

Testcontainer, private Daten (`/tmp/ttest-data`) und Skripte auf N02 entfernt. Produktionscontainer `ollama-m60-gpu4..gpu11` und `ollama-m60-pool` unverändert, healthy, API antwortet (gpu4..7: HTTP 200); einzige Änderung: `qwen3.5:4b` auf gpu4 entladen (Auftrag). Der fremde Container `mtptest-b3` und GPU 11 (7.7 GiB belegt) gehören nicht zu diesem Test.
