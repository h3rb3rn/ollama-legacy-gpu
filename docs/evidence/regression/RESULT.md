# Regressionsmatrix Aufgabe R: ALT gegen NEU (greedy, md5)

Datum: 2026-12-02. Rohdaten (Volltexte, md5, eval_count, VRAM-Anteil je Lauf) und Skripte: `~/bonsai-port/handoff/regression/raw/`.

## Gesamturteil

**ALT und NEU sind bei allen vergleichbaren Modellen und Prompts byte-identisch (md5-gleich). Keine Regression durch Schichten 017-019.**

- M60: 23 Modelle x 3 Prompts = 69 von 69 identisch (ALT gegen NEU, und ALT gegen NEU mit `LLAMA_ARG_BACKEND_SAMPLING=1`).
- RTX 2060: 24 Modelle x 3 Prompts = 72 von 72 identisch (ALT gegen NEU, und gegen NEU mit Backend-Sampling). gpt-oss:20b passt nicht (siehe unten) und ist nicht mitgezählt.
- Backend-Sampling ändert die Greedy-Ausgaben auf beiden Chips nicht.
- STOCK (ollama 0.35.0) weicht bei den meisten Modellen ab (siehe unten), aber das ist ein anderer Unterschied als ALT/NEU. Er kommt aus der Engine-Version bzw. den Maxwell-Kernels, nicht aus dem Template (die Prompt-Tokenzahlen sind überall gleich).

## Setup

- ALT = `ghcr.io/h3rb3rn/ollama-legacy@sha256:42e4e0af...cfe2f4` (Version 0.40.18, Schichten 001-016). NEU = `...@sha256:6705ffee...43296f` (0.40.18, Schichten 001-019). STOCK = `ollama/ollama:0.35.0`.
- Test-Container per `docker run --gpus device=<UUID>`: M60-Chip GPU 8 (`GPU-70be59a8...`, entspricht ollama-m60-gpu8) und GPU 9 (`GPU-8f49b73f...`) auf N02. RTX 2060 `GPU-fb5f0ecf...` (ollama-2060b) auf N04. Mount: privates Datenverzeichnis plus Store ro.
- Env wie vorgegeben: `OLLAMA_AUTO_OPTIMIZE=0`, `OLLAMA_INTERNAL_PORT=11434`, `OLLAMA_HOST=0.0.0.0:11434`, `OLLAMA_NOPRUNE=true`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q4_0`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_DRAFT_NUM_PREDICT=0`, `OLLAMA_SCHED_SPREAD=false`. Zusätzlich KEEP_ALIVE=2m und LOAD_TIMEOUT=15m. Ohne die Produktions-Overrides (Batch/Ubatch, GPU_OVERHEAD, FIT_TARGET, Wrapper `--no-op-offload`).
- Anfrage: `/api/chat`, temperature 0, seed 1, num_predict 100, num_ctx 4096, think false. Drei Prompts (deutscher Text, Python-Code, JSON). md5 über content + thinking (manche Modelle liefern trotz think=false Denktext: olmo-3:7b und LFM2.5-8B-A1B).
- Reihenfolge M60: ALT auf GPU 8, danach NEU auf GPU 8 (gleicher Chip). Parallel auf GPU 9: NEU mit Backend-Sampling, danach STOCK. RTX: je Batch ALT, NEU, NEU+Backend-Sampling nacheinander auf demselben Chip.
- Der N04-Store enthält nur 5 Manifeste. Die RTX-Modelle wurden deshalb batchweise vom N02-Store (ro gelesen) in ein temporäres Verzeichnis auf N04 kopiert und danach wieder gelöscht. Es sind dieselben Blobs, die Manifest-Digests sind gleich.

## Tabelle Modell x GPU-Typ

Angegeben ist die Zahl md5-gleicher Prompts von 3. Spalten: ALT=NEU / ALT=NEU+BackendSampling / ALT=STOCK. "-" = nicht getestet, ERR = Ladefehler.

| Modell | M60 (8 GiB) | RTX 2060 (12 GiB) |
|---|---|---|
| qwen3.5:4b | 3/3, 3/3, 2/3 | 3/3, 3/3, - |
| qwen3.5:9b (M60: 87 % im VRAM, Rest CPU) | 3/3, 3/3, 1/3 | 3/3, 3/3, 1/3 |
| llama3.2:3b | 3/3, 3/3, 1/3 | 3/3, 3/3, - |
| gemma3:4b | 3/3, 3/3, 1/3 | 3/3, 3/3, - |
| phi4-mini-reasoning:3.8b | 3/3, 3/3, 0/3 | 3/3, 3/3, - |
| mistral:7b | 3/3, 3/3, 0/3 | 3/3, 3/3, - |
| olmo-3:7b | 3/3, 3/3, 0/3 | 3/3, 3/3, - |
| granite4.2:3b | 3/3, 3/3, 0/3 | 3/3, 3/3, - |
| nemotron-3-nano:4b | 3/3, 3/3, 1/3 | 3/3, 3/3, - |
| lfm2.5 (= LFM2.5-8B-A1B, MoE) | 3/3, 3/3, 0/3 | 3/3, 3/3, - |
| ornith:9b | 3/3, 3/3, 3/3 | 3/3, 3/3, - |
| hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M | 3/3, 3/3, 0/3 | 3/3, 3/3, - |
| hf.co/unsloth/Llama-3.1-8B-Instruct-GGUF:Q4_K_M | 3/3, 3/3, 1/3 | 3/3, 3/3, - |
| hf.co/unsloth/gemma-4-E4B-it-GGUF:Q4_K_M | 3/3, 3/3, 1/3 | 3/3, 3/3, - |
| hf.co/ibm-granite/granite-4.1-8b-GGUF:Q4_K_M | 3/3, 3/3, 0/3 | 3/3, 3/3, - |
| hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M (MoE) | 3/3, 3/3, 0/3 | 3/3, 3/3, - |
| hf.co/unsloth/Phi-4-mini-instruct-GGUF:Q4_K_M | 3/3, 3/3, 1/3 | 3/3, 3/3, - |
| hf.co/bartowski/HuggingFaceTB_SmolLM3-3B-GGUF:Q4_K_M | 3/3, 3/3, 1/3 | 3/3, 3/3, - |
| hf.co/unsloth/Apertus-8B-Instruct-2509-GGUF:Q4_K_M | 3/3, 3/3, 0/3 | 3/3, 3/3, - |
| hf.co/bartowski/arcee-ai_AFM-4.5B-GGUF:Q4_K_M | 3/3, 3/3, 1/3 | 3/3, 3/3, - |
| hf.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M | 3/3, 3/3, 0/3 | 3/3, 3/3, - |
| hf.co/IFM/K2-Horizon-7B-GGUF:Q4_K_M | 3/3, 3/3, ERR | 3/3, 3/3, - |
| mistral-nemo (M60: 92 % im VRAM, Rest CPU) | 3/3, 3/3, 1/3 | 3/3, 3/3, - |
| deepseek-r1:14b | passt nicht | 3/3, 3/3, - |
| gpt-oss:20b | passt nicht | ERR (ALT und NEU gleich, siehe unten) |

Nicht getestet, weil zu groß für 8/12 GiB: Kolibri-1 (44 GiB), gemma4:31b, qwen3.6:35b, qwen3.8:27b, sovereign-judge-*, JEV-27B, supergemma4-26b, Xing4.0-29B, gpt-oss:120b. Nicht gesondert getestet: die baugleichen h3rb3rn-Fine-Tunes (smollm3/moe-expert) und weitere Varianten derselben Architekturen. Ein 12-14B-Gemma liegt nicht im Store.

## Auffälligkeiten

1. **Kein ALT/NEU-Unterschied**, daher keine Reproduktion, kein Token-Diff und keine Wiederholung nötig. Nichtdeterminismus wurde nicht beobachtet: dieselben Prompts ergaben über drei NEU-/ALT-Läufe je Chip identische Hashes.
2. **gpt-oss:20b auf RTX 2060**: Ladefehler mit cudaMalloc OOM (13,8 GB Puffer bei 12 GiB). Bei ALT und NEU identisch. Das sind keine Greedy-Daten, das Modell passt nicht auf den Einzelchip.
3. **STOCK 0.35.0 auf M60** (eigene GPU, tatsächlich auf CUDA gelaufen): von 66 vergleichbaren Prompts nur 15 md5-gleich. Die Prompt-Tokenzahlen (`prompt_eval_count`) sind bei allen Fällen identisch, also gleiches Template. Die Texte divergieren nach 0 bis 400 Zeichen mitten im Satz und bleiben danach ähnlich. Das ist das typische Muster numerischer Abweichungen (andere Kernel, Flash-Attention auf Maxwell, quantisierter KV-Cache, andere Engine-Version), kein Template- oder Tokenizer-Fehler. Ausnahme ornith:9b: 3/3 gleich. Auf der RTX (nur qwen3.5:9b geprüft) dasselbe Bild: 1/3 gleich. K2-Horizon-7B lädt in Stock nicht (Architektur unbekannt, llama-server beendet). Apertus und AFM-4.5B weichen schon beim ersten Zeichen ab (Prefix 0), die anderen Modelle erst später. Ob das Engine-Version oder Fork-Kernel sind, lässt sich mit diesem Stock-Stand nicht trennen.
4. **Apertus-8B liefert auf beiden Chips Unsinn** (Wiederholungen, leere Zeilen, Emojis), identisch in ALT und NEU. Stock ist ebenfalls schwach, aber erkennbar anders. Das ist ein bestehendes Verhalten (Modell/Quantisierung mit q4_0-KV bzw. Engine), keine Regression durch die neuen Schichten. Ein Qualitätscheck gegen eine höhere KV-Präzision wäre ein eigener Test.
5. **M60 gegen RTX** (gleicher Fork-Stand): 58 von 69 Prompts weichen ab (nur 11 sind chipübergreifend md5-gleich), wie zu erwarten bei unterschiedlicher Architektur (Maxwell-TILE-Kernel gegen Turing). Die Hashes sind je Chip stabil. 
6. Modelle mit Denktext trotz `think:false`: olmo-3:7b und LFM2.5-8B-A1B (nur der md5 über Text + Denktext ist verglichen). Apertus Prompt 2 auf M60 ergibt nur Leerzeichen/Zeilenumbrüche (inhaltlich leer, trotzdem gleich in ALT und NEU).

## Einschränkungen

- Nur Einzelchip, num_ctx 4096, 100 Tokens, Q4_K_M-Modelle (eine IQ-Quant wurde nicht getestet). Keine Mehrchip-Aufteilung, keine MTP/Spec-Pfade (`OLLAMA_DRAFT_NUM_PREDICT=0`), kein Produktions-Env (Batch 64, Wrapper).
- STOCK nur auf M60 vollständig, auf RTX nur qwen3.5:9b.
- Backend-Sampling-Lauf lief auf dem zweiten M60-Chip (GPU 9) parallel statt auf demselben Chip nacheinander. Beide Chips sind baugleich, und alle drei Läufe sind hashgleich zu ALT auf GPU 8.

## Aufräumen

Alle Testcontainer (`regr-*`) entfernt, `/tmp/regr` auf N02 und N04 (inkl. kopierter Blobs) gelöscht. Produktionscontainer ollama-m60-gpu8, ollama-m60-gpu9 und ollama-2060b sind healthy, ohne geladenes Modell. `~/bonsai-port/repo` und `/opt/deployment/ollama/fork/repo` wurden nicht verändert, nichts gepusht.
