# Aufgabe T: Fork gegen Stock-Ollama GLEICHER Version (0.40.18)

Datum: 2026-12-02. Rohdaten (Volltexte, md5, Logprobs, Timing) und Skripte: `~/bonsai-port/handoff/stock/raw/` (`m60/`, `rtx/`, Skripte `regr2.py`, `cmp2.py`, `bench2.py`, Modellliste `models10.txt`).

## Gesamturteil

**Bei gleicher Engine-Version (0.40.18) verhält sich der Fork auf M60 (Maxwell cc 5.2) praktisch wie Stock: 29 von 30 Prompts md5-identisch, bei f16-KV wie bei q4_0-KV.** Die frühere Abweichung gegen Stock 0.35.0 (15 von 66) kommt also von der Engine-Version bzw. deren q4_0-KV-Behandlung, nicht von unseren Kernel-Schichten.

Auf der RTX 2060 (Turing) sind es bei q4_0 24 von 30 und bei f16 (jedes Modell in frischem Container) 28 von 30 identisch. Alle verbleibenden Abweichungen sind Beinahe-Gleichstände einzelner Tokens (Differenz der Top-2-Logprobs meist 0,05 bis 0,4 nat), gleiche Prompt-Tokenzahlen, gleiche Texte bis zur Abweichung. Es gibt keinen Hinweis auf einen Fehler in unseren Kernels. Kill-Switches ändern an den Abweichungen nichts.

**Neu gefundener Fork-Befund (kein Kernelproblem, aber relevant):** Auf dem RTX-Host schaltet der Fork nach dem ersten Modell-Load im selben Container still von `OLLAMA_KV_CACHE_TYPE=f16` auf `--cache-type-k/v q4_0` um (siehe Abschnitt "Befund KV-Umschaltung"). Mein erster RTX-f16-Lauf (9 von 30 identisch) war dadurch in Wahrheit ein q4_0-Lauf.

## Setup

- STOCK = `ollama/ollama:0.40.18` (Digest `sha256:1cabd20e...c913ec`, per `docker pull` auf N02 und N04). FORK = `ghcr.io/h3rb3rn/ollama-legacy@sha256:6705ffee...43296f` (N02: ID 6705ffee9cc8, N04: ID c5743b20b4d1, RepoDigest geprüft).
- Erkennung im Stock-Build: **ja.** M60: `inference compute ... library=CUDA compute=5.2 name=CUDA0 description="Tesla M60" libdirs=ollama,cuda_v12`. Stock überspringt dort die cuda_v13-Bibliothek ("compute capability not in compiled architectures", cc=520, archs 750+), nutzt also cuda_v12. RTX 2060: `compute=7.5 ... libdirs=ollama,cuda_v13` (Fork: cuda_v12).
- Hardware: M60-Chip GPU 8 (`GPU-70be59a8...`, ollama-m60-gpu8) auf N02, für Zusatztests GPU 9 (`GPU-8f49b73f...`); RTX 2060 `GPU-fb5f0ecf...` (ollama-2060b) auf N04. Produktionsendpunkte idle, kein Modell geladen. Kein Wrapper, kein `--no-op-offload`.
- Env beider Images identisch: `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=f16` bzw. `q4_0`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NOPRUNE=true`, `OLLAMA_SCHED_SPREAD=false`, KEEP_ALIVE=2m, LOAD_TIMEOUT=15m. Fork zusätzlich `OLLAMA_AUTO_OPTIMIZE=0`, `OLLAMA_INTERNAL_PORT=11434`, `OLLAMA_HOST=0.0.0.0:11434`, `OLLAMA_DRAFT_NUM_PREDICT=0`. Stock hat Flash-Attention und beide KV-Typen aktiv (`flash_attn = enabled`, `--cache-type-k/v` wie gesetzt).
- Anfrage: `/api/chat`, temperature 0, seed 1, num_predict 100, num_ctx 4096, think false, `logprobs` mit `top_logprobs=5` (beide Versionen unterstützen das; Zusatzfeld ändert die Ausgabe nicht), 3 Prompts wie in Aufgabe R (Deutsch, Python, JSON). md5 über content+thinking. Client-Timeout 900 s.
- 10 Modelle: qwen3.5:9b (Hybrid, dicht+GDN), qwen3.5:4b (Hybrid), llama3.2:3b, gemma3:4b, mistral:7b, olmo-3:7b (dicht), lfm2.5 (= LFM2.5-8B-A1B, MoE/Hybrid), granite4.2:3b (Hybrid), nemotron-3-nano:4b (Hybrid/Mamba), gemma-4-E4B (Q4_K_M).
- Store: N02 ro gemountet; auf N04 die benötigten Manifeste und Blobs (38 GiB) in ein temporäres Verzeichnis kopiert und am Ende gelöscht.

## Tabelle Modell x GPU-Typ x KV-Typ

Angegeben: Fork gegen Stock 0.40.18, md5-gleiche Prompts von 3.

| Modell | M60 f16 | M60 q4_0 | RTX 2060 f16 (frischer Container je Modell) | RTX 2060 q4_0 |
|---|---|---|---|---|
| qwen3.5:9b | 2/3 (*) | 2/3 (*) | 3/3 | 3/3 |
| qwen3.5:4b | 3/3 | 3/3 | 3/3 | 3/3 |
| llama3.2:3b | 3/3 | 3/3 | 3/3 | 3/3 |
| gemma3:4b | 3/3 | 3/3 | 3/3 | **0/3** |
| mistral:7b | 3/3 | 3/3 | 3/3 | 3/3 |
| olmo-3:7b | 3/3 | 3/3 | 3/3 | 3/3 |
| lfm2.5 (MoE) | 3/3 | 3/3 | 3/3 | 3/3 |
| granite4.2:3b | 3/3 | 3/3 | 3/3 | 3/3 |
| nemotron-3-nano:4b | 3/3 | 3/3 | 3/3 | 3/3 |
| gemma-4-E4B | 3/3 | 3/3 | **1/3** | **0/3** |
| **Summe** | **29/30** | **29/30** | **28/30** | **24/30** |

(*) qwen3.5:9b auf M60: Der Fork lädt 33 von 34 Layern auf die GPU (87 % im VRAM, 1 Layer CPU), Stock alle 34. Mit `num_gpu=99` erzwungen (Fork 34/34) sind beide 3/3 identisch. Die Abweichung ist also reine Layer-Platzierung (CPU gegen GPU), keine Kernel. Erste Abweichung: Token 45 (f16, `' \n'` -0,357 gegen `'\n'` -0,342) bzw. Token 89 (q4_0).

Zur RTX-f16-Spalte: Ein einzelner Container mit allen 10 Modellen ergab nur 9/30, weil der Fork ab dem zweiten Load auf q4_0-KV wechselte (s. u.). Vergleich Stock f16 gegen Fork q4_0-gemischt ist deshalb nicht aussagekräftig. Die Spalte zeigt die Läufe mit je einem frischen Fork-Container pro Modell (echter f16). Der Stock-Lauf verhielt sich korrekt (alle 10 Loads f16).

Kontrollen: Stock 0.40.18 mit erzwungenem `OLLAMA_LLM_LIBRARY=cuda_v12` auf der RTX ist md5-identisch zu Stock mit cuda_v13 (30/30 bei f16 und q4_0), die CUDA-Runtime-Version erklärt die RTX-Abweichungen also nicht.

## Erste abweichende Position und Logprobs (Beispiele)

Alle Abweichungen sind Beinahe-Gleichstände (A = Fork, B = Stock bzw. ältere Version; gleiche Präfixe bis dahin).

| Fall | Token-Pos. | Wahl A (logprob) / Zweiter A | Wahl B (logprob) / Zweiter B |
|---|---|---|---|
| llama3.2:3b p1, RTX, Fork (mit stiller q4_0-KV) gegen Stock f16 | 52 | `' und'` -0,636 / `'.'` -0,799 | `'.'` -0,669 / `' und'` -0,751 |
| llama3.2:3b p3, RTX, dito | 26 | `'30'` -0,836 / `'32'` -1,038 | `'32'` -0,772 / `'30'` -1,101 |
| llama3.2:3b p1, M60, Stock 0.35.0 gegen Stock 0.40.18 (beide q4_0) | 37 | `' Open'` -0,615 / `' die'` -1,205 | `' die'` -0,838 / `' Open'` -0,944 |
| llama3.2:3b p3, M60, dito | 32 | `' ["'` -0,693 / `' [\n'` -0,695 | `' [\n'` -0,628 / `' ["'` -0,764 |
| gemma3:4b p1, RTX q4_0, Fork gegen Stock | 17 | `'heit'` -0,567 / `'legung'` -0,838 | `'legung'` -0,424 / `'heit'` -1,063 |
| gemma-4-E4B p1, RTX f16, Fork gegen Stock | 58 | `' sen'` -0,749 / `' för'` -0,934 | `' för'` -0,671 / `' sen'` -0,981 |

Bei llama3.2:3b gibt es zwischen Fork und Stock 0.40.18 auf M60 (f16 und q4_0) und auf RTX (q4_0, und f16 im frischen Container) keine Abweichung, deshalb stammen die llama3.2-Beispiele aus den Fällen mit verändertem KV-Typ bzw. aus 0.35.0. Der gemeinsame Befund: Die Top-2-Kandidaten liegen 0,0 bis 0,4 nat auseinander, mal gewinnt der eine, mal der andere. Das entspricht numerischem Rauschen (Reihenfolge von Summen, KV-Quantisierung), nicht einem Kernelfehler. Vollständige Top-5-Listen: `raw/*/res-*.jsonl` (Feld `lp`), Ausgabe mit `python3 cmp2.py A.jsonl B.jsonl -v`.

## Ursachenanalyse

1. **Engine-Version (Hauptursache des alten Befunds).** Stock 0.35.0 gegen Stock 0.40.18 auf demselben M60-Chip (llama3.2:3b, gemma3:4b, mistral:7b): f16-KV 7/9 identisch, q4_0-KV nur 2/9. Stock 0.35.0 (q4_0) gegen Fork 0.40.18 (q4_0): ebenfalls 2/9. Gleiche Version Stock gegen Fork (q4_0): 29/30. Der Unterschied folgt also der Engine-Version, vor allem dem q4_0-KV-/Flash-Attention-Pfad der Version, nicht unseren Schichten.
2. **Quantisierungs-Kernel.** Auf M60 sind alle Q4_K_M-Modelle (qwen, llama, gemma, mistral, olmo, granite, nemotron, LFM2-MoE, gemma-4) bei gleicher Version mit Stock md5-identisch. Weder die Maxwell-Matmul-Pfade noch MoE-Pfade (lfm2.5) weichen von Stock ab. Das ist überraschend sauber, da der Fork eigene Maxwell-Kernel enthält (OLLAMA_MAXWELL_OPT, GGML_CUDA_MWP_*); sie greifen offenbar bei diesen Modelltypen entweder nicht oder numerisch gleich.
3. **Flash-Attention-Pfad / Q4-KV.** Einzige systematische Fork-Stock-Abweichung bei gleicher Version: RTX 2060 mit q4_0-KV bei gemma3:4b (0/3) und gemma-4-E4B (0/3). Auf M60 sind dieselben Modelle mit q4_0 identisch, die anderen acht Modelle auch auf RTX. Das spricht für einen anderen FA-Kernel-Pfad für Turing, Kopfdimension 256 und q4_0 (Fork-Q4-KV-Patches gegen Stock-Auswahl). Diese Hypothese ist nicht durch einen Kernel-Test isoliert; die Kill-Switches betreffen diesen Pfad nicht.
4. **gemma-4-E4B auf RTX f16 (1/3).** Reproduzierbar (zweiter Lauf identisch), unabhängig von OLLAMA_MAXWELL_OPT=0, GGML_CUDA_MWP_PQ2_R4=0, LLAMA_ARG_BACKEND_SAMPLING=0 (alle drei zusammen) und `GGML_CUDA_DISABLE_GRAPHS=1`. Mit `GGML_CUDA_DISABLE_FUSION=1` ändert sich auch Stock selbst an derselben Stelle (Stock mit Fusion-Aus weicht von Stock Standard bei Prompt 1 ab, Zeichen 302). Das Modell ist numerisch empfindlich, der Unterschied liegt im Bereich dessen, was ein Kernel-Fusionsschalter in Stock selbst auslöst.
5. **Kill-Switches.** `OLLAMA_MAXWELL_OPT`: existiert nicht im Entrypoint, aber als String in `libggml-cuda.so` (Env wird gelesen). `GGML_CUDA_MWP_PQ2_R4=0`, `LLAMA_ARG_BACKEND_SAMPLING=0` und `OLLAMA_MAXWELL_OPT=0` zusammen (qwen3.5:9b, llama3.2:3b auf M60, f16 und q4_0): 12 von 12 identisch zum Fork-Standard. Auf RTX einzeln und gemeinsam (llama3.2:3b, gemma3:4b, mistral:7b, gemma-4): keine Änderung der Ausgabe gegenüber dem Fork-Standard im frischen Container. Weglassen des llama-server-Wrappers: nicht nötig, nie verwendet.
6. **Platzierung.** qwen3.5:9b auf M60 (siehe Tabelle): Der Fork reserviert mehr Reserve (Layer-Overhead-Skalierung) und legt dadurch einen Layer auf die CPU. Auch bei num_ctx 8192 im Benchmark: Fork 85 % (qwen3.5:9b), 94 % (olmo-3:7b), 96 % (gemma-4) im VRAM, Stock 100 %.

## Befund KV-Umschaltung (Fork, RTX-Host)

Im Fork-Container auf N04 mit `OLLAMA_KV_CACHE_TYPE=f16` startet der erste Load mit `--cache-type-k f16`, **alle weiteren Loads im selben Container (9 von 10) mit `--cache-type-k q4_0`** (Log `raw/rtx/logs/log-rtx-fork-f16.txt`; KV-Puffer von llama3.2:3b 126 MiB statt 448 MiB). Reproduzierbar in drei Läufen (Standard, Kill-Switches, Einzelschalter: immer erster Load f16, danach q4_0). Mit frischem Container pro Modell sind alle 10 Loads f16. Auf M60 (N02) tritt es nicht auf (alle 10 Loads f16, auch im selben Container), auf Stock nie. Zeitliche Spur im Log: nach dem ersten Load meldet der Fork `dynamic GPU pool: model fits in fast pool, restricting to fast GPUs`; die Ursache im Code habe ich nicht untersucht (fork/repo nicht angefasst). Konsequenz: Wer auf dem RTX-Host f16 will und mehrere Modelle nacheinander lädt, bekommt q4_0 ohne Warnung. Bitte gesondert prüfen.

## Geschwindigkeit Stock gegen Fork (bench2.py, Logik von bench.py)

Einzelchip, FA an, KV f16, num_ctx 8192, think false. Decode: 150 Tokens (bestes von 2), Prefill: ca. 2200 bis 3100 Tokens (bestes von 2). Fork auf RTX je Modell frischer Container (vermeidet die KV-Umschaltung). M60-Lauf parallel zu Agent S auf anderen Chips (Host-CPU-Last möglich), Messung einzelner Läufe, Streuung ca. 5 bis 10 %.

M60 (GPU 8), tok/s:

| Modell | Decode Stock | Decode Fork | Prefill Stock | Prefill Fork | VRAM-Anteil Stock / Fork |
|---|---|---|---|---|---|
| qwen3.5:9b | 14,3 | 14,3 | 152 | 99 | 100 % / 85 % |
| qwen3.5:4b | 21,2 | 25,8 | 274 | 280 | 100 % / 100 % |
| llama3.2:3b | 33,6 | 40,5 | 375 | 385 | 100 % / 100 % |
| gemma3:4b | 24,3 | 29,9 | 278 | 284 | 100 % / 100 % |
| mistral:7b | 18,4 | 23,2 | 159 | 163 | 100 % / 100 % |
| olmo-3:7b | 18,1 | 19,8 | 103 | 87 | 100 % / 94 % |
| lfm2.5 | 48,7 | 57,7 | 521 | 531 | 100 % / 100 % |
| granite4.2:3b | 29,4 | 36,5 | 327 | 336 | 100 % / 100 % |
| nemotron-3-nano:4b | 29,0 | 34,6 | 273 | 280 | 100 % / 100 % |
| gemma-4-E4B | 20,1 | 21,1 | 373 | 282 | 100 % / 96 % |

RTX 2060, tok/s:

| Modell | Decode Stock | Decode Fork | Prefill Stock | Prefill Fork |
|---|---|---|---|---|
| qwen3.5:9b | 36,2 | 36,1 | 914 | 987 |
| qwen3.5:4b | 49,7 | 49,7 | 1291 | 1384 |
| llama3.2:3b | 86,5 | 87,0 | 2483 | 2933 |
| gemma3:4b | 59,1 | 59,0 | 988 | 1036 |
| mistral:7b | 56,9 | 57,0 | 1258 | 1399 |
| olmo-3:7b | 52,4 | 52,3 | 248 | 252 |
| lfm2.5 | 105,1 | 105,0 | 3405 | 3975 |
| granite4.2:3b | 80,3 | 80,5 | 2216 | 2487 |
| nemotron-3-nano:4b | 71,6 | 71,8 | 1123 | 1199 |
| gemma-4-E4B | 49,8 | 50,2 | 1407 | 2180 |

Lesart: Auf der RTX ist Decode identisch (+/- 1 %), Prefill im Fork 2 bis 18 % schneller (gemma-4 +55 %). Auf M60 decodiert der Fork bei vollständig im VRAM liegenden Modellen 5 bis 25 % schneller (Maxwell-Kernel), Prefill gleich. Die Prefill-Rückgänge bei qwen3.5:9b, olmo-3:7b und gemma-4 auf M60 gehen mit dem teilweisen CPU-Offload im Fork einher (Platzierung, s. o.). Kaltstart: Stock lud auf der RTX 2060 qwen3.5:9b erstmals in 208 s (Fork 41 s), gemma3:4b 66 s (Fork 23 s), vermutlich JIT/Initialisierung ohne persistenten Kernel-Cache (nicht weiter untersucht).

## Einschränkungen

- Je 3 Prompts, 100 Tokens, num_ctx 4096, Einzelchip, Q4_K_M. Keine Mehrchip-Aufteilung, kein MTP/Spec, kein Produktions-Env (Batch 64 usw.). Fork-Variante ohne eigene Kernel gibt es nicht; die Kill-Switches decken nur die genannten Schalter ab.
- Stock-0.35.0-Vergleich nur für 3 Modelle auf M60. Frühere 15/66 stammen aus Aufgabe R (q4_0-KV).
- Die RTX-q4_0-Abweichung bei gemma3:4b und gemma-4 ist nicht auf einen bestimmten Kernel zurückgeführt (Hypothese FA-Pfad). Ein Test mit `GGML_CUDA_FA_QUANTS` bzw. FA-Vec-Schaltern wurde nicht gemacht.
- Der RTX-f16-Fork-Lauf in einem Container (9/30) ist wegen der KV-Umschaltung bewusst nicht in der Haupttabelle; Rohdaten liegen in `raw/rtx/res-rtx-fork-f16.jsonl`.

## Aufräumen

Alle Testcontainer (`stk-*`) entfernt, `/tmp/stk` auf N02 und N04 gelöscht (inkl. 38 GiB kopierter Blobs, root-eigene Datenverzeichnisse per Container entfernt), das Image `ollama/ollama:0.40.18` auf beiden Hosts wieder entfernt. Produktionscontainer ollama-m60-gpu8/gpu9 (und alle weiteren ollama-m60-*) sowie ollama-2060b und ollama (N04) laufen weiter healthy, ohne geladenes Modell, unverändert. GPUs von Agent S nicht angefasst. `~/bonsai-port/repo` und `/opt/deployment/ollama/fork/repo` nicht verändert, nichts gepusht.
