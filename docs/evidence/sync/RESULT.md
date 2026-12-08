# Aufgabe S: Doppelte Host-Synchronisation in ggml_cuda_mul_mat_id

## Entscheidung
Verworfen. Es gibt kein Patch 021. Der bit-identische Fix, den es gibt (Experten-Zählung und -Sortierung auf der GPU, eine statt zwei Synchronisationen), bringt auf den M10 nur 1,02x (Gate: 1,15x). Auf den M60 messe ich 1,08x bis 1,13x, mit Ausreißern bis 1,57x durch Fremdlast, also keine belastbaren 1,15x. Der Grund: Die Blockade ist nicht die doppelte Synchronisation, sondern dass der Host-Thread die Experten-Zählung überhaupt braucht. Die Variante liegt als `rejected-021-mulmatid-nosync.diff` im Verzeichnis (anwendbar auf 016 plus 017-020, hinter `GGML_CUDA_MULMATID_NOSYNC`, Default aus cc < 610 an).

## Basis und Aufbau
llama.cpp b12651 + Bonsai 001-016 (4167e9bad) + 017-020 per `git apply` (Worktree `wt-sync`, Branch `wt/sync`, inzwischen entfernt). Dev-Build CUDA 12.0.1 (sm_50/52/75/86), `llama-bench`, `llama-completion`, `llama-perplexity`, CUDA-12-Libs aus dem Ollama-Legacy-Image, `GGML_CUDA_GRAPHS_LEGACY=1`, `-b 512 -ub 512 -fa 1 -ctk q4_0 -ctv q4_0`, 4 Chips Layer-Split. N06: 4x M10. N02: Chips gpu4..gpu7 (M60), Endpunkte idle, Modelle entladen; auf N02 lief fremd ein Container `regr-alt-g8`, daher streuen die M60-Werte stark.

## Analyse des Codes (ggml-cuda.cu, ggml_cuda_mul_mat_id, cuBLAS-Fallback)
Ablauf pro MoE-Matmul (also 3x pro Layer: gate, up, down):
1. `cudaMemcpyAsync(ids D2H)` in einen pageable `std::vector`. Das ist faktisch synchron: der Host wartet, bis der Stream alles bis zu diesen ids erledigt hat. Danach `cudaStreamSynchronize` (kostet dann nichts mehr; gemessen 3 ms über 1170 Aufrufe).
2. Host-Schleife über Experten x Tokens x Slots (256 x 512 x 8, etwa 1 Mio. Iterationen pro Aufruf) baut `ids_to_sorted`, `ids_from_sorted`, `tokens_per_expert`.
3. `cudaMemcpyAsync(H2D)` plus zweites `cudaStreamSynchronize` (20 ms gesamt).
4. Pro Experte ein `cublasSgemm` mit der Spaltenzahl `tokens_per_expert[e]`. Diese Formen kennt nur der Host.

Was der Host braucht: ausschließlich `tokens_per_expert` (Anzahl und Form der GEMM-Aufrufe). Die Sortier-Indizes könnte die GPU selbst berechnen.

## Alternativen
(a) Zählung und Sortierung in einem Kernel, nur die 256 Zähler zurück zum Host, eine Synchronisation. Implementiert (`k_mul_mat_id_sort`, ein Block, stabile Reihenfolge Experte, Token, Slot, damit dieselben Index-Arrays wie vorher entstehen). Bit-identisch, siehe unten. Spart die Host-Schleife (2,1 s von 60 s Gesamtzeit der Funktion, 3,6 %), den H2D-Transfer und die zweite Synchronisation. Das ist der gesamte Gewinn.

(b) Rücklesepunkt per Event oder gepinntem Puffer verschieben: bringt nichts. Ob `cudaMemcpyAsync` auf pageable oder pinned Speicher wartet, der Host-Thread muss `tokens_per_expert` kennen, bevor er das erste GEMM startet, und er startet auch die Layer der nächsten GPU im Layer-Split sowie den nächsten Ubatch. Solange er auf GPU k wartet, bekommt weder GPU 0 den nächsten Ubatch noch GPU k+1 seinen Teil. Die Pipeline über 4 Chips ist damit sequenziell. Messbar (nvidia-smi alle 0,5 s, Summe der Auslastung über 4 Chips, nur Abtastwerte mit Last, in "GPUs gleichzeitig aktiv"): M10 Schalter aus 0,96, Schalter an 0,98 (Fix a), MMQ-Pfad 1,69. Also: vor und nach Fix (a) ist immer nur eine GPU aktiv; erst der host-freie MMQ-Pfad aus 020 überlappt.

(c) MMQ-ID als Default: numerisch nicht identisch (Q8_1-Aktivierungen), scheidet aus. Der Wert ist als Referenz mitgemessen.

Ein echter Fix bräuchte keinen Host-Rücklesepunkt. Das geht mit cuBLAS nicht bit-identisch: Formen hängen von den Daten ab, Padding auf feste Spaltenzahl würde Kernel-Auswahl und Akkumulationsreihenfolge ändern, und `cublasGemmGroupedBatchedEx` gibt es erst ab CUDA 12.5 und mit Host-Formen. Gerätegesteuerte Graph-Starts (Device Graph Launch) brauchen sm_70+. Der einzige strukturelle Weg wäre ein Worker-Thread pro Gerät im CUDA-Backend (Aufrufe `graph_compute`, `event_record/wait`, `cpy_tensor_async` in dessen Warteschlange, mit hostseitigem Ordnen von Record vor Wait über Geräte hinweg). Das ist ein großer, riskanter Eingriff in die Backend-Semantik für alle Modelle und liegt außerhalb dieser Aufgabe; nicht versucht.

## Messwerte (Median von 3 Läufen, tok/s, Schalter aus / an)
M10 (N06), `GGML_CUDA_MULMATID_NOSYNC=0/1`:

| Modell | pp512 | pp2048 | tg64 |
|---|---|---|---|
| qwen3.6:35b Q4_K_M | 83.76 / 85.78 (1,02x) | 83.04 / 84.42 (1,02x) | 13.84 / 13.85 |
| gpt-oss:20b | 86.01 / 85.42 (0,99x) | 85.35 / 84.67 (0,99x) | 10.90 / 10.91 |
| qwen3.6:35b, MMQ-Referenz (020 an, Schalter aus) | 102.57 (1,22x) | 212.02 (2,55x) | - |

M60 (N02, Fremdlast, stark streuend), qwen3.6:35b:
- Erster Durchlauf: pp512 178.7 / 202.0, pp2048 175.0 / 196.3 (1,12x); tg64 20.65 / 25.78 (Streuung, Decode läuft gar nicht durch den geänderten Pfad, ne2 = 1 nimmt MMVQ). MMQ-Referenz: pp2048 501.1 (2,86x).
- Wechselnd A/B/A/B, pp2048, 3 Runden, je Median aus 3: aus 174.6 / 125.3 / 121.5, an 188.5 / 197.2 / 136.2. Paarweise 1,08x, 1,57x, 1,12x; bester gegen bester 1,13x. Nicht belastbar über 1,15x.
- gpt-oss:20b auf M60: pp512 0,88x, pp2048 0,99x, tg64 20.1 / 9.0 (Fremdlast, bimodal).

Gate (>= 1,15x pp2048 auf M10 oder M60): nicht erfüllt.

## Bit-Identität (Schalter 0 gegen 1)
- Greedy-Ausgabe (qwen3.6:35b, 6240-Byte-Prompt, 64 Token, Temperatur 0, `-b 512 -ub 512`): md5 gleich, M10 `29c228d5ef253edac1fd694b97ba5eff`, M60 `4c6ec537e90d54f257ad5b6f25a6e804`.
- llama-perplexity (`-b 512 -c 512`, 6 Chunks): alle Chunk-Werte und der Endwert identisch (M10 6.4399, M60 6.4649); die Dateien unterscheiden sich in der md5 nur wegen der Zeitstempel der Logzeile.
- Decode unverändert (tg64 M10: 13.84 / 13.85 und 10.90 / 10.91).

## Zeitverlust in der Synchronisation (qwen3.6:35b, M10, Schalter aus, Zeitstempel im Code)
1170 Aufrufe (pp512 + pp2048 + Warmup): Gesamtzeit in `ggml_cuda_mul_mat_id` 60,1 s (fast die ganze Laufzeit, weil der Host dort auf die GPUs wartet), davon Host-Sortierschleife 2,1 s (3,6 %), zweite Synchronisation 0,02 s, erste `cudaStreamSynchronize` 0,003 s (das Warten steckt im pageable-D2H-Kopieren und ist die Wartezeit auf die GPU-Arbeit selbst, nicht Overhead). Mit Fix (a): 59,1 s. nsys/nvprof wurden nicht benötigt; die Auslastungsmessung beantwortet die Frage nach der Überlappung direkt.

## Hinweis zur Verwertung
Der Fix (a) lohnt sich allein nicht. Auf Maxwell bleibt der Weg für Prefill-lastige MoE-Last der Opt-in-Schalter `GGML_CUDA_MMQ_MOE_MAXWELL=1` aus Patch 020 (2,55x auf M10, 2,86x auf M60 bei pp2048, nicht bit-identisch).

## Aufräumen
Worktree `wt-sync` samt Branch `wt/sync`, `devbuild-sync`, Build-Skript und Logs entfernt; `~/sync-test` auf N06 und N02 gelöscht (inkl. 13,8 GB gpt-oss-Kopie). N06: Container `ollama` gestoppt und wieder gestartet, healthy, 4x Tesla M10 erkannt. N02: Endpunkte gpu4..gpu7 unverändert healthy. `~/bonsai-port/repo` und `/opt/deployment/ollama/fork/repo` nicht verändert, nichts gepusht. Rohdaten: `data/` (m10, m60, m60-abab, suite.sh).
