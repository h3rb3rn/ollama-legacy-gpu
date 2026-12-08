# Aufgabe E / E2: MMQ für MoE (mul_mat_id) auf Maxwell

Basis E2: llama.cpp b12651 + Bonsai 001-016 (4167e9bad) + 017-019 (per `git apply`). Alle Messungen: qwen3.6:35b Q4_K_M (Blob d372de8e...), `-fa 1 -ctk q4_0 -ctv q4_0`, `GGML_CUDA_GRAPHS_LEGACY=1`, 4 Chips, CUDA-12-Libs aus dem Ollama-Legacy-Image, Dev-Build CUDA 12.0.1 (sm_50/52/75/86). Hardware: 4x Tesla M10 (N06, cc 5.0) und 4x Tesla M60 (N02, Chips gpu4..gpu7, cc 5.2; der Host trägt Fremdlast, die M60-Basiswerte streuen stark).

## Ergebnis in Kürze
1. `020-maxwell-moe-mmq.patch` (nur `mmq.cu`, +28/-2): MoE-MMQ auf cc >= 500 nur mit `GGML_CUDA_MMQ_MOE_MAXWELL=1` und nur für Batches ab `ne11 >= 8` (überschreibbar mit `GGML_CUDA_MMQ_MOE_MAXWELL_MIN_NE11`). Default AUS. Decode (ne11 = 1) nimmt exakt den alten Pfad: Greedy-Text mit kurzem Prompt (5 Token, 128 Token Ausgabe) ist mit Schalter 0 und 1 bit-identisch (md5 gleich, M10 und M60).
2. Der pp512-Effekt auf den M10 ist keine Batch-Größen-Frage der MMQ-Kernel, sondern die Pipeline über mehrere Batches (siehe unten). In der Produktionskonfiguration (Batch 512, Ubatch 512) ist die Beschleunigung bei M10 etwa 1,2x pro 512er-Batch, bei M60 etwa 1,5x bis 2,4x.
3. Dichte Modelle: MMQ über vmad ist langsamer als Dequantisierung + cuBLAS (0,62x bis 0,72x). Es gibt kein Patch 021.

## (1) Schwelle und Decode
Schwelle deaktiviert (`MIN_NE11=0`) gegen Schalter 0, `-ub 512`, 3 Läufe, 2 Wiederholungen, Median tok/s:

| ne11 (pp) | M10 aus | M10 an | Faktor | M60 aus | M60 an | Faktor |
|---|---|---|---|---|---|---|
| 1 | 11.1 | 11.1 | 1.00 | 4.9 | 5.0 | 1.00 |
| 2 | 15.7 | 15.6 | 1.00 | 9.3 | 9.2 | 0.99 |
| 4 | 22.7 | 22.8 | 1.00 | 16.2 | 16.3 | 1.01 |
| 8 | 19.5 | 20.0 | 1.02 | 6.6 | 23.1 | 3.5 |
| 16 | 20.3 | 21.6 | 1.07 | 10.0 | 36.1 | 3.6 |
| 32 | 28.4 | 34.9 | 1.23 | 15.0 | 67.8 | 4.5 |
| 64 | 37.3 | 47.7 | 1.28 | 23.9 | 114.5 | 4.8 |
| 128 | 54.4 | 73.7 | 1.35 | 76.8 | 160.1 | 2.1 |

Da die Entscheidung nur von ne11 abhängt, deckt diese Tabelle die Schwellen N = 8, 16, 32, 64 vollständig ab: Ab ne11 = 8 ist MMQ nirgends langsamer, auf M60 schon ab 8 viel schneller, auf M10 ab 16 messbar. Gewählt: N = 8 (Ausschluss von Decode und kleinen Drafts bis 7 Spalten). Wer auf M10 vorsichtiger sein will, setzt `MIN_NE11=32` (Faktor 1,23x). Der Decode-Rückgang von etwa 4 % aus Aufgabe E ist so nicht reproduzierbar: tg64 mit Schwelle aus/an M10: 12.9/13.0, 13.3/13.6, 13.8/13.3 (Finallauf, Reihenfolge Schalter 1 zweitens, +-4 % Streuung); der Pfad ist bit-identisch, es war Messrauschen und Reihenfolgeeffekt. M60-Decode streut bimodal (5 oder 20-26 tok/s) durch Fremdlast und ist nicht aussagekräftig; die Bit-Identität belegt den gleichen Pfad.

## (2) Batch-/Ubatch-Größe und pp512 (Standard-Schwelle, M10, Median tok/s)
| pp | ub512 aus | ub512 an | Faktor | ub1024 aus | ub1024 an | Faktor |
|---|---|---|---|---|---|---|
| 128 | 53.5 | 71.2 | 1.33 | 55.9 | 75.9 | 1.36 |
| 256 | 69.3 | 88.9 | 1.28 | 70.3 | 92.4 | 1.31 |
| 512 | 84.7 | 103.7 | 1.22 | 85.4 | 104.8 | 1.23 |
| 1024 | 85.0 | 161.7 | 1.90 | 102.0 | 110.5 | 1.08 |
| 2048 | 83.4 | 214.6 | 2.57 | 100.5 | 166.9 | 1.66 |

M60 (`ub512`): pp128 2.2x, pp256 2.3x, pp512 2.4x, pp1024 4.2x, pp2048 5.6x (gegen stark streuende Basis, auch gegen deren besten Einzelwert immer >= 1.5x).

Befund: Der Gewinn steigt mit der Zahl der Ubatches pro Prompt (1 Ubatch: 1,2x; 2: 1,9x; 4: 2,6x; mit ub1024 pp2048 nur 2 Ubatches: 1,66x). Das gilt auch mit `-b 512 -ub 512` (Produktion): pp2048 bleibt bei 212 tok/s (aus: 83). Die Zeit pro Ubatch ist bei MMQ nach dem ersten Ubatch etwa 3x kürzer (ca. 1,6 s statt 5 s auf M10). Erklärung (aus dem Code, nicht per Profiler bewiesen): Der cuBLAS-Pfad von `ggml_cuda_mul_mat_id` kopiert `ids` zum Host und synchronisiert den Stream zweimal pro MoE-Matmul (ggml-cuda.cu Zeilen 2841-2865). Das verhindert, dass aufeinanderfolgende Batches asynchron über die 4 Chips der Layer-Pipeline überlappen. Der MMQ-Pfad arbeitet ohne Host-Sync, deshalb überlappen die Batches. Der Gewinn hängt also an der Prompt-Länge (bei Agenten-Prompts mit mehreren tausend Token liegt er bei M10 nahe 2,5x, bei M60 bei 5x), nicht an der Ubatch-Größe der Kernel. Ubatch 1024 ist für M10 schlechter (weniger Batches in der Pipeline).

## Qualität (unverändert gegenüber E)
Perplexität wikitext-2 (60 KB, 24 Chunks, ctx 512), Schalter 0 gegen 1: M10 5.9197 gegen 5.9280 (+0.14 %), M60 5.9247 gegen 5.9303 (+0.09 %). Greedy mit langem Prompt (731 Token) weicht nach 20-30 Token ab (Q8_1-Aktivierungen), deshalb Default AUS.

## (3) Dichtes Modell qwen3.8:27b Q4_K_M (Experiment, Schalter nicht im Patch)
Versuch: MMQ für Q4_K/Q5_K/Q6_K/Q8_0 ohne Experten ab ne11 >= 32 (`GGML_CUDA_MMQ_DENSE_MAXWELL=1`, Diff nur im Dev-Build):
| System | Test | aus | an | Faktor |
|---|---|---|---|---|
| 4x M10 | pp512 | 18.6 | 11.6 | 0.62 |
| 4x M10 | pp2048 | 37.6 | 23.5 | 0.62 |
| 4x M10 | tg64 | 2.59 | 2.59 | 1.00 |
| 4x M60 | pp512 | 45.0 | 32.2 | 0.72 |
| 4x M60 | pp2048 | 90.1 | 64.7 | 0.72 |
| 4x M60 | tg64 | 5.8 | 5.6 | 0.96 (Streuung) |
Perplexität (4 Chunks): M10 5.8542 gegen 5.8523, M60 5.8357 gegen 5.8539 (+0.31 %, kleine Stichprobe). Dichter MMQ über vmad ist auf Maxwell langsamer als cuBLAS-F32, weil dort die Hauptlast eine dichte GEMM ist, für die cuBLAS gut optimiert ist; der MoE-Gewinn kommt dagegen vom Wegfall der Host-Syncs. Empfehlung: nicht weiterverfolgen, kein Patch 021. (Die Zahl 3.2 tok/s aus der Aufgabe entspricht hier nicht dem gemessenen 18.6 tok/s pp512 auf M10; wir nutzen KV q4_0 und FA.)

## Gate und Empfehlung
- Prefill >= 1.3x bei MoE: M60 ja in jeder Größe. M10 ja ab etwa 1000 Token Prompt (1,9x/2,57x), pro einzelnem 512er-Batch 1,22x (knapp darunter).
- Perplexität <= 0.5 %: ja.
- Empfehlung: Patch 020 als Opt-in aufnehmen (Default AUS bleibt Entscheidung des Nutzers); einschalten für prefill-lastige Agenten-Last. Patch 020 ist anwendbar auf 016+017+018+019 (`git apply --check` gegen die Ausgangsdatei und Rückwärtsprobe im Worktree mit 017-019 ok; die Patches 017-019 berühren `mmq.cu` nicht). Der Build mit dem finalen Patch (Default 8) ist kompiliert und gemessen.

## Aufräumen
Worktrees `wt-moemmq` und `wt-moemmq2` samt Branches, Build-Verzeichnisse, Testdaten und die Dateien auf N06/N02 sind entfernt. Der Container `ollama` auf N06 wurde gestoppt und wieder gestartet; die M60-Endpunkte wurden nicht angefasst.
