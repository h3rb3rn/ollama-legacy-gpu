# Aufgabe F: MMVQ R=4 für Standard-Quantisierungen (F1) und cuBLAS-Algorithmuswahl im Prefill (F2) auf Maxwell

Stand: 2026-12-02. Basis: Schicht 016 (HEAD 4167e9bad) plus 017 bis 019. Patch: `020-maxwell-std-mmvq-r4-optin.patch` (nur `ggml/src/ggml-cuda/mmvq.cu`, geprüft mit `git apply --cached --check` auf 016+017-019). Einen Patch 021 gibt es nicht (siehe F2).

## Entscheidung

| Teil | Gate | Ergebnis | Entscheidung |
|---|---|---|---|
| F1 (R=4, 4 Warps, bit-identisch) | >= 1,05x Decode auf M60 und M10 | M60: 1,047x (qwen3.5:9b), 1,015x (gpt-oss:20b); M10: 1,14x (9b), aber 0,88x (4b) | Gate nicht erreicht. Patch nur als Opt-in (Default AUS, `GGML_CUDA_MWP_STD_R4=1`). Nicht als Default übernehmen. |
| F2 (cuBLAS-Algorithmus) | >= 1,2x Prefill | Kein Algorithmus schneller als Standard (bestes Ergebnis 1,07x, innerhalb des Rauschens) | Kein Patch. |

## F1: Änderung (Patch 020)

- Nur Tabelle `MMVQ_PARAMETERS_MAXWELL` (cc < 6.1), nur `ncols_dst == 1`. Typen: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4, IQ4_NL, IQ4_XS, Q2_K bis Q6_K.
- Auswahl über den bereits von 017 genutzten Schalter `halve_iters`: `calc_nwarps` liefert 4, `calc_rows_per_block` liefert 4 (statt 2). `calc_rows_per_block` bekommt dafür den Parameter `halve_iters`.
- Schalter: `GGML_CUDA_MWP_STD_R4=1` schaltet ein, ohne Variable oder mit `0` bleibt es bei R=2 (Schicht 013). (Die Aufgabe nannte einen Kill-Switch; da das Gate verfehlt ist, ist die Logik umgekehrt: Default AUS.) `GGML_CUDA_MWP_PQ2_R4=0` aus 017 bleibt unverändert.
- Die Summationsreihenfolge je Thread ist die des R=2-Kernels (vier Warps, gleiche Zeilen-Reduktion), daher bit-identisch (siehe unten). Die Variante mit 1 Warp (R=4, wie 017 für PQ2_0) ändert die Reihenfolge der Warp-Reduktion und ist nicht bit-identisch (PPL 129,5788 statt 129,4658).
- Nebenwirkung: Der Kernel für `halve_iters` wird für diese Typen auch für sm_61+ mitkompiliert (identisch zum Standardkernel, nie gestartet). Das erhöht Kompilierzeit und Binärgröße etwas. Falls der Patch je Default wird, sollte das vermieden werden.

## F1: Messung

Methode: `llama-bench -ngl 99 -p 0 -n 64 (M10: -n 32) -r 3`, Varianten abwechselnd in einer Schleife, Docker-Container mit CUDA-12.0-Bibliotheken, Binary aus Dev-Build (CUDA 12.0.1, sm_50/52/75/86). Die Hosts sind nicht exklusiv: N02 (4 Kerne) teilt sich die CPU mit laufenden Produktions-Endpunkten; die Messwerte springen dort zwischen einem ruhigen Zustand (ca. 18 bis 19 tok/s) und einem gestörten (ca. 5 bis 12 tok/s). Gewertet wurden deshalb nur die ruhigen Läufe (Werte, die sich auf 1 % wiederholen).

Varianten: base = R=2 / 4 Warps (Schicht 013), r4w4 = R=4 / 4 Warps (Patch 020), r8w4 = R=8 / 4 Warps, r4w1 = R=4 / 1 Warp.

### M60 (N02, Chip von ollama-m60-gpu10; gpt-oss mit gpu10 plus gpu11), tok/s, ruhige Läufe

| Modell | base | r4w4 | r8w4 | r4w1 |
|---|---|---|---|---|
| qwen3.5:9b Q4_K_M, tg64 | 18,09 bis 18,15 | 18,94 bis 19,00 (1,047x) | 18,66 bis 18,70 (1,031x) | 19,04 bis 19,06 (1,051x) |
| gpt-oss:20b (MXFP4, MoE), tg64 | 25,60 | 25,99 (1,015x) | 24,86 (0,97x) | 25,90 (1,012x) |
| qwen3.8:27b Q4_K_M | nicht gemessen: 16,8 GB passen nicht auf 2 x 8 GiB | | | |
| qwen3.6:35b Q4_K_M | nicht gemessen: 21,7 GB passen nicht | | | |

### M10 (N11, Chip GPU-d8c208aa..., cc 5.0, vorher kein Modell geladen), tok/s, tg32, 5 Durchläufe (sehr stabil)

| Modell | base | r4w4 | r8w4 | r4w1 |
|---|---|---|---|---|
| qwen3.5:9b Q4_K_M (Blob 02d45dc1...) | 2,54 bis 2,62 (Median 2,57) | 2,90 bis 2,93 (1,14x) | 3,03 bis 3,06 (1,19x) | 3,10 bis 3,14 (1,22x) |
| qwen3.5:4b (4 Läufe) | 5,66 bis 5,69 | 4,96 bis 5,00 (0,88x) | 6,2 bis 6,3 (3 von 4; ein Lauf 5,0) | 5,42 bis 5,44 (0,96x) |

Endbinary (Patch-Stand, Default AUS) auf M10, qwen3.5:9b: ohne Variable 2,63, mit `GGML_CUDA_MWP_STD_R4=1` 2,93 tok/s, gleicher md5 der Ausgabe.

Auffällig: Auf M10 ist der Gewinn bei 9b (K = 4096) groß, beim 4b (K = 2560, nur 10 Q4_K-Blöcke je Zeile, 2. Schleifendurchlauf mit 4 Warps zu 25 % gefüllt) ein Verlust. Auf M60 ist die Bandbreite schon zu rund 60 % ausgelastet, es bleibt wenig Spielraum (1 bis 5 %). R=8 ist auf M10 besser, auf M60 schlechter als R=4.

### Mikrobenchmark (test-backend-ops perf, MUL_MAT, m=4096, n=1, k=14336, M60, Minimum von 2 Läufen, us/Aufruf)

| Typ | base | r4w1 | r4w4 |
|---|---|---|---|
| q4_0 | 258,4 | 248,9 | 251,6 |
| q5_0 | 326,8 | 325,9 | 399,6 (Rauschen) |
| q8_0 | 479,5 | 462,3 | 475,5 |
| q2_K | 220,5 | 199,1 | 197,4 |
| q3_K | 296,5 | 293,0 | 300,0 |
| q4_K | 289,2 | 278,5 | 276,2 |
| q5_K | 342,3 | 337,0 | 330,0 |
| q6_K | 407,6 | 409,5 | 395,7 |
| iq4_nl | 266,6 | 252,8 | 255,2 |
| iq4_xs | 396,7 | 333,7 | 348,7 |
| mxfp4 | 285,2 | 280,5 | 272,5 |

Einzelne Typen gewinnen (Q2_K, IQ4_XS bis 15 %), die in Q4_K_M-Modellen dominanten Q4_K und Q6_K nur 0 bis 4 %. (Die Mikrobenchmarks streuen auf N02 um bis zu 30 %, nur Minima sind belastbar.)

## F1: Ausgabe-Identität

Greedy-Erzeugung (`llama-completion -n 48 --temp 0 -s 1`, md5) und `llama-perplexity -c 128 --chunks 3 -b 1 -ub 1` (Dezimalstellen je Chunk):

| Modell / GPU | Variante | md5 Erzeugung | PPL je Chunk 1, 2, 3 |
|---|---|---|---|
| qwen3.5:9b / M60 | base | 762043d16678 | 159,9132 / 131,9596 / 129,4658 |
| | r4w4 | 762043d16678 | identisch |
| | r8w4 | 762043d16678 | identisch |
| | r4w1 | 762043d16678 | 160,9778 / 132,4012 / 129,5788 (nicht identisch) |
| qwen3.5:9b / M10 | base, r4w4, r8w4 | 1faa59fd3439 | 157,1104 / 129,0717 / 127,9508 (alle identisch) |
| | r4w1 | 1faa59fd3439 | 157,3080 / 129,2638 / 127,9973 (nicht identisch) |
| gpt-oss:20b / 2 x M60 | base, r4w4, r8w4 | 67cdc4cb5828 | 281,2829 / 265,9853 / 247,6048 (identisch) |
| | r4w1 | 1572b59b3fdf (andere Ausgabe) | 281,6145 / 265,4260 / 246,8096 (nicht identisch) |

Der Perplexitätstext ist ein Zufallswort-Text (`ppl.txt`, erzeugt, nicht abgelegt), die absoluten PPL-Werte sind daher hoch; verglichen wird nur auf Gleichheit.

## F2: cuBLAS-Algorithmus (nur Messung, Code nicht übernommen)

Die Messung nutzte eine Testvariante von `ggml_cuda_mul_mat_cublas_impl<F32>` (und des Slab-Pfads) mit `cublasGemmEx(..., CUBLAS_COMPUTE_32F, algo)` und Rückfall auf `cublasSgemm`, gesteuert über `GGML_CUDA_CUBLAS_ALGO` (-1/`d` = DEFAULT, 0..23). Der Pfad wird auf cc 5.2 für quantisierte Gewichte tatsächlich benutzt (die Algorithmen verändern die Durchsatzwerte sichtbar).

M60, qwen3.5:9b Q4_K_M, `llama-bench -p 512,2048 -n 0 -r 2` (tok/s):

| Algo | pp512 | pp2048 | | Algo | pp512 | pp2048 |
|---|---|---|---|---|---|---|
| unset (cublasSgemm) | 158,8 / 154,5 | 160,0 / 164,1 | | 7 | 121,5 | 119,6 |
| DEFAULT (-1) | 168,2 | 150,2 | | 8 | 87,2 | 86,0 |
| 1 | 67,8 | 69,1 | | 9 | 49,7 | 47,9 |
| 2 | 118,2 | 116,7 | | 10 | 84,4 | 84,2 |
| 3 | 87,6 | 87,4 | | 11 | 155,8 | 151,7 |
| 4 | 50,1 | 49,9 | | 12 | 168,0 | 166,0 |
| 5 | 90,5 | 89,6 | | 13 | 122,3 | 121,9 |
| 6 | 163,8 | 151,5 | | 0, 14 bis 23 | von cuBLAS auf cc 5.2 abgelehnt (Fehlerstatus, Rückfall auf Sgemm, Werte 150 bis 170 = Rauschen) | |

M10 (N11, 9b): unset 29,69 / 27,55 und 29,44 / 27,55, DEFAULT 29,53 / 27,59, Algo 12 29,38 / 27,47, Algo 6 23,88 / 23,82, Algo 11 22,89 / 22,73, Algo 2 17,40 / 16,83, Algo 7 17,60 / 17,49.

Ergebnis: Kein Algorithmus schlägt die Standardauswahl (die Algorithmen DEFAULT und 12 entsprechen ihr). Die P100-Beobachtung (ALGO6: pp512 +52 %) lässt sich auf Maxwell nicht reproduzieren: ALGO6 liegt bei pp512 im Rauschband von Sgemm, bei pp2048 darunter. Das Gate von 1,2x ist deutlich verfehlt, es entfällt daher auch der Opt-in-Patch. Die Prüfung der Ausgabe-Identität wurde nicht durchgeführt, weil es keinen Gewinn gibt. qwen3.8:27b wurde für F2 nicht gemessen (passt nicht auf M60/M10).

## Einschränkungen

- Die M60-Messungen konnten nur in ruhigen Phasen ausgewertet werden (geteilter 4-Kern-Host mit Produktionslast); die Faktoren sind Best-of-Vergleiche gleicher Zustände.
- M10: nur ein 8-GiB-Chip erlaubt, daher nur qwen3.5:9b und 4b. gpt-oss:20b, qwen3.8:27b und qwen3.6:35b passen nicht.
- qwen3.5:9b auf N11 (5,23 GiB) und N02 (5,28 GiB) sind verschiedene Blobs (nicht direkt vergleichbar).
- Die CPU-Backend-Bibliothek für N11 (Ivy Bridge ohne AVX2) wurde nur für den Test ohne AVX2/FMA gebaut; die GPU-Kernel sind dieselben.

## Aufräumen

Worktree `wt-f`, Branch `wt/f`, alle `devbuild-f*`-Verzeichnisse, Hilfsskripte (`dev-build-f.sh`, `dev-build-ft.sh`, `dev-build-cpu.sh`) und die Testdaten auf N02/N11 (`/var/tmp/ftest`) wurden entfernt; `repo` und `fork/repo` nicht verändert, nichts gepusht. Produktionscontainer unberührt.
