# Aufgabe H2: PQ2_0-Decode auf cc < 6.1 mit R=4 / 1 Warp (Schicht 017)

Stand: 2026-12-01. Basis: Schicht 016 (HEAD 4167e9bad). Patch: `017-pq2-r4.patch` (nur `ggml/src/ggml-cuda/mmvq.cu`, wendet sich sauber auf 016 an).

## Entscheidung

**Auf M60 bestätigt (1,19x Decode), Gate auf M10 formal offen.** Die M10-Messung wurde nicht durchgeführt (siehe unten); M10 und M60 sind beide cc 5.2 und laufen durch denselben Kernel, ein Verlust ist nicht zu erwarten, aber nicht gemessen. Empfehlung: Patch übernehmen, M10-Gegenmessung nachholen, sobald die Chips 7 bis 10 auf N04 frei sind.

## Änderung

- Nur `GGML_TYPE_PQ2_0`, nur Tabelle `MMVQ_PARAMETERS_MAXWELL` (cc < 6.1), nur `ncols_dst == 1`.
- Auswahl über den vorhandenen Template-Schalter `halve_iters` (auf Maxwell bisher ungenutzt): `calc_nwarps` liefert dann 1, `calc_rows_per_block` bei `nwarps == 1` 4 Zeilen. `should_halve_iters` schaltet ihn für PQ2_0 auf Maxwell ein.
- Kill-Switch: `GGML_CUDA_MWP_PQ2_R4=0` stellt R=2 / 4 Warps wieder her (einmal pro Prozess gelesen).
- Der `small_k`-Pfad hat Vorrang und ist unverändert (greift nur für K < 4096, also nicht für K=5120/17408).
- Alle anderen Typen, Prefill (ne11 > 1) und sm_61+ sind unberührt.

## Messung M60 (N02, M60-Chip von ollama-m60-gpu10, Container unberührt)

Bonsai-2.5-27B-PQ2_0 (7,5 GB), `llama-bench -ngl 99 -p 64 -n 64,128 -r 1`, je 3 Prozessläufe, abwechselnd, Median, Tokens/s. Binary: Dev-Build CUDA 12.0.1, sm_50/52/75/86.

| Test | R=2 / 4 Warps (Schalter 0) | R=4 / 1 Warp (Schalter 1) | Faktor | Einzelwerte aus / an |
|---|---|---|---|---|
| tg64 | 10,42 | 12,41 | 1,19x | 10,39 10,42 10,43 / 12,39 12,41 12,45 |
| tg128 | 10,39 | 12,38 | 1,19x | 10,37 10,39 10,42 / 12,38 12,38 12,42 |
| pp64 | 35,05 | 35,12 | 1,00x | 35,02 35,05 35,18 / 35,03 35,12 35,12 |

Gesamtgewinn größer als vom Mikrobenchmark erwartet (1,01x bis 1,18x je Matrix), weil das Modell überwiegend K=5120 (Faktor 1,18x) enthält.

## Ausgabe-Identität

`llama-perplexity -c 128 --chunks 6 -b 1 -ub 1` (Decode-Pfad, ppl.txt):

| Schalter | PPL |
|---|---|
| 0 (R=2) | 4,1363 +/- 0,43438 |
| 1 (R=4) | 4,1353 +/- 0,43441 |

Abweichung 0,02 % (Toleranz 0,5 %); gegen die Referenz 4,1335 (Lauf mit -b 64) 0,07 % bzw. 0,04 %. Die Summationsreihenfolge der Zeilenreduktion ändert sich (1 statt 4 Warps).

## M10 (N04): nicht gemessen

Der Chip GPU-f668b685-... (Index 7) war belegt (4,5 GiB, 15 bis 23 % Auslastung, die Nachbarchips 8 und 9 ebenso, Modell qwen3.6:35b im Produktionscontainer `ollama-m10` geladen; Chip 8 zeigte zeitweise 100 %). Die Bedingung "keine andere Last" war nicht erfüllt; das Produktionsmodell wurde deshalb nicht entladen. Das 7,5-GB-Modell passt auf den 8-GiB-Chip nur bei leerem Chip. Offen: dieselbe Messreihe mit `/var/tmp/r4test`-Skripten (`r4run.sh`) auf Index 7.

## Aufräumen

Worktree `wt-r4`, Branch `wt/r4`, `devbuild-r4`, Build-Skript/-Logs und die Testdaten auf N02 (`/var/tmp/r4test`: Modell, Binaries, Logs) entfernt; `repo` und `fork/repo` nicht verändert, nichts gepusht.
