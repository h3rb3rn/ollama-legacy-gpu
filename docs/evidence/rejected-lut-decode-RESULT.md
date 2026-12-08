# Aufgabe H: LUT-/prmt-Decode-Kernel für PQ2_0 und PTQ1_0 auf Maxwell (sm_52)

Stand: 2026-12-01. Basis: llama.cpp b12651 + Bonsai-Schichten 001-016 (`~/bonsai-port/base`, Branch `bonsai-port`, HEAD 4167e9bad).

## Entscheidung

**Nicht in llama.cpp eingebaut.** Das Gate (>= 1,3x Decode-Durchsatz auf den Bonsai-27B-Matrixformen) ist nicht erreicht.

| Ansatz | bester Gewinn gegen den aktuellen Kernel (Median, 4 Formen) | Urteil |
|---|---|---|
| P1: prmt mit maskiertem Selektor (2 statt 4 prmt je 8 Gewichte) | 0,85x bis 1,0x | kein Gewinn |
| P4: aktivierungsseitige Shared-Memory-Tabelle (T-MAC/LUT-GEMM, g=2) | 1,00x bis 1,13x | Gate verfehlt |
| P5: prmt-Registertabelle (ein prmt = zwei Zeilen) | 0,3x bis 0,4x (wegen 4x Gewichtsbytes) | nicht brauchbar |
| T1/T2 (PTQ1_0: vsub4 bzw. `*3` ersetzt) | 0,8x bis 1,0x | kein Gewinn |

Es gibt keine Patch-Datei, kein llama-bench-Lauf und keine Änderung an Schicht 016. Der Worktree wurde ohne Commit entfernt (nur die Mikrobenchmark-Dateien lagen darin).

Ein Nebenbefund ist wertvoller als der LUT-Ansatz: Die Kernel-Geometrie für PQ2_0 auf cc < 6.1 (R=2 Zeilen, 4 Warps) ist im Mikrobenchmark 1,0x bis 1,18x langsamer als R=4, 1 Warp (siehe Abschnitt "Nebenbefund").

## Aufbau

- Quelle: `microbench/lut_decode.cu` (ein Datei, `nvcc -O3 -arch=sm_52`, CUDA 12.0.1 im Image `nvidia/cuda:12.0.1-devel-ubuntu22.04`).
- Hardware: nur N02, der M60-Chip von `ollama-m60-gpu10` (UUID `GPU-7f021140-3dc0-fa70-d14a-f4c4d6c42420`, `nvidia-smi` Index 10), 16 SM, 1177 MHz (Geräteattribut), L2 2 MiB. Container blieb unberührt, der Chip hatte 0 MiB belegt. Die Läufe liefen in einem eigenen Wegwerf-Container mit `--gpus device=<UUID>`.
- Die Kernel haben die Struktur von `mmvq.cu` (Thread-Zuordnung `kbx = tid/4`, `iqs = tid&3`, Reduktion über Warps wie im Original). `P0` ist eine Kopie von `vec_dot_pq2_0_q8_1`, `T0` eine Kopie von `vec_dot_ptq1_0_q8_1`, jeweils mit der VMAD-Emulation von `ggml_cuda_dp4a` (cc 5.x). Aktivierungen sind echte Q8_1-Blöcke (36 B), Gewichte der Stock-Blocklayouts (PQ2_0 34 B, PTQ1_0 28 B).
- Messung: je Variante Bestwert aus 3 Wiederholungen zu je 60 Aufrufen (P4/P5: 30), dazu 3 komplette Prozessläufe; Tabellen zeigen den Median der 3 Läufe (`microbench/aggregate.txt`, Rohlogs in `microbench/logs/`). Der erste Lauf der ersten Form ist durch Takthochlauf verrauscht (P0 68 bis 105 µs), daher Median.
- "GB/s effektiv" = gelesene Gewichtsbytes in der Original-Packung / Zeit. Die Lese-Decke ist eine reine uint4-Leseschleife über dieselben Bytes.
- Korrektheit: P0 und P1 sind bit-identisch (selbe Float-Reihenfolge, nur der Integerteil unterscheidet sich). P4/P5 haben dieselben exakten Integersummen, aber andere Float-Summationsreihenfolge (Split-K mit `atomicAdd`): relativer Fehler gegen eine Double-Referenz 1e-9. T1/T2 sind bit-identisch zu T0.

## Befehlsdurchsatz (M60, Lane-Ops je Takt und SM, Median)

| Operation | ops/Takt/SM | Kosten in FFMA-Slots |
|---|---|---|
| FFMA | 138 | 1 |
| IADD | 132 | 1 |
| LOP (xor) | nominal 128 (gemessen 446, ptxas faltet die xor-Kette: Messwert ungültig) | 1 |
| SHL / SHR / BFE / PRMT | 72 | 2 |
| VMAD (ein Byte-MAC) | 70 | 2 |
| VABSDIFF4.add (SAD) | 71 | 2 |
| VSUB4 | 51 | 2,7 |
| IMUL32 / IMAD32 (XMAD-Folge) | 48 | 2,9 |
| POPC | 37 | 3,7 |
| VADD4 | 35 | 3,9 |
| LDS (konfliktfrei) | 33 | 4,2 |
| SHFL | 32 | 4,3 |

Ein VMAD kostet also nur 2 Slots (nicht 4), ein `dp4a`-Ersatz 8 Slots für 4 Gewichte. Ein LDS kostet 4 Slots. Die Tabelle aus der Literatur (LUT ersetzt Multiplikation) kehrt sich auf Maxwell damit nicht um: ein Tabellen-LDS für zwei Gewichte (4 Slots + Indexberechnung) kostet ungefähr so viel wie zwei VMAD (4 Slots).

## Mikrobenchmark PQ2_0 (Median, µs je Matrix-Vektor-Produkt)

| Form (Zeilen x K) | Lese-Decke | P0 aktuell (R=2, NW=4) | P1 prmt (R=2, NW=4) | P0 Geometrie R=4 NW=1 | P4 LUT (beste R/S) | P5 prmt-Tabelle | P4 gegen P0 aktuell |
|---|---|---|---|---|---|---|---|
| 5120 x 5120 | 52,3 | 73,7 | 73,7 | 62,7 | 70,1 | 200,4 | 1,05x |
| 17408 x 5120 | 166,8 | 208,0 | 220,7 | 187,7 | 184,9 | 632,5 | 1,13x |
| 5120 x 17408 | 167,0 | 198,3 | 216,4 | 196,0 | 198,4 | 641,3 | 1,00x |
| 17408 x 17408 | 570,7 | 673,4 | 771,2 | 641,0 | 626,8 | 2139,8 | 1,07x |

Effektiver Durchsatz: P0 aktuell 94 bis 120 GB/s, P4 99 bis 128 GB/s, Lese-Decke 133 bis 144 GB/s.

Obergrenze: Selbst ein Kernel ohne jede ALU-Arbeit erreicht höchstens die Lese-Decke. Das ergibt gegenüber P0 aktuell nur 1,41x / 1,25x / 1,19x / 1,18x für die vier Formen. Für PQ2_0 ist das 1,3-Gate damit auf drei von vier Formen auch theoretisch nicht erreichbar.

### Befehle je Gewicht (SASS, Schleifenkörper von `cuobjdump -sass`, `microbench/sass_loops.txt`)

| Variante | Instruktionen / Gewicht | davon VMAD | PRMT | LDS | geschätzte ALU-Slots / Gewicht (Takt-Messung ALU-only) |
|---|---|---|---|---|---|
| P0 R=2 NW=4 | 2,73 | 1,00 | 0,50 | 0 | 5,2 bis 5,8 |
| P0 R=4 NW=1 | 2,59 | 1,00 | 0,50 | 0 | 4,1 bis 4,4 |
| P1 R=4 NW=1 | 2,40 | 1,00 | 0,31 | 0 | 4,2 bis 4,5 |
| P4 R=4 (Tabelle im Shared Memory) | 2,95 | 0 | 0,03 | 0,50 | 3,6 bis 4,1 |
| P5 R=2 (prmt-Tabelle, Selektor fertig im Speicher) | 2,43 | 0 | 0,52 | 0,06 | 4,8 bis 5,4 |
| T0 PTQ1_0 R=4 | 5,76 | 1,00 | 0,38 | 0 | 7,5 bis 8,1 |
| T2 PTQ1_0 (`*3` als Schiebe-Addition) | 5,20 | 1,00 | 0,38 | 0 | 7,3 bis 7,8 |

"ALU-only": derselbe Kernel liest die Gewichte aus einem kleinen, cache-resident gehaltenen Ausschnitt. Slot = eine FFMA-Lane; gemessen als Zeit x 16 SM x 128 Lanes x Takt / Gewichte.

Die ALU-only-Zeit von P0 aktuell (204,8 µs auf 17408 x 5120) liegt praktisch gleich der Vollzeit (208,0 µs): **der aktuelle PQ2_0-Decode ist auf M60 ALU- bzw. Issue-gebunden, nicht bandbreitengebunden.** Mit der anderen Geometrie (R=4 NW=1) sinkt die ALU-Zeit auf 152,7 µs, die Vollzeit auf 187,7 µs, dort dominiert dann die Bandbreite.

### Warum die Tabellen nicht 2x bringen

1. Der aktuelle Kernel verwendet bereits prmt für die Decodierung (`__byte_perm(0x020100FF, ...)`). Maskierte Selektoren (P1) sparen nur 24 von 331 Instruktionen (7 %); die 128 VMAD (39 % der Instruktionen, die Hälfte der ALU-Slots) bleiben.
2. Die Shared-Memory-Tabelle (P4) ist mit g=2 bankkonfliktfrei (16 int16-Einträge = 8 Wörter = 8 Bänke, Lanes mit gleichem Wort broadcasten). Die Literatur-Aussage "Bank-Konflikte" trifft hier nicht zu; der Grenzwert ist der LDS-Durchsatz von 32 Lane-Ops je Takt. Ein LDS (4 Slots) deckt zwei Gewichte ab, dazu kommen Index-Extraktion (SHR + LOP + IADD, etwa 3 bis 4 Slots je Paar) und Tabellenaufbau. Das ergibt 3,6 bis 4,1 Slots/Gewicht gegen 4,1 bis 4,4 bei P0 in derselben Geometrie, also höchstens 1,1x ALU-Vorteil.
3. P4 gewinnt dort, wo es gewinnt (17408 x 5120), vor allem durch die Geometrie (Lane = Zeile, coalesced relayoutierte Gewichte, Split-K), nicht durch die Tabelle. Gegen P0 mit der Geometrie R=4 NW=1 ist P4 nur 0,89x / 1,02x / 0,99x / 1,02x schnell.
4. Die prmt-Registertabelle (P5) braucht pro prmt einen fertigen 16-Bit-Selektor je Zeilenpaar, Paar und Bitebene; das sind 4x so viele Gewichtsbytes (8 statt 2 Bit/Gewicht). Selbst als ALU-Obergrenze (Selektoren aus dem Cache) kostet P5 4,8 bis 5,4 Slots/Gewicht, mehr als P0 in guter Geometrie. Mit echtem Speicher ist P5 bandbreitengebunden bei etwa 35 GB/s effektiv.
5. Die Aussage "prmt-basierte 8-Einträge-Tabellen theoretisch 2x ALU" aus der Literaturtabelle ist damit widerlegt: bestenfalls 1,35x ALU bei 4x Speicher (P5, nach SASS-Slots), real 0,9x.

## Mikrobenchmark PTQ1_0 (Median, µs)

| Form | Lese-Decke (28/34 der PQ2-Decke) | T0 aktuell (R=4, NW=1) | T1 (vsub4 -> 3 Op) | T2 (`*3` -> shl+add) | T0 gegen Decke |
|---|---|---|---|---|---|
| 5120 x 5120 | 43 | 78,0 | 77,8 | 85,8 | 1,8x |
| 17408 x 5120 | 137 | 243,3 | 306,7 | 306,4 | 1,8x |
| 5120 x 17408 | 138 | 273,4 | 301,6 | 301,8 | 2,0x |
| 17408 x 17408 | 470 | 911,5 | 1008,7 | 988,9 | 1,9x |

PTQ1_0 ist wie bekannt stark ALU-gebunden (rund 1,9x über der Lese-Decke, 7,5 bis 8,1 ALU-Slots/Gewicht; im Schleifenkörper 188 XMAD für `v*3`, 128 VMAD). T2 spart ALU-only 3 bis 9 %, ist aber im echten Lauf (DRAM) nicht schneller, auf drei Formen sogar 20 % langsamer (Ursache nicht untersucht); T1 verschlechtert ebenso. Beide sind bit-identisch zu T0. Kein Einbau.

Was auf PTQ1_0 theoretisch trägt: die Gewichte in 2-Bit-Codes umkodieren und den P4-Kernel verwenden. Da die Ternärwerte als 2-Bit-Codes 0..2 in dieselbe P4-Datenstruktur passen, gelten die P4-Zeiten für PQ2_0 genau als Proxy: 70,1 / 184,9 / 198,4 / 626,8 µs gegen T0 78,0 / 243,3 / 273,4 / 911,5 µs, also 1,11x / 1,32x / 1,38x / 1,45x. Das wäre das Gate auf 3 von 4 Formen, aber nur mit folgenden Kosten, deshalb nicht umgesetzt:
- +21 % Gewichtsspeicher (34 statt 28 B je 128 Gewichte). Bonsai-27B-PTQ1_0 (geschätzt 5,9 GB bei 1,75 bit/Gewicht) würde etwa 7,2 GB und passte nicht mehr auf einen 8-GiB-M60-Chip.
- Das Relayout (Lane = Zeile, Kachel 32*R Zeilen) ist inkompatibel mit dem fused Prefill-GEMM aus Schicht 016 und dem generischen Pfad (Original-Blocklayout); beide Layouts parallel zu halten verdoppelt den Speicher.
- Split-K mit `atomicAdd` macht die Float-Summation nichtdeterministisch (nicht bit-identisch, nur perplexity-gleich zu erwarten).

## Nebenbefund: Kernel-Geometrie für PQ2_0 auf cc < 6.1

Der Sweep über R in {1,2,4} und NW in {1,2,4} zeigt für PQ2_0 (nur Mikrobenchmark, Struktur von `mmvq.cu`):

| Form | R=2 NW=4 (heute) | bester Sweep-Punkt | Gewinn |
|---|---|---|---|
| 5120 x 5120 | 73,7 | 62,7 (R=4 NW=1) | 1,18x |
| 17408 x 5120 | 208,0 | 187,7 (R=4 NW=1) | 1,11x |
| 5120 x 17408 | 198,3 | 196,0 (R=4 NW=4) | 1,01x |
| 17408 x 17408 | 673,4 | 641,0 (R=4 NW=1) | 1,05x |

Ursache für K=5120: `nb = 40` Blöcke zu je 128 Elementen, ein Block mit 4 Warps arbeitet 32 Blöcke je Iteration; 40 = 32 + 8, also arbeitet nur ein Viertel der Threads in der zweiten Iteration. Mit NW=1 (8 Blöcke je Iteration) sind es 5 gleichmäßige Iterationen. Im `mmvq.cu` gibt es einen `small_k`-Pfad; ob er für diese Formen greift, wurde nicht geprüft. Das ist ungetestet im echten llama.cpp (kein llama-bench, nur Mikrobenchmark). Vorschlag für eine eigene Aufgabe: `calc_nwarps`/`calc_rows_per_block` für PQ2_0, ncols_dst=1, `MMVQ_PARAMETERS_MAXWELL` auf 1 Warp / 4 Zeilen setzen (wie bei PTQ1_0) und mit llama-bench auf Bonsai-PQ2_0 gegenmessen. Erwartung nach Mikrobenchmark: 1,0x bis 1,18x je Matrix, in Summe wenige Prozent bis etwa 10 % Decode.

## Einschränkungen

- Nur ein M60-Chip, Messrauschen bis etwa 10 % zwischen den Läufen (Median genommen; die erste Form im ersten Lauf bis 40 % verrauscht). Der Chip-Takt wurde nicht fixiert.
- Mikrobenchmark statt End-to-End: Fusion (gate/bias), `ids`, mehrere Kanäle und Kernel-Start-Overhead des echten MMVQ-Kerns fehlen. Die Verhältnisse zwischen Varianten sind belastbarer als die Absolutwerte.
- Die P5-Zeiten im Realbetrieb sind bandbreitenbedingt; die ALU-Aussage zu P5 stammt aus dem ALU-only-Lauf.
- PTQ1_0 wurde nur mit Varianten der bestehenden Dekodierung gemessen (T1, T2) und mit dem P4-Proxy. Eine echte Tabellen-Umkodierung der 5-Trits-pro-Byte-Packung (243 Einträge) wurde nicht gebaut: ein Byte deckt 5 Trits ab, die zu 5 verschiedenen Aktivierungswörtern gehören (Elemente 16*t+i), eine 256-Eintrag-Tabelle je Byte würde nach einem LDS.64 eine 4x5-Transposition per prmt erfordern.

## Dateien

- `microbench/lut_decode.cu`: Quelle (alle Varianten, ALU-only, Instruktionsdurchsatz).
- `microbench/build.sh`, `microbench/run_build.sh`: Bau auf N02 im CUDA-12.0.1-Image (Logdatei, `until`-Schleife).
- `microbench/logs/run_{a,b,c}.log`: Rohlogs der drei Läufe. `microbench/aggregate.txt` (Mediane), `microbench/aggregate.py`.
- `microbench/sass_loops.py`, `microbench/sass_loops.txt`: Instruktionszählung der Schleifenkörper.
