# Maxwell: Wide-Load-MMVQ für Q4_K/Q6_K (Patch 022, opt-in)

Aufgabe: Decode von `qwen4:35b-a3b` (56B, 256 Experten, Q4_K_M) auf Tesla M10/M60 beschleunigen. Der nvprof-Befund (4× M10): K-Quant-MMVQ-Kernel
belegen ~85 % der GPU-Zeit und erreichen auf M10 nur 15–25 % der Speicherbandbreite (Experten-Matrizen 512×2048: ~17 %).

## Ergebnis in einem Satz

**Ein eigener Kernel für Q4_K (inkl. fusioniertem gate+up) und Q6_K (Experten-Down) bei einer Aktivierungsspalte bringt auf 4× M10 mit CUDA-Graphs
(Produktionsbetrieb) für `qwen4:35b-a3b` +24 % Decode (9,40 → 11,67 tok/s), `qwen3.6:35b` +22 %, dichte Q4_K-Modelle +18 % (qwen3.8:27b) bis +50 % (qwen3.5:9b)**,
bei numerisch gleichwertigem Ergebnis (nicht bit-identisch, daher opt-in: `GGML_CUDA_MMVQ_WIDE=1`). Bonsai (PQ2_0/PTQ1_0) wird nicht berührt (0 Wide-Aufrufe, gleiche tok/s).

**Korrektur einer früheren Fassung:** eine erste Messung nannte +52 % für qwen4. Die Basis (4,36 tok/s) war ohne CUDA-Graphs und teilweise kalt (page cache);
gleiche Bedingungen ergeben 5,51 → 6,65 (+21 %) ohne Graphs.

## Warum der Standard-Kernel langsam ist

`mul_mat_vec_q` ordnet 16 Threads einem 256er-Superblock zu; jeder Thread lädt 2×32 Bit plus gepackte Scales und trägt eine Shared-Memory-Reduktion
pro Zeilenpaar. Auf Maxwell (kein `dp4a`, kleine SMs) begrenzen Ladebefehle und Blocksynchronisation, nicht der DRAM. Der Test mit denselben
Ladezugriffen ohne Mathematik erreicht 61 GB/s (M10, 73 %), die volle Mathematik 38 GB/s.

## Kernel

* Q4_K: eine Lane = eine 32-Byte-Quantgruppe (64 Gewichte), 16-Byte-Ladungen (`LDG.128`), 4 Zeilen je Warp in Flug, Aktivierungen einmal je Block in
  Shared Memory (int8, d8, exakte Summen), `dp4a` (VMAD-Emulation aus Patch 007), Warp-Shuffle-Reduktion. Gate-Fusion (swiglu) im selben Kernel.
* Q6_K: eine Lane = 4 aufeinanderfolgende Gewichte je Viertel (16 Gewichte); 16-Bit-Ladungen (Superblock 210 Byte, nur 2-Byte-ausgerichtet);
  Bias (−32) über exakte Aktivierungssummen statt `__vsubss4`.
* Ganzzahlige Skalarprodukte sind exakt gleich dem Standardkernel, nur die Reihenfolge der Float-Summen unterscheidet sich (relativ ~2e-7).
* Gating: nur `cc < 610`, nur `ncols_dst == 1`, nur Q4_K/Q6_K, ohne Bias/Scale/Shared-Expert-Fusion; sonst Standardkernel. Dichtes Q4_K nur auf
  `cc == 500` (M10): auf sm_52 ist der Zwei-Zeilen-Standardkernel gleich schnell. Dichtes Q6_K nur mit `GGML_CUDA_MMVQ_WIDE=2` (experimentell,
  mit der 248k-Zeilen-Ausgabeschicht langsamer: qwen4 5,42 statt 6,64 tok/s).

## Messung 1: Mikrobenchmark (ein Chip, zufällige Daten, 256 Experten, 8 aktiv)

`bench_moe.cu`, `bench_q6.cu` (gleiche Ordner), Build `build.sh` (CUDA 12.0.1, sm_50+sm_52). Referenz „Standard“ = ausgerolltes Image (eine Zeile je Block);
„Patch 013“ = zwei Zeilen je Block.

| Fall | Chip | Standard | Patch 013 | wide | Gewinn vs. Standard / vs. 013 |
|---|---|---:|---:|---:|---|
| Q4_K 512×2048, 8 Experten, gate+up fusioniert | M10 | 314 µs (30 GB/s) | 250 µs | 142 µs (66 GB/s, 80 %) | 2,2× / 1,75× |
| dito | M60 | 328 µs | 192 µs | 86 µs (109 GB/s) | 3,8× / 2,2× |
| Q6_K 2048×512, 8 Experten (down) | M10 | 434 µs | 294 µs | 185 µs | 2,3× / 1,6× |
| dito | M60 | 158 µs | 107 µs | 84 µs | 1,9× / 1,3× |
| Q4_K 12288×2048 dicht (GDN/Attention-Projektion) | M10 | 610 µs | 350 µs | 214 µs (66 GB/s) | 2,85× / 1,6× |
| dito | M60 | 208 µs | 128 µs | 142 µs | **langsamer als 013 → dort nicht aktiv** |

Verworfen im selben Test: FP32-FMA-Variante mit Nibbles als Denormal-Floats (rechnerisch exakt, aber Denormale laufen auf Maxwell langsam: 8,7–21 GB/s).

## Messung 2: End-to-End `llama-bench` tg48, 4× Tesla M10 (N04, GPUs 7–10, `-ngl 99 -fa 1 -ctk/-ctv q4_0`, 3 Wiederholungen)

Basis enthält bereits Patch 013 (Zwei-Zeilen-Kernel). „Graphs“ = `GGML_CUDA_GRAPHS_LEGACY=1` (wie in Produktion auf N11/N04, im Base-Tree nur als Dev-Tweak).

| Modell | Graphs | `WIDE=0` | `=1` | Gewinn |
|---|---|---:|---:|---:|
| qwen4:35b-a3b (Q4_K_M, 33,6 GiB) | an | 9,40 ± 0,34 | **11,67 ± 0,53** | +24 % |
| qwen4:35b-a3b | aus | 5,51 ± 0,02 | 6,65 ± 0,03 | +21 % |
| qwen3.6:35b (Q4_K_M, 20,2 GiB) | an | 12,42 ± 0,15 | 15,19 ± 0,21 | +22 % |
| qwen3.5:9b (dicht) | an | 6,57 ± 0,27 | 9,88 ± 0,09 | +50 % |
| qwen3.8:27b-q4_K_M (dicht) | an | 2,75 ± 0,03 | 3,25 | +18 % |
| Bonsai 2.5 27B PQ2_0 / PTQ1_0 | aus | 2,81 / 2,39 | 2,84 / 2,39 | 0 (kein Q4_K/Q6_K) |

`WIDE=2` (dichtes Q6_K auch für die 248k-Zeilen-Ausgabeschicht) ist nicht besser (qwen4 11,59). Der Gewinn ohne die Kleinst-K-Variante (Zeilen je Warp bei K=256) war
mit Graphs nur 9,85 → 10,70: 81 Aufrufe je Token mit 256 Spalten ließen 28 von 32 Lanes leer.
Der Tokenizer `qwen4` fehlt im Base-Tree (b12651); für die qwen4-Messung wurde im lokalen Build nur der Pre-Tokenizer-Name auf `qwen35` gemappt (Dev-Hack, nicht Teil des Patches).

## Korrektheit

* `test-backend-ops` (M10): `MUL_MAT`/`MUL_MAT_ID` für `q4_K`/`q6_K`: 68+45 bzw. 92+7 Fälle OK in beiden Modi, 0 FAIL. Der Abbruch `convert_func != nullptr` tritt
  auch im Basismodus auf (anderer Typ, unabhängig).
* Schattenvergleich `GGML_CUDA_MMVQ_WIDE_CMP=1` (jeder Aufruf zusätzlich mit dem Standardkernel, Vergleich): keine Abweichung über 1e-5 relativ in einem
  Perplexity-Lauf von qwen3.6:35b (inkl. ~3.200 Einzel-Experten-Aufrufe im Prefill).
* KL-Divergenz gegen die Basis (qwen3.6:35b, 6×256 Token): wide 0,0013 (gleiches Top-Token 97,9 %). Zum Vergleich: dieselben Standardkernel mit
  `-ub 128` bzw. `-ub 64` statt 256 weichen um 0,0034 bzw. 0,0030 ab (Router-Flips in 40 MoE-Schichten). Die Abweichung liegt unter dem Rauschboden.
  PPL: 21,542 (Basis) gegen 21,528 (wide), innerhalb ±2,4.

## Weitere untersuchte Hebel (qwen4, 4× M10) – Ergebnisse

* **Ausgabeschicht** (Q6_K 248.320×2048, ~10 ms/Token, 12 %): Mikrobenchmark `bench_q6d.cu`: die Wide-Geometrie ist dort schlechter (24 gegen 47–54 GB/s). Die generische Geometrie
  `nwarps=1, 4 Zeilen` ist 14 % schneller auf M10 (7,8 statt 8,9 ms) und auf M60 18 % (3,1 statt 3,8 ms), aber nicht bit-identisch und nur ~1,5 % Gesamtgewinn: nicht umgesetzt.
* **Paralleles Decode / Mehrspalten-Kernel (022c)**: `mmvq_wide_q4_K/q6_K<R, NC>` für dichte Gewichte mit 2..8 Aktivierungsspalten (Schalter `GGML_CUDA_MMVQ_WIDE_MULTI`, Standard an, sobald
  `GGML_CUDA_MMVQ_WIDE` gesetzt ist). Die Gewichte werden einmal gelesen und mit allen Spalten verrechnet; Ganzzahl-Dot-Products sind exakt wie im Standardkernel. MoE-Experten (`ids`) bleiben
  beim bisherigen Pfad (jedes Token wählt eigene Experten, kaum gemeinsame Gewichte). Korrektheit: `test-backend-ops` MUL_MAT q4_K 68 / q6_K 45 Fälle (n = 1..8) OK, 0 FAIL.
  Messung `llama-batched-bench` (qwen3.5:9b dicht, 1 M10-Chip, ub 256, Graphs an), aggregiertes Decode tok/s, B = 1/2/3/4:
  Standard 5,50 / 7,59 / 9,50 / 9,76; wide Einzelspalte 7,57 / 7,60 / 9,44 / 9,72; wide + Mehrspalte **7,57 / 10,08 / 11,52 / 11,45** (+33 % bei B=2, +22 % bei B=3, +17 % bei B=4 gegenüber nur Einzelspalte).
  Der Gewinn ist begrenzt: auf Maxwell ist der Mehrspaltenpfad ALU-gebunden (der `dp4a`-Ersatz besteht aus 4 VMAD mit ¼ FMA-Rate; Kernelzeit 277 µs bei 1 Spalte, ~960 µs bei 4 Spalten).
  Eine exakte FP32-FMA-Variante (Nibbles/int8 über die 2^23-Magiczahl, bit-identisch) brachte keinen Gewinn und ist per `MMVQ_WIDE_FP32_MULTI` (Standard 0) abgeschaltet; ein Shared-Memory-Padding
  gegen Bankkonflikte brachte ~5 %. Aggregierter Durchsatz für 4 parallele Sequenzen ist damit ~11,5 statt ~9,8 tok/s; die frühere Schätzung „größter Hebel“ war zu optimistisch.
* **Takte**: M10 laufen unter Last mit 1176 MHz / 2600 MHz Speicher (Maximum), Leerlauf 135/405 MHz; kein Throttling (Power 20 W von 53 W). N02-M60 0–3 haben Application Clocks 1177 MHz.
* **Pipeline-Parallelität im Prefill**: kein Effekt (ub 64: 28,3 gegen 28,7 tok/s; ub 256: 48,2 gegen 48,5). Die Ubatch-Größe wirkt dagegen stark (64 → 256: +70 %). qwen4 läuft im Ollama-Runner wegen
  der CPU-Tensor-Overrides ohnehin ohne Pipeline.
* Aus den Strata-Bewertungen (AUDIT-AND-RESEARCH): Experten-Streaming/-Tiering und Tensor-Split scheitern am PCIe-Gen1-x1-Anschluss (0,2 GB/s); nicht erneut untersucht.

## Offen

* Ausgerolltes Image (0.40.21) hat Patch 013 offenbar nicht (Profil: eine Zeile je Block); Patch 022 braucht ein Image-Build (BONSAI=ON-Serie 001–022).
* qwen4 im echten Ollama-Runner und M60 end-to-end im Pool nachmessen; auf N02 nicht ohne Freigabe (Produktion).
* Weitere Hebel: GDN-Kernel (~6 %), DtoH-Hops (~5 %), Prefill-GEMM (sgemm_32x32 mit kleinen Kacheln).

## Mehrere GPUs parallel bei einem Modell: Pipeline über Mikro-Batches (2026-12-06, qwen3.5:9b, 4x M10, Layer-Split, Graphs, wide + Mehrspalte)

`llama-batched-bench`, aggregiertes Decode (S_TG tok/s). Pipeline-Parallelität ist im Baum bei Mehr-GPU-Layer-Split ohne Tensor-Overrides standardmäßig an (`llama-context.cpp:575`).

| Ubatch (-ub) | B=1 | B=4 | B=8 |
|---:|---:|---:|---:|
| 256 (ein Graph je Schritt) | 6,64 | 10,26 | 8,96 |
| 4 | 6,65 | 10,29 | 9,34 |
| 2 (4 Mikro-Batches bei B=8 = 1 je Chip) | 6,00 | 10,22 | **12,48** |

Ein echter Überlappungsgewinn tritt nur auf, wenn die Zahl der Mikro-Batches die Chipzahl erreicht (+40 % bei B=8), nicht bei B<=4; ideal wären bis zu 4x. Der Ubatch gilt in Ollama aber auch für den
Prefill (LLAMA_ARG_UBATCH=512), und Ollama fährt NUM_PARALLEL=1: ohne eine Änderung in `llama_decode` (reine Decode-Batches in n_devices Mikro-Batches teilen) nutzbar nicht. Nicht umgesetzt.

## qwen4 Tiefen-Abhängigkeit im Decode (2026-12-06) und Patch 023 (QSA-Gather)

Ursache: qwen4exp wählt per QSA-Indexer nur ~2051 von n_kv Zellen (Top-k 2048, Kompression 4), setzt das aber als dichte -inf-Maske um. Bei quantisiertem KV nimmt Flash-Attention im Decode den
Vec-Kernel, der die gesamte Maske durchläuft (Kosten wachsen mit dem Kontext); nur der Sparse-MMA-Kernel (Turing+, f16-K/V, GQA > 4, DKQ 256) liest nur die gewählten Zellen.

* RTX (N04 :11434, 3 RTX), Konfiguration: `q4_0`-KV 524288 Kontext: 52-58 tok/s kurz, 22 tok/s bei 79k Tiefe, Prefill 326-355 tok/s.
  `f16`-KV 262144 Kontext: 65 tok/s kurz, **41 tok/s bei 136k Tiefe**, Prefill 575 tok/s (Sparse-MMA-Kernel aktiv), alle Nicht-PLE-Experten im VRAM.
* `:11435` (2x RTX 2060 + GTX 1060): 1M Kontext `q4_0` hielt Experten auf der CPU; `f16` bei 262144 verdrängt 1,2 GiB Experten auf die CPU (3,7 tok/s), bei 196608 passt alles: 31 tok/s kurz.
* Patch 023 (`LLAMA_QSA_GATHER=1`, opt-in): im Decode (n_tokens = 1, FA an) werden die ausgewählten Zellen (Pool-Picks + Tail, tote Slots maskiert, auf Vielfaches von 256 aufgefüllt) per
  `get_rows` aus dem KV-Cache geholt und die Attention läuft nur darüber. Gleiche Zellen, gleiche Softmax, nur andere Summationsreihenfolge.
  4x M10, qwen4, Decode bei Tiefe 4096 (llama-bench, Graphs): 6,13 -> 7,80 tok/s (+27 %); nvprof: Attention pro Schicht 2107 us (dichter Vec-Kernel) -> ~540 us (Tile + get_rows + cast), unabhängig von der Tiefe.
  Greedy-Vergleich bei ~4,5k Tokens Kontext: beide Läufe beantworten die Frage richtig (126 Abschnitte); der Wortlaut weicht ab (Summationsreihenfolge).
* Korrektur: die großen DtoH-Kopien (2 MiB je Chip, ~10 ms auf dem x1-Link, 33-39 % des nvprof-Fensters) sind ein Artefakt von `llama-bench -d` (Zustand sichern/wiederherstellen), kein Decode-Anteil.
  Echte Hops je Token: 3x 32 KiB (~0,16 ms) plus Logits 1 MiB (~4,6 ms). Kernel je Token (Gather an): wide Q4_K ~30 ms, wide Q6_K ~17 ms, Ausgabeschicht (generisch Q6_K, 248k Zeilen) ~11 ms,
  Rest (get_rows, GDN, cpy, Norm) ~20 ms; gemessen 128 ms/Token bei 7,8 tok/s, ideal bei 66 GB/s und 2,3 GB/Token ~35 ms.
