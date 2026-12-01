# Aufgabe G: Vorstudie Experten-Tiering (VRAM/RAM/Disk) fuer MoE-Modelle

Stand 2026-12-02. Eigene Implementierung, kein Code aus GPL-Projekten gelesen oder verwendet. Nichts gepusht, `~/bonsai-port/repo` und `/opt/deployment/ollama/fork/repo` unberuehrt.

## 1. Kurzfazit

* **Skew ist deutlich, aber nicht extrem.** qwen3.6:35b (40 MoE-Layer, 256 Experten, 8 aktiv): im Decode machen die haeufigsten 10 % der Experten je Layer 60-76 % aller Zugriffe aus, die Top-25 % 84-93 %. Entropie 5,4-6,2 bit (Maximum 8). Die Streuung zwischen Layern ist gross (Top-25 %: 56-99 %).
* **Temporale Lokalitaet ist stark:** im Mittel 44-52 % der 8 Experten eines Tokens waren schon beim vorigen Token aktiv (Zufall: 3 %). Deshalb schlagen LRU/SLRU ein *fremd* profiliertes statisches Top-N klar, und sie liegen mindestens auf dem Niveau eines Profils aus derselben Klasse.
* **Statisches Profil ist klassenspezifisch:** bei 50 % Cache 94-96 % Treffer mit eigenem Profil (ehrlich: erste Haelfte -> zweite Haelfte), aber nur 56-80 % bei Profil einer *anderen* Klasse, 65-90 % mit gepooltem Profil der drei anderen. Deutscher Fliesstext ist am schlechtesten transferierbar.
* **Prefill taugt nicht fuer Caching:** ein 512er-Batch beruehrt 77-80 % aller Experten je Layer (92 % bei 2048 Tokens, aus Fenstern des 4k-Prompts), ein Cache spart dort wenig; Prefill muss die Experten praktisch komplett streamen.
* **Der Engpass ist der Link, nicht die Trefferquote.** Gemessen: Host->GPU **0,194 GB/s** (pinned wie pageable) auf N02 (M60-Chip von `ollama-m60-gpu8`) und auf N04 (M10-Chip), beide hinter einem x1-Gen1-Uplink (2,5 GT/s, Breite x1). Ein 35B-Experte (1,9 MB) kostet 9,8 ms, ein 125B-Experte (3,28 MB) 16,9 ms pro Miss.
* **Empfehlung:** Tiering durch *Kopieren* von Experten ueber diese Links lohnt sich nicht (125B: hoechstens ~1-2,5 tok/s, 35B: schlechter als alles im VRAM). Lohnend ist nur eine Variante, die kalte Experten **auf der CPU ausfuehrt** statt sie zu kopieren, mit einem VRAM-Hot-Set (statisches Profil plus SLRU). Das ist nur fuer 125B auf **N04** sinnvoll (N02 grenzwertig, N11 unmoeglich). Details, Rechnung und offene Punkte in Abschnitt 6.

## 2. Methodik

* **Tracer:** Worktree `~/bonsai-port/wt-trace` (Branch `wt/trace`, Basis 4167e9bad), Patch in `trace-experts.patch` (nur `ggml/src/ggml-cuda/ggml-cuda.cu`, ca. 40 Zeilen). Ist `GGML_TRACE_EXPERTS=<Datei>` gesetzt, liest die CUDA-Backend-Schleife vor jedem MUL_MAT_ID-Knoten (vor der Fusion) das `ids`-Tensor (I32 [n_used, n_tokens]) per `cudaMemcpy2D` zurueck (davor `cudaDeviceSynchronize`) und haengt pro `ids`-Tensor einen Record an (u16 Layer aus dem Knotennamen, u16 n_used, u32 n_tokens, dann u16-Expert-IDs). CUDA-Graphs sind bei gesetzter Variable aus. Ohne die Variable aendert sich nichts (ein gecachter getenv-Test).
* **Build:** `dev-build-trace.sh` (Kopie von `/tmp/claude-1000/dev-build3.sh`, CUDA 12.0.1, sm_50/52/75/86), inkrementell aus dem Build von `devbuild`, Ziel `llama-completion`.
* **Laeufe:** N04, nur die vier M10-Chips von `ollama-m10` (die angegebenen UUIDs), vorher `keep_alive 0` auf `:11436`; Container `nvidia/cuda:12.0.1-runtime` mit `--gpus device=<4 UUIDs>`; `llama-completion -ngl 99 -c 8192 --temp 0 --top-k 1` (greedy), Blob `sha256-d372de8e...`. RTX-/M60-Chips wurden nicht verwendet. Danach wurde `qwen3.6:35b` in `ollama-m10` wieder geladen (`keep_alive 24h`); alle Container `healthy`, VRAM-Belegung der M10-Chips wie vorher.
* **Prompt-Klassen** (`prompts/`, ChatML ohne Thinking): `code` (Python-LRU-Cache mit TTL), `german` (Aufsatz Eisenbahn im Ruhrgebiet), `toolcall` (Agentenverlauf mit Tool-Schema, 4 Tool-Aufrufen/-Ergebnissen, Antwort als JSON-Objekt begonnen: `{"final": "` vorgegeben, da das Modell sonst nach 32 Tokens mit einem weiteren Tool-Call endete), `longctx` (300 Zeilen `ggml-cuda.cu`, 4122 Prompt-Tokens, Zusammenfassung).
* **Umfang:** code 70 Prefill + 399 Decode-Schritte, german 73 + 399, toolcall 1127 + 449, longctx 4122 + 317 (Modell beendete mit EOS). Prefill laeuft in ubatch 512; im letzten Layer wird im Prefill nur die Ausgabezeile ausgewertet (Output-Pruning), die Auswertung beruecksichtigt das.
* **Auswertung:** `analyze.py` (numpy), `make_tables.py`, `costmodel.py`; Rohdaten `raw/*.bin`, Ergebnisse `results.json`. Reproduktion: `python3 analyze.py raw --nprompt code=70,german=73,toolcall=1127,longctx=4122 --out results.json; python3 make_tables.py; python3 costmodel.py`.
* **Cache-Modelle:** Statisch = Top-N je Layer nach Zugriffszahl des Profils. "Selbe Klasse" ist ehrlich als Halbierung (Profil aus der ersten, Test auf der zweiten Haelfte), "in-sample" ist die Obergrenze. LRU/SLRU in Decode-Reihenfolge, Schichten zyklisch, jeweils (a) ein Cache je Layer mit N = Anteil x 256, (b) ein globaler Pool ueber alle (Layer, Experte)-Paare mit gleicher Gesamtgroesse. SLRU: 80 % Protected, 20 % Probation, Treffer in Probation promoviert, Ueberlauf von Protected faellt nach Probation. Zahlen "gesamt / 2. Haelfte": die zweite Haelfte ist warm, die erste enthaelt den Kaltstart.

**Grenzen der Daten (wichtig):** Je Klasse nur ca. 320-450 Decode-Tokens (je Layer ~3000 Zugriffe auf 256 Experten); In-sample-Werte sind optimistisch, Transferwerte rauschen. Ein Trace pro Klasse, keine Wiederholungen mit anderen Prompts. LRU/SLRU-Obergrenze bei grossen Caches (94,5-95,9 % gesamt, 97,5-98,5 % warm) ist reine Kaltstart-/Compulsory-Miss-Grenze der kurzen Laeufe und sinkt bei laengerer Generierung.

## 3. Ergebnisse Trefferquoten und Skew (alle Zahlen in Prozent der Expertenzugriffe)

### T1 Skew (Decode, Mittel ueber 40 Layer; Entropie max = 8 bit)

| Klasse | Prefill-Tok | Decode-Tok | Entropie bit | Top-10 % Experten | Top-25 % | Top-50 % | Layer-Spanne Top-25 % | Overlap mit Vor-Token | unique Experten / 16 Tok |
|---|---|---|---|---|---|---|---|---|---|
| code | 70 | 399 | 6.21 | 60.5 % | 83.5 % | 97.0 % | 55.8-94.7 % | 44.0 % | 18.6 % |
| german | 73 | 399 | 5.41 | 76.0 % | 92.8 % | 98.7 % | 58.1-99.1 % | 52.1 % | 15.6 % |
| toolcall | 1127 | 449 | 5.77 | 68.6 % | 89.7 % | 98.4 % | 59.4-98.2 % | 47.8 % | 17.1 % |
| longctx | 4122 | 317 | 5.77 | 69.1 % | 89.8 % | 98.5 % | 60.7-99.0 % | 45.0 % | 18.1 % |

### T2 Prefill (Zugriffsverteilung und Abdeckung)

| Klasse | Entropie bit | Top-10 % | Top-25 % | ungenutzte Experten (Mittel/Layer) | Abdeckung je Batch (Tokens: Anteil aller Experten) |
|---|---|---|---|---|---|
| code | 5.59 | 71.9 % | 92.3 % | 159 | 70: 38.7 % |
| german | 5.65 | 70.3 % | 91.7 % | 156 | 73: 39.8 % |
| toolcall | 6.67 | 50.5 % | 75.2 % | 41 | 103: 44.4 %, 512: 76.7 % |
| longctx | 6.67 | 53.9 % | 75.7 % | 18 | 26: 22.5 %, 512: 80.1 % |

Abdeckung nach Fenstergroesse (Prefill der langen Prompts, zusammenhaengende Fenster):

| Klasse | 16 | 32 | 64 | 128 | 256 | 512 | 1024 Tokens |
|---|---|---|---|---|---|---|---|
| toolcall | 20.6 % | 30.6 % | 41.8 % | 54.5 % | 65.0 % | 76.7 % | 85.1 % |
| longctx | 21.7 % | 32.1 % | 44.4 % | 57.5 % | 69.9 % | 80.1 % | 87.2 % |

### T3 Statischer Top-N-Cache je Schicht, Decode-Trefferquote % (Zeile = Ziel-Klasse, Profil-Quelle in der Spalte "Profil")

| Ziel | Profil | 10 % | 20 % | 30 % | 40 % | 50 % | 70 % | 90 % |
|---|---|---|---|---|---|---|---|---|
| code | selbe Klasse (Profil 1. Haelfte, Test 2. Haelfte) | 49.5 | 65.0 | 77.2 | 84.4 | 89.0 | 94.0 | 98.4 |
| code | selbe Klasse, in-sample (Obergrenze) | 60.5 | 77.6 | 87.9 | 93.6 | 97.0 | 99.5 | 100.0 |
| code | Transfer von german | 20.6 | 30.5 | 39.7 | 47.8 | 56.3 | 71.8 | 91.1 |
| code | Transfer von toolcall | 35.0 | 48.4 | 61.1 | 70.0 | 77.1 | 87.6 | 96.1 |
| code | Transfer von longctx | 39.1 | 54.7 | 65.5 | 73.6 | 79.8 | 88.6 | 96.2 |
| code | Transfer, gepoolt aus den 3 anderen | 33.6 | 47.5 | 59.8 | 70.4 | 78.7 | 90.5 | 97.0 |
| german | selbe Klasse (Profil 1. Haelfte, Test 2. Haelfte) | 72.8 | 86.5 | 92.4 | 94.8 | 96.4 | 98.2 | 99.3 |
| german | selbe Klasse, in-sample (Obergrenze) | 76.0 | 89.4 | 95.0 | 97.4 | 98.7 | 99.7 | 100.0 |
| german | Transfer von code | 25.7 | 36.4 | 46.0 | 52.6 | 58.5 | 71.8 | 89.0 |
| german | Transfer von toolcall | 35.9 | 49.1 | 58.1 | 65.2 | 71.6 | 82.8 | 93.1 |
| german | Transfer von longctx | 33.0 | 44.2 | 52.2 | 59.4 | 66.7 | 77.7 | 92.2 |
| german | Transfer, gepoolt aus den 3 anderen | 31.5 | 44.9 | 52.7 | 59.1 | 65.2 | 76.0 | 89.4 |
| toolcall | selbe Klasse (Profil 1. Haelfte, Test 2. Haelfte) | 62.5 | 79.0 | 87.2 | 91.7 | 94.2 | 96.8 | 98.9 |
| toolcall | selbe Klasse, in-sample (Obergrenze) | 68.6 | 85.0 | 92.9 | 96.5 | 98.4 | 99.7 | 100.0 |
| toolcall | Transfer von code | 40.3 | 56.0 | 69.6 | 77.5 | 83.9 | 92.0 | 97.7 |
| toolcall | Transfer von german | 33.7 | 47.7 | 57.7 | 63.7 | 69.4 | 80.4 | 94.3 |
| toolcall | Transfer von longctx | 50.3 | 65.8 | 76.5 | 84.4 | 88.9 | 94.2 | 98.0 |
| toolcall | Transfer, gepoolt aus den 3 anderen | 46.1 | 64.1 | 75.2 | 83.1 | 88.6 | 95.0 | 98.6 |
| longctx | selbe Klasse (Profil 1. Haelfte, Test 2. Haelfte) | 64.5 | 80.2 | 88.5 | 92.9 | 95.0 | 97.4 | 99.2 |
| longctx | selbe Klasse, in-sample (Obergrenze) | 69.1 | 85.2 | 93.0 | 96.7 | 98.5 | 99.8 | 100.0 |
| longctx | Transfer von code | 45.6 | 61.1 | 73.2 | 81.2 | 86.7 | 93.3 | 98.3 |
| longctx | Transfer von german | 31.1 | 44.8 | 53.2 | 59.7 | 66.4 | 78.7 | 93.9 |
| longctx | Transfer von toolcall | 50.1 | 67.2 | 78.6 | 85.5 | 89.8 | 94.6 | 98.2 |
| longctx | Transfer, gepoolt aus den 3 anderen | 47.7 | 65.6 | 77.4 | 84.7 | 90.0 | 96.3 | 99.3 |
| (alle) | Zufall (Referenz) | 10.0 | 20.0 | 30.0 | 40.0 | 50.0 | 70.0 | 90.0 |

Globaler statischer Pool (Top-N ueber alle (Layer,Experte)-Paare, Profil = andere Klasse), Mittel ueber die 3 Transfer-Quellen:

| Ziel | 10 % | 20 % | 30 % | 40 % | 50 % | 70 % | 90 % |
|---|---|---|---|---|---|---|---|
| code | 31.6 | 45.0 | 55.4 | 64.2 | 71.7 | 84.7 | 96.5 |
| german | 31.4 | 43.9 | 53.2 | 60.1 | 66.1 | 77.9 | 95.4 |
| toolcall | 41.6 | 57.4 | 68.6 | 76.1 | 81.4 | 90.6 | 98.3 |
| longctx | 42.8 | 58.3 | 68.8 | 76.2 | 81.4 | 90.4 | 98.0 |

### T4 LRU / SLRU, Decode, Trefferquote % (gesamt / 2. Haelfte des Laufs = warm); Kaltstart, Cache am Anfang leer

| Klasse | Strategie | 10 % | 20 % | 30 % | 40 % | 50 % | 70 % | 90 % |
|---|---|---|---|---|---|---|---|---|
| code | LRU, Cache je Layer | 64.9 / 62.6 | 77.4 / 75.3 | 85.1 / 84.2 | 89.6 / 90.0 | 92.3 / 93.9 | 94.2 / 96.7 | 94.6 / 97.5 |
| code | LRU, ein globaler Pool | 64.6 / 62.2 | 77.9 / 76.2 | 86.3 / 85.2 | 90.9 / 91.1 | 93.7 / 95.6 | 94.7 / 97.5 | 94.7 / 97.5 |
| code | SLRU 80/20, je Layer | 63.2 / 60.6 | 78.6 / 76.7 | 86.0 / 85.3 | 90.3 / 90.9 | 92.5 / 94.2 | 94.3 / 96.8 | 94.6 / 97.5 |
| code | SLRU 80/20, globaler Pool | 61.8 / 58.4 | 79.2 / 77.3 | 87.0 / 86.3 | 91.6 / 92.2 | 93.9 / 95.9 | 94.7 / 97.5 | 94.7 / 97.5 |
| german | LRU, Cache je Layer | 73.9 / 73.8 | 85.4 / 85.7 | 90.7 / 91.7 | 93.3 / 95.1 | 94.4 / 96.6 | 95.6 / 98.0 | 95.9 / 98.5 |
| german | LRU, ein globaler Pool | 73.9 / 73.6 | 86.7 / 87.2 | 93.2 / 94.1 | 95.2 / 97.0 | 95.9 / 98.5 | 95.9 / 98.5 | 95.9 / 98.5 |
| german | SLRU 80/20, je Layer | 75.2 / 74.6 | 86.9 / 87.4 | 91.7 / 93.0 | 93.7 / 95.6 | 94.6 / 96.8 | 95.7 / 98.1 | 95.9 / 98.5 |
| german | SLRU 80/20, globaler Pool | 75.4 / 74.7 | 88.0 / 88.7 | 93.6 / 94.7 | 95.5 / 97.5 | 95.9 / 98.5 | 95.9 / 98.5 | 95.9 / 98.5 |
| toolcall | LRU, Cache je Layer | 69.0 / 70.1 | 82.6 / 83.9 | 89.6 / 91.0 | 92.8 / 94.5 | 94.3 / 96.4 | 95.4 / 97.8 | 95.7 / 98.2 |
| toolcall | LRU, ein globaler Pool | 68.9 / 69.9 | 83.7 / 85.1 | 91.2 / 92.5 | 94.4 / 96.1 | 95.5 / 97.8 | 95.7 / 98.2 | 95.7 / 98.2 |
| toolcall | SLRU 80/20, je Layer | 69.7 / 70.7 | 84.2 / 85.4 | 90.4 / 91.8 | 93.2 / 94.9 | 94.5 / 96.7 | 95.5 / 97.9 | 95.7 / 98.2 |
| toolcall | SLRU 80/20, globaler Pool | 69.4 / 69.5 | 85.3 / 86.5 | 92.0 / 93.4 | 94.6 / 96.4 | 95.5 / 97.8 | 95.7 / 98.2 | 95.7 / 98.2 |
| longctx | LRU, Cache je Layer | 65.9 / 63.9 | 80.2 / 79.4 | 88.1 / 89.1 | 91.5 / 93.9 | 93.1 / 96.1 | 94.2 / 97.7 | 94.5 / 98.1 |
| longctx | LRU, ein globaler Pool | 65.2 / 62.9 | 81.0 / 79.9 | 89.4 / 90.2 | 93.2 / 95.7 | 94.3 / 97.8 | 94.5 / 98.1 | 94.5 / 98.1 |
| longctx | SLRU 80/20, je Layer | 68.0 / 66.9 | 82.6 / 82.5 | 89.0 / 90.4 | 91.9 / 94.3 | 93.3 / 96.3 | 94.2 / 97.7 | 94.5 / 98.1 |
| longctx | SLRU 80/20, globaler Pool | 68.4 / 66.8 | 83.4 / 83.1 | 90.3 / 91.7 | 93.4 / 96.0 | 94.4 / 97.8 | 94.5 / 98.1 | 94.5 / 98.1 |

### T5 Prefill: Experten pro 512er-Batch und Layer, die ein statischer Cache (gepoolt-fremdes Profil) NICHT enthaelt

| Klasse | unique/Batch/Layer | zu holen @10 % | zu holen @20 % | zu holen @30 % | zu holen @40 % | zu holen @50 % | zu holen @70 % | zu holen @90 % |
|---|---|---|---|---|---|---|---|---|
| toolcall | 196 | 175 | 153 | 131 | 110 | 88 | 48 | 14 |
| longctx | 205 | 182 | 160 | 136 | 115 | 92 | 51 | 15 |


## 4. Miss-Kosten und Bandbreite (gemessen)

Eigenes Testprogramm `bw.cu` (cudaMemcpy, 256 MB, 5 Wiederholungen; zusaetzlich 1-25 MB-Stuecke).

| Host / Chip | Topologie | H2D pinned | H2D pageable | D2H pinned | Expert-grosse Stuecke (1-25 MB) |
|---|---|---|---|---|---|
| N02, M60 (UUID GPU-70be59a8..., GPU 8, `ollama-m60-gpu8`, Bus 18:00.0) | PIX zum Schwester-Chip, sonst PXB; Chip Gen3 x16 (LnkCap 8 GT/s x16), der Uplink 16:00.0 des Boards ist **2,5 GT/s x1** | **0,194 GB/s** | 0,194 | 0,215 | konstant 0,194 GB/s (1 MB: 5,4 ms) |
| N04, M10 (UUID GPU-f668b685..., Bus 13:00.0) | alle 4 M10 einer Karte hinter einem Switch (Gen3 x8 am Chip), Uplink 06:0a.0 **2,5 GT/s x1** | **0,194 GB/s** | 0,195 | 0,209 | konstant 0,194 GB/s |

Der Uplink (x1 Gen1) ist der Flaschenhals, nicht der Chip; mehrere Chips hinter demselben Switch teilen sich ihn. Chip-Link-Status im Leerlauf zeigt per nvidia-smi 'Gen1' (Absenkung), unter Last Gen3, aendert am Ergebnis nichts. Das deckt sich mit der frueheren N04-Messung (~0,2 GB/s).

Weitere Messwerte: N04 Host-RAM-Lesebandbreite (EPYC 3151, 4 Kerne): 15 GB/s (1 Thread), 25,7 (2), 31,3 GB/s (4); Disk (SATA-SSDs, Direct-Read 4 MB): 532 MB/s. Beides liegt ueber dem Link; ein Disk-Tier kostet beim Kopieren also kaum mehr als ein RAM-Tier (solange nicht zufaellig gelesen wird), zwischen RAM und Disk entscheidet nicht die Hardware, sondern der Page-Cache. N04 hat 125 GB RAM, N02 125 GB.

Expertengroessen (alle drei Matrizen gate/up/down, aus den GGUF-Headern, `gguf_experts.py`):

| Modell | Layer | Experten (aktiv) | Bytes je Experte | Experten gesamt | uebriges (Attention, Shared-Experte, Embedding) |
|---|---|---|---|---|---|
| qwen3.6:35b Q4_K_M | 40 (+1 MTP-Layer, ungenutzt) | 256 (8) | 1,77-2,04 MB (Mittel 1,905 MB, Down teils Q6_K) | 20,0 GB | ~1,7 GB |
| qwen3.8-flash-next:125b-a6b Q4_K_M | 48 | 512 (10) | 2,97-3,58 MB (Mittel 3,277 MB) | 80,5 GB | **~38,6 GB** |

Zeit je Token = t0 + Misses x Bytes / Bandbreite mit Misses = k x L x (1 - Trefferquote), im unguenstigen, seriellen Fall (die Routing-Entscheidung eines Layers ist erst nach dem vorigen Layer bekannt, daher kein Prefetch; die Links anderer Chips liegen brach). t0 = Decode-Zeit mit allem im VRAM: 35B gemessen 140 ms/Token (7,1 tok/s, code-Lauf auf 4x M10); 125B **Annahme** 250 ms (nicht gemessen, a6b statt a3b).



## 5. Miss-Kosten bei gemessener Trefferquote (Tok/s)

Mittelwerte ueber die vier Klassen (Decode), danach Tabellen fuer 35B (4x M10) und 125B (Extrapolation). Spalte "Copy": Experte wird ueber den 0,194-GB/s-Link kopiert; Spalte "CPU-Exec": kalter Experte wird auf der Host-CPU ausgefuehrt (Annahme 10 GB/s, nicht gemessen).

#### Mittlere Trefferquote ueber die 4 Klassen (Decode)

| Strategie | 10 % | 20 % | 30 % | 40 % | 50 % | 70 % | 90 % |
|---|---|---|---|---|---|---|---|
| static self (profile = first half of same class) | 62.3 | 77.7 | 86.3 | 90.9 | 93.6 | 96.6 | 99.0 |
| static transfer (profile = pooled other 3 classes) | 39.7 | 55.5 | 66.3 | 74.3 | 80.6 | 89.4 | 96.1 |
| LRU per layer (2nd half of trace) | 67.6 | 81.1 | 89.0 | 93.4 | 95.7 | 97.6 | 98.1 |
| SLRU global (2nd half of trace) | 67.3 | 83.9 | 91.5 | 95.5 | 97.5 | 98.1 | 98.1 |

Expertengroesse 35B (Layer 0-39 Mittel): 1.905 MB; 125B: 3.277 MB

#### 35B (qwen3.6, Q4_K_M) auf 4x M10, hypothetisches Tiering
(L=40, k=8, Experte 1.90 MB, Misses/Token = k*L*(1-h); Host-GPU 0.194 GB/s; t0 = 140 ms)

| Cache-Anteil | Strategie | Trefferquote | Misses/Token | MB/Token | Copy: s/Token | tok/s (t0+Copy) | CPU-Exec: ms/Token | tok/s (t0+CPU) |
|---|---|---|---|---|---|---|---|---|
| 30 % | static transfer | 66.3 % | 107.9 | 206 | 1.06 | 0.83 | 21 | 6.2 |
| 30 % | LRU per layer | 89.0 % | 35.2 | 67 | 0.35 | 2.06 | 7 | 6.8 |
| 30 % | SLRU global | 91.5 % | 27.1 | 52 | 0.27 | 2.46 | 5 | 6.9 |
| 50 % | static transfer | 80.6 % | 62.0 | 118 | 0.61 | 1.34 | 12 | 6.6 |
| 50 % | LRU per layer | 95.7 % | 13.6 | 26 | 0.13 | 3.65 | 3 | 7.0 |
| 50 % | SLRU global | 97.5 % | 8.0 | 15 | 0.08 | 4.58 | 2 | 7.1 |
| 70 % | static transfer | 89.4 % | 33.8 | 64 | 0.33 | 2.12 | 6 | 6.8 |
| 70 % | LRU per layer | 97.6 % | 7.8 | 15 | 0.08 | 4.61 | 1 | 7.1 |
| 70 % | SLRU global | 98.1 % | 6.2 | 12 | 0.06 | 4.98 | 1 | 7.1 |
| 90 % | static transfer | 96.1 % | 12.5 | 24 | 0.12 | 3.80 | 2 | 7.0 |
| 90 % | LRU per layer | 98.1 % | 6.2 | 12 | 0.06 | 4.97 | 1 | 7.1 |
| 90 % | SLRU global | 98.1 % | 6.2 | 12 | 0.06 | 4.98 | 1 | 7.1 |

#### 125B (qwen3.8-flash-next 125b-a6b, Q4_K_M), Extrapolation der 35B-Kurven
(L=48, k=10, Experte 3.28 MB, Misses/Token = k*L*(1-h); Host-GPU 0.194 GB/s; t0 = 250 ms)

| Cache-Anteil | Strategie | Trefferquote | Misses/Token | MB/Token | Copy: s/Token | tok/s (t0+Copy) | CPU-Exec: ms/Token | tok/s (t0+CPU) |
|---|---|---|---|---|---|---|---|---|
| 50 % | static transfer | 80.6 % | 93.0 | 305 | 1.57 | 0.55 | 30 | 3.6 |
| 50 % | LRU per layer | 95.7 % | 20.4 | 67 | 0.35 | 1.68 | 7 | 3.9 |
| 50 % | SLRU global | 97.5 % | 12.0 | 39 | 0.20 | 2.21 | 4 | 3.9 |
| 70 % | static transfer | 89.4 % | 50.7 | 166 | 0.86 | 0.90 | 17 | 3.8 |
| 70 % | LRU per layer | 97.6 % | 11.7 | 38 | 0.20 | 2.23 | 4 | 3.9 |
| 70 % | SLRU global | 98.1 % | 9.3 | 30 | 0.16 | 2.46 | 3 | 4.0 |
| 90 % | static transfer | 96.1 % | 18.8 | 62 | 0.32 | 1.76 | 6 | 3.9 |
| 90 % | LRU per layer | 98.1 % | 9.3 | 31 | 0.16 | 2.45 | 3 | 4.0 |
| 90 % | SLRU global | 98.1 % | 9.3 | 30 | 0.16 | 2.46 | 3 | 4.0 |

#### Prefill (512er Batches, Fetch-Modell)

toolcall: unique Experten/Batch/Layer = 196 von 256
| Cache-Anteil | zu holen/Batch/Layer | MB/Batch (40 Layer) | s/Batch | ms/Token |
|---|---|---|---|---|
| 10 % | 175 | 13307 | 68.6 | 134 |
| 20 % | 153 | 11641 | 60.0 | 117 |
| 30 % | 131 | 9944 | 51.3 | 100 |
| 40 % | 110 | 8349 | 43.0 | 84 |
| 50 % | 88 | 6697 | 34.5 | 67 |
| 70 % | 48 | 3646 | 18.8 | 37 |
| 90 % | 14 | 1101 | 5.7 | 11 |
longctx: unique Experten/Batch/Layer = 205 von 256
| Cache-Anteil | zu holen/Batch/Layer | MB/Batch (40 Layer) | s/Batch | ms/Token |
|---|---|---|---|---|
| 10 % | 182 | 13884 | 71.6 | 140 |
| 20 % | 160 | 12154 | 62.7 | 122 |
| 30 % | 136 | 10388 | 53.5 | 105 |
| 40 % | 115 | 8728 | 45.0 | 88 |
| 50 % | 92 | 7043 | 36.3 | 71 |
| 70 % | 51 | 3877 | 20.0 | 39 |
| 90 % | 15 | 1181 | 6.1 | 12 |


## 6. Empfehlung: lohnt sich Tiering fuer 125B?

**Rechnung 125B (Kopier-Variante):** 48 Layer x 10 Experten = 480 Expertenzugriffe je Token, 3,28 MB je Miss, 0,194 GB/s. Alles-Miss waere 8,1 s/Token. Mit den auf 125B uebertragenen Kurven (siehe Tabelle in 5): bei 70-90 % VRAM-Anteil und 98 % Treffern ca. 9 Misses = 30 MB = 0,16 s/Token -> mit t0 ca. **2,5 tok/s**; mit gepooltem statischem Profil (89-96 %) 0,3-0,9 s/Token -> **0,9-1,8 tok/s**; bei 50 % VRAM-Anteil 0,55-2,2 tok/s. Zum Vergleich: ohne jedes Tiering (Modell passt nicht) gibt es keinen Wert.

**Rechnung 125B (CPU-Ausfuehrung kalter Experten, Annahme 10 GB/s effektiv bei Dequant-Matvec; RAM-Bandbreite gemessen 31 GB/s):** 9-50 Misses x 3,28 MB / 10 GB/s = 3-17 ms/Token, also t0-dominiert: **~3,6-4,0 tok/s**, praktisch unabhaengig von der Strategie (selbst bei 50 % Anteil und statischem Fremdprofil 3,6 tok/s). Der Grund: fuer einen Experten werden bei CPU-Ausfuehrung nur 2560 Aktivierungswerte uebertragen (~10 KB) statt 3,3 MB Gewichte, der Weg ueber den x1-Link entfaellt (Faktor ~300 weniger Verkehr). Das ist **nicht gemessen** (CPU-Matvec fuer Q4_K/Q6_K auf EPYC 3151 mit AVX2 muss ein Mikrobenchmark klaeren; selbst bei 3 GB/s effektiv blieben es < 100 ms/Token bei 50 % Anteil).

**Prefill (35B-Zahlen, Faktor ~2 fuer 125B):** je 512er-Batch ~200 von 256 Experten je Layer noetig, Kopier-Modell bei 70 % Cache 37-39 ms/Token (ein 4k-Prompt ~160 s zusaetzlich), bei 50 % ~70 ms/Token. Ein groesserer ubatch (2048) verteilt das Streamen auf 4x mehr Tokens. Prefill ist also schon fuer sich langsam; CPU-Ausfuehrung hilft dort weniger (compute-bound, viele Token je Experte).

**Wo:**
* **N04** (~114 GiB = 122 GB VRAM nominal): 122 - 38,6 (Nicht-Experten) - ~8 (KV/Compute) - ~10 % Verschnitt ~ 68 GB, also **~85 % der Experten** koennten resident sein. Dort bleibt ein Spill von ~15 %, der mit CPU-Ausfuehrung (oder selbst mit Kopieren bei 98 % Treffern, ~2,5 tok/s) tragfaehig ist. **Hier lohnt sich der Aufwand.**
* **N02** (12x M60, 96 GiB = 103 GB): ~50 GB frei fuer Experten -> **~63 %**. Mit Kopieren 1-2 tok/s, mit CPU-Ausfuehrung ~3,5 tok/s moeglich; grenzwertig, aber machbar. Alle 12 Chips sind aber durch die Endpunkte belegt.
* **N11** (4x M10, 32 GiB = 34 GB): bereits die 38,6 GB Nicht-Experten passen nicht -> **nein**.
* N02/N04 besitzen je 4-Kern-EPYC; die CPU-Ausfuehrung konkurriert mit dem Host-Betrieb (Docker, Ollama-Runner).

**Reihenfolge der Entscheidung:**
1. Nur Kopier-Tiering ueber x1-Gen1 lohnt nicht (< 2,5 tok/s, bei kleineren Anteilen < 1 tok/s, Prefill sehr langsam), ausser der Spill ist winzig (>= 90 % resident, Hit >= 98 %).
2. Tiering mit **CPU-Ausfuehrung der kalten Experten** plus VRAM-Hot-Set ist der vielversprechende Weg; dort ist die Wahl der Cache-Strategie zweitrangig. Statisches Profil (klassenabhaengig, 80-90 % bei 50-70 %) reicht, SLRU bringt bei kleinen Anteilen (20-40 %) +20-28 Prozentpunkte gegenueber gepooltem Fremdprofil und +5-6 gegenueber eigenem Profil, hat aber Verwaltungs-/Kopierkosten, die bei 0,194 GB/s selbst Hot-Set-Updates teuer machen (ein Austausch von 10 % der Experten = 8 GB = 41 s).
3. Vor jeder Implementierung: (a) 125B selbst tracen (512 Experten, k=10 koennen anders skewen, die Extrapolation von 256/8 ist unsicher; die Architektur `qwen4exp` ist in diesem Build moeglicherweise nicht lauffaehig, ungetestet), (b) Mikrobenchmark Q4_K-Matvec auf dem EPYC 3151, (c) N04-VRAM-Budget real messen.

**Nicht gemessen / Annahmen:** t0 fuer 125B (250 ms), CPU-Matvec-Rate (10 GB/s), 125B-Skew (aus 35B extrapoliert), Verschnitt/Reserve im VRAM-Budget, Disk-Tier-Latenz bei Zufallszugriffen. Zuordnung "Schicht aus Knotenname": Layer 0-39 vollstaendig, der ungenutzte MTP-Layer erscheint nicht.
