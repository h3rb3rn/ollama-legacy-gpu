# ARM-Benchmarks auf backstein unter Termux

Gerät: OUKITEL WP55, MediaTek MT6855, AArch64 mit ASIMDDP, 15,3 GiB physischer RAM. CPUs 0–5 bilden den Cluster bis 2,0 GHz, CPUs 6–7 den Cluster bis 2,5 GHz. Die PowerVR BXM-8-256 meldet über Vulkan gemeinsamen Speicher und FP16. Testdatum 19. Dezember 2026.

## Basalt gegen die installierte ggml-CPU-Routine

[rows.cpp](rows.cpp) vergleicht Basalts unveränderte Funktion `mxfp4_neon_down_rows` vom Commit `0a44663b1b26c2965e26979071dd7a7929732d48` mit `ggml_vec_dot_mxfp4_q8_0` aus Termux. Build auf dem Gerät mit Clang, `-std=c++20 -O3 -march=armv8.2-a+dotprod`. SHA-256 der geladenen libggml-cpu.so: `aa8805b4d0b69aa1ce61a40ca79898037f364060300d65ea3ceef7f3664a4569`.

Ein einzelner Thread durfte auf CPUs 6 und 7 laufen. Je Fall kamen identische synthetische MXFP4-Gewichte für 256 Zeilen zu 2048 Spalten und Q8_0-Aktivierungen zum Einsatz. Pro Variante und Messpaar erfolgten zwölf Aufrufe, nach einem Aufwärmpaar neun gewertete Paare in wechselnder Reihenfolge. Die Referenz ruft das ggml-Skalarprodukt für jede Zeile und jedes Token einzeln auf. Alle Float-Ausgaben stimmten bitweise überein. Das Gewichtsfeld umfasste 272 KiB und wurde wiederholt benutzt. Ein vollständiger ggml-Graph kann andere Matrixkernel wählen.

| Aktivierungen | ggml µs | Basalt µs | Median der paarweisen Beschleunigung |
|---:|---:|---:|---:|
| 1 | 80,7 | 32,3 | 2,39× |
| 2 | 145,6 | 44,6 | 3,28× |
| 4 | 293,4 | 71,1 | 4,13× |
| 8 | 587,6 | 133,2 | 4,42× |

[Rohzeiten](rows.csv). Die auf dem Gerät vorgefundenen Modelle liefern keinen MXFP4-MoE-Testfall. Für einen Ende-zu-Ende-Vergleich braucht es einen Dispatch zu diesem Kernel im llama.cpp-Backend, ein passendes Modell und Vergleichsläufe mit identischen Gewichten. Für Stratas Expert-Cache wären zusätzlich Trefferquote, Seitenfehler und Speicherbelegung bei derselben Eingabefolge zu erfassen.

Der Mikrobenchmark lässt sich in einem Termux-Verzeichnis mit dem Basalt-Checkout und rows.cpp reproduzieren. Die Bibliothek muss das verwendete ggml-Skalarprodukt exportieren.

```bash
clang++ -O3 -march=armv8.2-a+dotprod -std=c++20 -Ibasalt/include \
    rows.cpp basalt/src/kernels/cpu/mxfp4_neon.cpp -lggml-cpu -o rows
taskset c0 ./rows
```

## Inferenzlauf mit Gemma 3 270M IT Q4_K_M

Modell-SHA-256 `b1baabd6b729e4041822220d3e648e00d99cac5df86b10dffb77bcccf0688e39`. Der CPU-Build unter `~/llama.cpp-prism/build/bin/llama-bench` meldete Version 1.1.1-dev und unbekannten Quellcommit. Seine SHA-256 lautet `682c1d477291d79748c42dd2700592bb3c7776e8475f8a9aa9ae567a8225e473`. GPU-Backends waren in diesem Build deaktiviert. Ein separater Versuch mit dem systemweiten Vulkan-Build, 99 GPU-Layern, pp512 und tg128 lieferte vor dem Zeitlimit von 180 Sekunden keine abgeschlossene Messreihe.

Die CPU-Matrix nutzte `-ngl 0 -p 512,2048 -n 128 -t 2,6 -r 3 -o json`. Darauf folgten zehn Minuten mit sechs Threads und wiederholten Gruppen von jeweils drei tg128-Läufen. Zwischen den Gruppen wurde der Benchmarkprozess neu gestartet. Die Android-Zugriffsrechte verhinderten das Auslesen der Temperatur. Durchsatzänderungen im Zeitverlauf können mehrere Ursachen haben.

| Threads | Prefill 512, Tokens/s | Prefill 2048, Tokens/s | Decode 128, Tokens/s |
|---:|---:|---:|---:|
| 2 | 210,02 | 192,85 | 52,14 |
| 6 | 225,15 | 195,18 | 38,04 |

Median aus drei Einzelwerten. [Messwerte und Konfiguration](gemma-cpu.json). Die Threadzahlen wurden in der Reihenfolge zwei, dann sechs gemessen. Der Vergleich gilt für dieses Gerät und dieses Modell.

Über 600.1 Sekunden entstanden 52 Gruppen mit je drei Decode-Messungen. In den ersten fünf Gruppen lag der Median bei 37.07 Tokens/s, in den letzten fünf bei 33.48 Tokens/s (-9.7 %). [Zeitreihe](gemma-sustained.jsonl).

## Größere Expertenprojektion

Gleiche Methode mit `-DROW_COUNT=4096`, 2048 Spalten und 4,25 MiB Gewichten. Alle Ausgaben waren bitgleich. [Messpaare](rows-large.csv).

| Aktivierungen | ggml µs | Basalt µs | Median der paarweisen Beschleunigung |
|---:|---:|---:|---:|
| 1 | 1327,43 | 737,63 | 1,78 |
| 2 | 2659,89 | 833,85 | 3,20 |
| 4 | 4745,69 | 1156,56 | 4,12 |
| 8 | 9522,72 | 2221,34 | 4,28 |

## Qwen3.5 4B und Ternary Bonsai 2.5 27B am 20. Dezember

Gleicher CPU-Build, nacheinander auf dem WP55, sechs Threads mit Flash Attention und Q8_0 für K und V. Jeweils drei Durchläufe. Die Tabelle gibt die Mediane der synthetischen Prompt- und Decode-Tests in Tokens/s an.

| Modell und Rohdaten | pp32 | tg16 |
|---|---:|---:|
| [Qwen3.5-4B-Q4_K_M](Qwen3.5-4B-Q4_K_M.json) | 14.351 | 3.605 |
| [Ternary-Bonsai-2.5-27B-PTQ1_0](Ternary-Bonsai-2.5-27B-PTQ1_0.json) | 0.884 | 0.684 |

Beide GGUFs melden die dichte Modellfamilie qwen35. Diese Läufe verwenden die vorhandenen Q4_K- und PTQ1_0-Pfade. Der Basalt-MXFP4-Mikrobenchmark und ein MoE-Expertencache betreffen andere Rechenpfade.

## Q4_0 und Q8_0 für den KV-Cache

Für K und V wurden jeweils dieselben Datentypen gesetzt. Beim Qwen3.5 4B sank die KV-Reservierung bei 8192 Zellen von 136 auf 72 MiB, beim Bonsai 27B von 272 auf 144 MiB. Der rekurrente Zustand blieb bei 50,25 bzw. 149,62 MiB. Quelle sind die tatsächlichen CPU-Puffer des Runners, ein Slot und Flash Attention. [Reservierungen](kv-allocation-8192.json). Die Messung belegt die Speicherbelegung bei dieser Kapazität. Die Antwortqualität bei gefülltem Kontext wurde nicht gemessen.

Die Q4_0-Wiederholung des Kurztests mit sechs Threads ergab 15,63 / 3,98 Tokens/s für Qwen und 0,89 / 0,41 Tokens/s für Bonsai (pp32 / tg16, je drei Werte). Die früheren Q8_0-Messungen stehen oben. Die Serien wurden zeitversetzt gemessen. Während eines Teils der Bonsai-Messung lief die Dateiübertragung für den Qwen4-Test auf das Gerät. Aus dieser Gegenüberstellung lässt sich kein belastbarer Geschwindigkeitsgewinn durch die Cachequantisierung ableiten.

Bei tatsächlich vorverarbeiteten 1024 Tokens und anschließend 16 Decode-Tokens erreichte der 4B-Runner im Median 1,71 Tokens/s mit Q4_0 und 1,88 mit Q8_0. Beide Serien liefen während des Modelltransfers, während der Q4_0-Serie wurde auch auf dem Gerät kompiliert. Das sind Betriebsbeobachtungen unter Last. [Q4_0](Qwen3.5-4B-depth1024-q4_0.json) · [Q8_0](Qwen3.5-4B-depth1024-q8_0.json).
