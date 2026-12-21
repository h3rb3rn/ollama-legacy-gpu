# Qwen4 35B-A3B auf dem OUKITEL WP55

Der Text-GGUF des N04-Tags `qwen4:35b-a3b` hat 36.078.191.648 Byte und den SHA-256-Digest `daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5`. Der GGUF-Header beschreibt qwen4exp, 41 Blöcke einschließlich Zusatzblock und 8 von 256 Experten je Routing-Entscheidung. Die Datei enthält je 41 Tensoren für Gate, Up und Down der gerouteten Experten. Gate und Up sind Q4_K, Down ist Q6_K.

Der Versuch überträgt die Idee aus Strata und Basalt, nur die tatsächlich benötigten Experten in einem kleinen schnellen Speicherbereich verfügbar zu halten. Auf Android nutzt er den Linux-Seitencache für die GGUF-Datei. Der ursprüngliche Termux-Runner unterstützt verzögertes Lesen für bestimmte Embedding-Tensoren. Der erste Patch erweitert die Berechtigung dafür auf die gerouteten Qwen4-Experten. Der zweite Patch gibt dem Kernel im CPU-Operator MUL_MAT_ID beim Decode einen Lesehinweis für die vom Router selektierten Gewichtsbereiche. Die Expertenscores und Gewichtsdaten bleiben in allen drei Modi identisch. Es gibt keinen zusätzlichen kopierten Expertenspeicher.

## Aufbau

Die zwei geänderten Übersetzungseinheiten wurden in einer separaten Kopie von `~/llama.cpp-prism` auf dem Gerät mit den vorhandenen Ninja-Compileroptionen gebaut, archiviert und mit den übrigen ursprünglichen Objekten zum Server gelinkt. Der SHA-256-Wert des Versuchsbinaries ist `5b5b0b1225bad936b02008139298721a0d0fa536fc9bc7367bfb93220b05ceb9`. Im Remote-Ordner `~/qwen4-edge.m75dRs4Z` liegen Quellstand, Binary, Testprogramm und Startskript. Das Modell liegt unter `~/models/qwen4-35b-a3b-q4_K_M.gguf`.

| Modus | Lazy-Loading für Experten | Lesehinweis für geroutete Experten |
|---|---|---|
| control | aus | aus |
| paged | an | aus |
| readahead | an | an |

Alle Modi verwenden dasselbe Binary, mmap, deaktiviertes Gewichts-Repacking, zwei Threads, einen Slot, 512 Kontextplätze und Q8_0-KV mit Flash Attention. [Startskript](serve-qwen4.sh) · [Messprogramm](test_paging.py) · [Loader-Patch](paged-experts.patch) · [CPU-Patch](expert-readahead.patch).

Das Messprogramm startet den Server auf einem freien Loopback-Port, wartet auf Bereitschaft und sendet zwei identische Textfortsetzungen je Modus mit Greedy-Sampling und Limits von 8 und 64 Tokens. Es misst die Ankunft der Textfragmente am HTTP-Client, Runner-Timings, Ausgaben und die Differenz der Prozess-Seitenfehler. Ein Textfragment kann mehrere Tokens repräsentieren. Der Kernel-Seitencache wird zwischen den Prozessen weiterverwendet. Dadurch sind insbesondere Ladezeit und Seitenfehler von der Reihenfolge abhängig.
