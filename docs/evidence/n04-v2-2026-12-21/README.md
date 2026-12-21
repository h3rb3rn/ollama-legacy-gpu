# N04-RTX am 21. Dezember 2026

## Deployment

Die vier aktiven Ollama-Dienste laufen mit dem lokalen Prototyp V2 auf Basis von Ollama 0.40.22 und llama.cpp b13085. Die Images liegen lokal auf N04. Ein automatischer Pull aus einer Registry ist für diese Tags nicht verfügbar. Die [Bestandsaufnahme](deployment.json) enthält alte Image-Referenzen, neue Image-IDs, GPU-Anzahl und Ladebefunde. Alle Uhrzeiten in den JSON-Dateien sind UTC.

| Port | Dienst | GPUs | CUDA | Modell | Kontext pro Slot | KV |
|---|---|---|---|---|---:|---|
| 11434 | ollama | 2 × RTX 3060, 1 × RTX 2060 | 13 | qwen4:35b-a3b | 262144 | q4_0 |
| 11435 | ollama-rgtx | 2 × RTX 2060, 1 × GTX 1060 | 12 | qwen3.5:9b | 16384 | f16 |
| 11436 | ollama-m10 | 4 × Tesla M10 | 12 | qwen3.5:9b | 16384 | q4_0 |
| 11442 | ollama-m60-guard | 2 × Tesla M60 | 12 | qwen3.5:9b | 16384 | q4_0 |

Die Compose-Dateien in `/opt/deployment/ollama/llm-studio/worker-rtx` wurden pro Dienst angepasst. Beim RTX-Pool gilt das neue Image ausschließlich für den Dienst `ollama`. GPU-Zuordnung, Ports, Mounts, Neustartregeln und laufzeitrelevante Umgebungsvariablen wurden mit dem gesicherten Zustand abgeglichen. Der V2-Scheduler ist im Server enthalten. Es war keine freigegebene Profiltabelle eingerichtet. Die bisherige Platzierung blieb erhalten, einschließlich `OLLAMA_SCHED_SPREAD=true` auf 11434–11436. Damit misst der Versuch den Imagewechsel bei vorhandener Konfiguration. Er isoliert keine einzelne Kernel- oder Scheduler-Optimierung.

## Messmethode

[run.sh](run.sh) verwendet [bench-worker.py](../../../scripts/bench-worker.py) auf dem Host über Loopback. Pro Serie gab es einen Aufwärmaufruf und fünf gemessene Programmieraufgaben mit 384 zufällig gewählten Wörtern, Temperatur 0, Sampling-Seed 1 und maximal 64 Ausgabetokens. Jeweils eine Folgefrage fordert maximal 16 Tokens an. Die Endpunkte wurden mit einem Client pro Port getestet. Die Werte beschreiben Einzelanfragen, keinen Durchsatz mit vier parallelen Benutzern. Die Zeit bis zum ersten Textfragment (TTFT) wurde beim Client gemessen. Prefill und Decode stammen aus den jeweiligen Ollama-Zählern. Die Mediane schließen den Aufwärmaufruf aus.

Die Dateien `base-PORT.json` und `v2-PORT.json` haben den Eingabe-Seed 211225. Die Läufe überlappten teilweise mit anderen Diensten, Imageübertragung, Neustarts und Modellladevorgängen. Die erste RTX-Serie [mit 65536 Kontextplätzen](interrupted-11434.json) wurde nach einem externen Kontextwechsel abgebrochen und ausgeschlossen. Die beiden `repeat-PORT.json` mit Seed 211325 dokumentieren die Streuung während des RTX-Modellstarts. [compare.py](compare.py) prüft Digest, Kontext, Testparameter, Antwort-Hashes und Mediane. Die Hashes betreffen den ausgegebenen Text der Hauptanfragen. Sie erlauben keine Aussage über die allgemeine Modellqualität.

## Messwerte auf N04

Die Tabelle zeigt Mediane. Decode und Prefill sind Tokens pro Sekunde, TTFT und Folge-TTFT Sekunden. Für den M10-Pool war während der fünf V2-Messungen kein weiterer Testclient dieses Versuchs aktiv. Die zusätzliche Serie mit anderem Seed ist separat aufgeführt.

| Port | Serie | Decode | Prefill | TTFT | Folge-TTFT |
|---|---|---:|---:|---:|---:|
| 11434 | [Referenz](base-11434.json) | 66,39 | 323,60 | 1,75 | 0,93 |
| 11434 | [V2 erster Lauf](v2-11434.json) | 40,11 | 285,03 | 1,95 | 1,19 |
| 11434 | [V2 separat](serial-11434.json) | 68,46 | 338,09 | 1,68 | 0,82 |
| 11435 | [Referenz](base-11435.json) | 21,94 | 391,51 | 1,66 | 1,42 |
| 11435 | [V2 erster Lauf](v2-11435.json) | 19,53 | 385,12 | 1,70 | 1,40 |
| 11435 | [V2 anderer Seed](repeat-11435.json) | 14,62 | 308,11 | 2,25 | 1,78 |
| 11435 | [V2 separat](serial-11435.json) | 36,03 | 474,20 | 1,29 | 1,01 |
| 11436 | [Referenz](base-11436.json) | 9,17 | 23,04 | 19,24 | 6,87 |
| 11436 | [V2 erster Lauf](v2-11436.json) | 9,27 | 24,22 | 18,31 | 6,52 |
| 11442 | [Referenz](base-11442.json) | 11,79 | 123,11 | 3,93 | 2,31 |
| 11442 | [V2 erster Lauf](v2-11442.json) | 19,91 | 133,76 | 3,55 | 2,05 |
| 11442 | [V2 anderer Seed](repeat-11442.json) | 9,77 | 123,44 | 3,86 | 2,30 |
| 11442 | [V2 separat](serial-11442.json) | 21,05 | 135,20 | 3,52 | 2,04 |

Alle 20 Hauptantworten der ersten V2-Serie und alle 15 der separaten Serie stimmten in Text-Hash und Ausgabetokenzahl mit der jeweiligen Referenz überein. Bei der M10-Referenz lagen zwei Folge-TTFTs bei 122,73 und 103,93 Sekunden, unter V2 alle fünf zwischen 6,47 und 6,58 Sekunden. Bei der Abschlusskontrolle waren alle vier Container gesund, ohne Neustarts und mit allen zwölf zugeordneten GPUs. Das Kerneljournal zeigte keine Xid-Meldung während der Messung.

## Rückkehr zum vorherigen Image

Die Sicherung liegt auf N04 unter `/home/philipp/n04-v2-20261221`. Vor dem Rückwechsel laufende Anfragen auslaufen lassen. Mit `bash /home/philipp/n04-v2-20261221/switch.sh 11435 rollback` wird nur der angegebene Dienst mit seiner gesicherten Compose-Datei neu erstellt. Entsprechend funktionieren die Ports 11434, 11436 und 11442. Das Skript vergleicht vor dem Rückwechsel die aktuelle Datei mit der V2-Fassung und bricht bei nachträglichen Änderungen ab.

## Einfluss der gleichzeitigen Last

Für 11434, 11435 und 11442 wurden die V2-Abfragen mit Seed 211225 anschließend nacheinander wiederholt (`serial-PORT.json`). Sie starteten erst nach der M10-Messung. Auf 11436 liegt nur die erste vollständige V2-Serie vor. Auch bei seriellen Messungen blieben die Dienste für andere Clients erreichbar. Die Referenzen wurden während des laufenden Betriebs erhoben. Vergleiche zwischen diesen Serien sind keine isolierten A/B-Nachweise.

Der RTX-Pool erreichte unter V2 während des M10-Modellstarts 40,11 Tokens/s und im separaten Lauf 68,46 Tokens/s. Beim M60-Guard streuen bereits die fünf Referenzwerte zwischen 9,68 und 20,63 Tokens/s. Eine einzelne prozentuale Veränderung wäre hier irreführend. Auch die M10-Referenz enthält lange Wartezeiten bei Folgeanfragen während paralleler Modellstarts. Die Rohdaten bleiben vollständig erhalten.

## Vergleich mit vier Tesla M60 auf N02

Nur `ollama-m60-pool` auf Port 11434 wurde vorübergehend umgestellt. Nach einem Modellwechsel während des ersten Aufwärmens lief der Vergleich mit lokaler Portbindung und ohne weitere Clients auf diesem Pool. Die acht anderen Instanzen liefen weiter. Beide Serien nutzten denselben Qwen3.5-9B-Digest, Seed und Kontext wie der M10-Pool auf N04, vier Slots, Q4_0-KV und 34 von 34 GPU-Schichten. Architekturabhängige Kernel, Treiber und die Hardware der Hosts sind keine kontrollierten Konstanten. Für den Vergleich mit `run.sh` lautet das erste Argument `n02`.

| N02 | Decode (Tokens/s) | Prefill (Tokens/s) | TTFT (s) | Folge-TTFT (s) |
|---|---:|---:|---:|---:|
| [0.40.21](base-n02.json) | 18,086 | 130,24 | 3,634 | 2,062 |
| [V2 0.40.22](v2-n02.json) | 18,095 | 130,46 | 3,627 | 2,061 |

Die Abweichung im Decode beträgt +0,048 %. Ein Geschwindigkeitsgewinn ist daraus nicht ableitbar. Nur eine von fünf Antworten ist zwischen diesen beiden Versionen textgleich, bei gleichen Prompt- und Ausgabetokenzahlen. Alle fünf V2-Hashes auf N02 entsprechen den V2-Hashes des M60-Guards auf N04. Ein Qualitätsurteil ist anhand der Hashes nicht möglich. Der Wechsel der Ollama-Version verhindert die Zuordnung zu einer einzelnen Änderung.

Der Vier-M60-Pool auf N02 erreichte mit V2 rund 1,95-mal so viele Decode-Tokens pro Sekunde wie der Vier-M10-Pool auf N04. Der ursprüngliche Image-Digest `sha256:28a9def6db1bc9540d0fcec0ba4cce16ceaf528db4ef60cd8c7afb49c9fa5a8b`, die Umgebungsvariablen, GPU-Liste, Mounts, Neustartregeln und externe Portbindung von N02 wurden nach dem Test verifiziert. Die API meldete wieder 0.40.21. Das temporäre V2-Image wurde auf N02 entfernt.

**Betriebshinweis für N02**  
Das RAID1 `/dev/md1` für `/opt` lief mit nur einem aktiven Mitglied (`sdb1`, Zustand `[U_]`). Der Kernel bestätigte beim Start einen aktiven von zwei Spiegeln. Es wurden keine Änderungen am RAID vorgenommen. Die Datensicherung und das fehlende Mitglied sollten zeitnah geprüft werden.
