# Betriebsreferenz auf N04-RTX am 19. Dezember 2026

Die drei laufenden Ollama-Instanzen meldeten Version 0.40.22. Die Messung begann um 00:13 Uhr MEZ. Die Startzeiten in den JSON-Dateien stehen in UTC und fallen auf den 18. Dezember. Die Dienste liefen mit ihren bestehenden Images und Einstellungen. Der [Umbauplan](../../UMBAUPLAN-N04.md) beschreibt den noch ausstehenden Vergleich mit dem neuen Branch.

## Einzelanfragen

Pro Port ein Aufwärmlauf und fünf gewertete Anfragen mit wechselndem Präfix, 384 synthetischen Wörtern und jeweils 64 generierten Tokens. Die Tabelle zeigt den Median und in Klammern Minimum und Maximum. TTFT misst die Zeit vom Absenden bis zum ersten sichtbaren Text im Stream einschließlich Netzwerk und Serverwartezeit.

| Port und Rohdaten | Modell | Prompt-Tokens | Prefill in Tokens/s | Decode in Tokens/s | TTFT in s | Gesamtzeit in s, Median |
|---|---|---:|---:|---:|---:|---:|
| [11434](11434-qwen4.json) | qwen4:35b-a3b | 445–448 | 318,72 (307,11–325,13) | 68,14 (66,44–68,61) | 1,774 (1,737–1,791) | 2,717 |
| [11435](11435-9b.json) | qwen3.5:9b | 434–437 | 476,15 (450,04–479,12) | 36,02 (35,58–36,19) | 1,298 (1,260–1,313) | 3,080 |
| [11436](11436-9b.json) | qwen3.5:9b | 434–437 | 24,06 (23,96–25,31) | 9,26 (9,22–9,26) | 18,381 (17,574–18,508) | 25,314 |

Auf 11434 war das Modell bereits geladen. Die Ladezeiten der ersten Aufwärmanfrage auf 11435 und 11436 betrugen 43,19 und 39,04 Sekunden. Sie gehen separat in die Rohdaten ein. Für die Raten wird die jeweilige API-Tokenzahl durch die zugehörige Evaluationsdauer in Sekunden geteilt. Bei Decode zählt die API das erste Token mit. Die interne Runner-Rate kann deshalb abweichen.

Auf 11436 beansprucht die Wartezeit bis zur ersten Ausgabe rund 73 % der gesamten Antwortzeit beim Vergleich der Mediane. Damit hat die Promptverarbeitung Vorrang vor weiteren Decode-Optimierungen für diese Last. Trotz gleichen Modell-Digests und identischer Eingaben stimmen nur zwei der fünf Ausgabe-Hashes auf 11435 und 11436 überein. Das erfordert eine getrennte Qualitätsprüfung. Die unterschiedlichen Einstellungen lassen keine Zuordnung zu einem einzelnen Kernel zu.

## Kurze Dialoge

Nach einem Aufwärmlauf folgten pro Port fünf unabhängige Dialoge. Die erste Anfrage enthielt 96 Wörter und erzeugte 32 Tokens. Die Folgefrage bat mit der bisherigen Antwort im Verlauf um einen Regressionstest und erzeugte 16 Tokens. Die Zeitwerte in beiden Spalten sind Mediane mit Spannweite.

| Port und Rohdaten | TTFT erste Anfrage in s | TTFT Folgefrage in s | Neu berechnete Tokens laut Runner bei Folgefragen |
|---|---:|---:|---|
| [11434](11434-turns.json) | 1,180 (1,144–1,212) | 0,838 (0,830–0,932) | 21, 20, 21, 21, 21 |
| [11435](11435-turns.json) | 0,846 (0,834–0,862) | 0,964 (0,959–0,967) | 54, 54, 54, 54, 54 |
| [11436](11436-turns.json) | 8,939 (8,882–8,948) | 5,187 (5,145–5,332) | 54, 54, 54, 54, 54 |

Die letzte Spalte stammt aus den Zeilen `prompt eval time` des jeweiligen Runner-Logs. Der API-Zähler `prompt_eval_count` umfasst bei Folgefragen auch wiederverwendete Tokens. Aus diesem Zähler lässt sich hier keine verlässliche Rate für die neu berechneten Tokens ableiten.

Auf 11435 und 11436 meldete der Runner bei allen fünf Folgefragen die Wiederherstellung eines Checkpoints von 50,251 MiB. Auf 11435 stieg die TTFT gegenüber der kürzeren Erstanfrage um rund 118 ms. Als Erstes die Laufzeiten für die Wiederherstellung, die Verarbeitung kleiner Batches und die Verteilung auf drei GPUs getrennt messen. Der Messaufbau isoliert keinen dieser Effekte. Die Folgefrage unterscheidet sich von der Erstanfrage, deshalb ergibt der Vergleich auch keinen isolierten Cache-Gewinn.

## Laufende Konfiguration

| Port | Sichtbare GPUs auf dem Host | GPU-Layer | Kontext je Slot × Slots | KV-Cache |
|---|---|---:|---:|---|
| 11434 | RTX 3060 (1, 2), RTX 2060 (0) | 42/42 | 262144 × 1 | Q4_0 |
| 11435 | RTX 2060 (3, 6), GTX 1060 (11) | 34/34 | 16384 × 1 | F16 |
| 11436 | Tesla M10 (7–10) | 34/34 | 16384 × 4 | Q4_0 |

Alle drei Runner verteilten die Modellpuffer auf alle jeweils genannten GPUs. Flash Attention war aktiv, Batch und Microbatch lagen bei 512. Auf 11436 waren Legacy Graphs und Wide aktiviert, MoE-MMQ war deaktiviert. Alle Modelle waren Q4_K_M. Der jeweilige Modell-Digest steht in den JSON-Dateien. Die Image-Referenzen stammen aus der Docker-Konfiguration.

- 11434 lief mit `ghcr.io/h3rb3rn/ollama-legacy@sha256:50a73976e8a94c7bf971c19735477103f8006dcb12710bbebb4355d380fe9259`.
- 11435 und 11436 liefen mit `ghcr.io/h3rb3rn/ollama-legacy@sha256:5d2b7ba1d3d9d6be8917b721d97cfd24d5c0531c924c97fd9ba62e1e5658f3e0`.

Die Reihen liefen mit einem Client pro Test auf gemeinsam genutzten Diensten. Fremdlast war möglich. Nach Abschluss der Messungen auf 11435 meldete Docker für diesen Dienst einen neuen Startzeitpunkt um 00:20 MEZ. Vor einer Wiederholung die Konfiguration erneut prüfen. Die Tests haben weder Dienste neu gestartet noch Images ausgetauscht.

11434 kombiniert Ampere und Turing mit einem anderen Modell. 11435 kombiniert Turing und Pascal. 11436 ist Maxwell CC 5.0. Damit fehlen eine isolierte Ampere-Messung, Maxwell CC 5.2 sowie Kepler CC 3.7. Die Dialogmessung prüft keine 262K-Kontexttiefe. Die fünf Wiederholungen genügen zur Orientierung. Für Aussagen zu p95, Parallelbetrieb oder zu Verbesserungen durch den Branch sind weitere Messungen erforderlich.

## Reproduktion

Im Repository die Basis-URL ohne Port in `N04` setzen. Die Modellbelegung und GPU-Zuordnung vorher kontrollieren. Für einen erneuten Test andere Eingabe-Seeds wählen und auf allen Vergleichsporten gleich halten. Die Befehle zeigen die ursprünglichen Seeds. Der Sampling-Seed bleibt 1, Temperatur 0, Thinking aus. Die erste Serie verwendete 64 Ausgabetokens als festen Wert, der spätere CLI-Parameter hat denselben Standardwert.

```bash
set -eu
out=$(mktemp -d)
python3 scripts/bench-worker.py "${N04}:11434" qwen4:35b-a3b "$out/11434-qwen4.json"
for port in 11435 11436; do
    python3 scripts/bench-worker.py "${N04}:$port" qwen3.5:9b "$out/$port-9b.json" --ctx 16384
done
for port in 11435 11436; do
    python3 scripts/bench-worker.py "${N04}:$port" qwen3.5:9b "$out/$port-turns.json" \
        --ctx 16384 --words 96 --tokens 32 --seed 28704 --short-lease --followup
done
python3 scripts/bench-worker.py "${N04}:11434" qwen4:35b-a3b "$out/11434-turns.json" \
    --words 96 --tokens 32 --seed 28704 --followup
```

## Gemessene GPU-Verbindungen

Die mit CUDA 12.0.1 gebaute Probe aus `scripts/bench-links.cu` lief direkt auf N04. Pro Aufruf waren ausschließlich die GPU-UUIDs des jeweiligen Pools sichtbar. Die Probe prüfte die kopierten Daten für jede Richtung und meldete auf allen 24 gerichteten Verbindungen Host-Staging als bevorzugten Pfad. Die Zeiten sind die Spannweite der Richtungsmediane aus je sieben Wiederholungen nach Aufwärmen.

| Pool | Richtungen | Zeit für 8 MiB über gepinnten Hostspeicher |
|---|---:|---:|
| [11434](links-11434.json) | 6 | 83,214–83,242 ms |
| [11435](links-11435.json) | 6 | 83,231–83,325 ms |
| [11436](links-11436.json) | 12 | 83,271–83,294 ms |

Das entspricht rund 96 MiB/s Ende zu Ende für 8 MiB. Innerhalb jedes Pools waren die Unterschiede zwischen den Geräten klein. Für die Platzierungsversuche ist daher die Anzahl der GPU-Übergänge der erste Vergleich. Die Laufzeitdateien enthalten die Summe der beiden gemessenen Transferzeiten in Mikrosekunden. Die zugehörigen Textprotokolle geben beide Größen einzeln an.
