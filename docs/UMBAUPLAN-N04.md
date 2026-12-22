# Umbau des Ollama-Forks und Abnahme auf N04-RTX

## Ziel und Ausgangspunkt

Der Umbau soll die Wartezeit beim interaktiven Programmieren verkürzen und die Verarbeitung großer Prompts beschleunigen. Für den M10-Pool zählt zusätzlich der Durchsatz bei vier gleichzeitigen Anfragen. Ein schnellerer Einzeltest allein reicht für die Freigabe eines Produktionsprofils nicht aus.

Alle Änderungen gehören auf `feat/n04-adaptive-gpu` im Fork `h3rb3rn/ollama-legacy-gpu`. Ausgangspunkt ist `d79ea0f26270fa66742246e900e4a060b780a56d`. Der Deployment-Checkout und der ältere Worktree `feat/rpc-pool` bleiben unberührt. Grundlage für die Experimente ist Ollama 0.40.22 mit llama.cpp b13085. Die tatsächlich auf N04 laufenden Images dienen separat als Betriebsreferenz.

Der Branch enthält die abschaltbaren Experimente in `67229b3` und das Messwerkzeug in `a96711a`. Die [technische Anleitung](ADAPTIVE-GPU.md) dokumentiert die Builds und Schalter. Der [Messbericht](evidence/n04-2026-12-19/README.md) beschreibt den Ausgangszustand. Die Hardwareabnahme des neuen Codes steht aus.

## 1. Testumgebung und Lasten festlegen

Die folgende Zuordnung wurde mit den laufenden Containern, den Device-IDs und den GPU-Daten des Hosts abgeglichen. Der Name einer Imageklasse reicht für die Identifikation der Architektur nicht aus.

| Port | Container und Hardware | Referenzlast | Aussagekraft |
|---|---|---|---|
| 11434 | ollama, 2 × RTX 3060 mit CC 8.6 und 1 × RTX 2060 mit CC 7.5 | Qwen4 35B-A3B, 262144 Kontext, Q4_0 KV, ein Slot | Bestehender Mischbetrieb. Für reine Ampere-Werte später nur die 3060 freigeben. |
| 11435 | ollama-rgtx, 2 × RTX 2060 mit CC 7.5 und 1 × GTX 1060 mit CC 6.1 | Qwen3.5 9B, 16384 Kontext, F16 KV, ein Slot | Kontrolle für heterogene GPU-Auswahl und Rückfall auf die bisherigen Kernel |
| 11436 | ollama-m10, 4 × Tesla M10 mit CC 5.0 | Qwen3.5 9B, 16384 pro Slot, Q4_0 KV, vier Slots | Maxwell 5.0, Legacy-Graphen und Wide-Kernel. Prüfen, ob ein kleinerer Pool die Latenz verbessert. |

Die drei Ports enthalten weder eine K80 noch eine M60. Den K80-Pfad erst auf einer isolierten CC-3.7-Instanz mit CUDA 11.8 und R470 prüfen. Für CC 5.2 zwei M60 ohne andere GPU-Klassen reservieren. Der Guard-Dienst gehört nicht zur N04-Messreihe. Ergebnisse einer M10 dürfen die M60-Freigabe nicht ersetzen.

**Referenz sichern.** Vor jedem Vergleich den Image-Digest, die GPU-UUIDs in Runner-Reihenfolge, PCIe-Breite unter Last, Leistungslimit, Takte, RAM, Modell-Digest, KV-Typ, FA, Kontext pro Slot, Anzahl der Slots, Layer-Verteilung und Batchgrößen festhalten. Über /api/ps und Runner-Log den effektiven Zustand prüfen. Messungen mit laufender Fremdlast oder einem Modellwechsel separat behandeln. Keine Modellmigrationen und keine Änderungen an den gemeinsamen Blobs.

## 2. Vergleichsbuilds erzeugen und prüfen

1. **A0** behält den vorhandenen Image-Digest. **A1** baut den unveränderten Basispunkt mit derselben Ollama-Version, denselben CUDA-Zielen, FA und Bonsai wie der Kandidat. **B0** baut den Branch mit `ADAPTIVE_GPU=ON` und deaktivierten Laufzeitschaltern. **B1** aktiviert je Vergleich genau eine Änderung. A0 dient zur Betriebskontrolle, A1/B0 zur Regressionserkennung und B0/B1 zur Bewertung der einzelnen Änderung.
2. Je Klasse ein lokales Image mit `ADAPTIVE_GPU=ON ./scripts/build-local.sh cuda11`, `cuda12` oder `cuda13` bauen. Die CI-Zielmatrix aus `presets/gpu-targets.json` übernehmen. Keine Veröffentlichung über ein vorhandenes Release-Tag. Bei abweichendem llama.cpp-Pin die Anker neu prüfen.
3. Alle Patchserien inklusive Ollama-Kompatibilität zweimal anwenden. Python-Suite und Go-Tests der GPU-Auswahl ausführen. Für jedes Ziel Binärarchitektur und tatsächliche Kernelaufrufe prüfen. Die Kompilierung einzelner Dateien beweist noch keine korrekte Inferenz.
4. A und B nacheinander auf denselben GPUs betreiben. Erst im freigegebenen Wartungsfenster einen Testcontainer mit eigenem beschreibbarem Modellverzeichnis und schreibgeschützten Gewichten starten. Speicherintensive Modelle auf denselben GPUs nicht doppelt laden. Den produktiven Container vor einem Austausch mit Image-Digest, Umgebungswerten, Mounts und Portbindung dokumentieren. Jede Stufe muss einzeln rückgängig zu machen sein.

## 3. Änderungen einzeln bewerten

| Reihenfolge | Eingriff | Versuch und Entscheidung |
|---|---|---|
| 1 | Platzierung nach Strata | Auf den reservierten GPUs mit `/usr/lib/ollama/bench-links` beide Richtungen prüfen. 16 KiB und 8 MiB je siebenmal mit Datenprüfung messen. Die Linktabelle bewertet die Reihenfolge der Teilmengen. Der Transport selbst bleibt bei GGML. |
| 2 | Scheduler | Auf 11435 eine RTX 2060 gegen zwei und den gemischten Pool prüfen. Auf 11436 eine, zwei und vier M10 nur bei ausreichendem VRAM testen. Auf 11434 den Mischbetrieb gegen zwei RTX 3060 mit passender Modellgröße vergleichen. Vollständigen Offload und denselben Kontext pro Slot voraussetzen. |
| 3 | Ampere | Zuerst 9B auf einer 3060. Chunked GDN aus und an vergleichen. Bei 64, 128, 512 und 2048 Prompt-Tokens die Wiederverwendung einer Q8_1-Aktivierung bei zwei benachbarten Projektionen mit gleichem Layout prüfen. Profiler muss die entfallene Quantisierung zeigen. Bei fehlendem Treffer keinen Gewinn zuschreiben. |
| 4 | Maxwell | M10 zuerst mit dem vorhandenen Profil messen. Legacy Graphs und Wide einzeln variieren. M60 separat mit Wide aus, MMQ für MoE aus und an und mit Schwellen 8, 16, 32, 64, 128 testen. Erst danach die Vier-Zeilen-Variante für Q4_K, Q5_K und Q6_K einschalten. 9B dient als Dense-Kontrolle, Qwen3.6 35B als MoE-Test. |
| 5 | Kepler | Die F32-SGEMM-Ausweichroute beibehalten. Granite 3B auf einem Die und Qwen3.6 35B auf mehreren Dies messen. Zwei Zeilen pro Block und Legacy Graphs getrennt, anschließend gemeinsam prüfen. Kleine K-Werte, ungerade Zeilenzahlen und gemischte Geräte müssen auf den bestehenden Pfad zurückfallen. |
| 6 | PrismML/Bonsai | Auf M60 und Ampere für PTQ1_0 mit 1, 2, 3, 4 und 5 Spalten testen. Nur 2–4 geeignete Spalten dürfen fusionieren. Bias, andere Typen, abweichendes Layout und unzulässige Überlappungen als Negativtests einbeziehen. |
| 7 | Expertenspeicher nach Basalt | Erst bei CPU-residenten Experten und nach VRAM-Messung aktivieren. Den vorhandenen Cache mit 0, 512 und 1024 MiB sowie CPU-Anteilen 0, 0,5 und 1 vergleichen. Trefferquote, Upload-MiB, CPU-Zeit, VRAM-Spitze und Zeit bis zum ersten Token protokollieren. Anschließend die Reihenfolge der Kopien über `OLLAMA_EXPERT_HITS_FIRST` isolieren. |
| 8 | Folgeanfragen | Anhängen, letzte Nachricht ändern, Verzweigen und zwei Sitzungen abwechseln. KV-/GDN-Prompt-Checkpoints und RAM-Budget separat testen. Der neue Gerätepuffer ist ausschließlich für den aktuellen spekulativen Rollback eines einzelnen Hybrid-Slots ohne SWA vorgesehen. Bei mehreren Gesprächsständen muss die unabhängige Speicherung erhalten bleiben. |

Die Ein-Zeilen-Geometrie der RTX 3060 für PTQ1_0 liegt bereits in Layer 014. GDN mit vier Spalten pro Warp, GA10x-MMA und die Expertentabelle sind in dieser Quellversion vorhanden. Für diese Fälle werden die vorhandenen Pfade validiert. Der Branch implementiert weder einen vollständigen Strata- oder Basalt-Runner noch einen direkten Blackwell-Port.

## 4. Messung und Freigabe

- Für jede Kombination zuerst einen Lade- und Aufwärmlauf separat protokollieren. Danach mindestens fünf A/B-Paare in wechselnder Reihenfolge. Pro Paar identische Eingaben, zwischen Paaren früh wechselnde Präfixe. Warmes Modell, kalter Prompt und wiederverwendeter Gesprächsanfang sind drei getrennte Fälle.
- Mit 512, 2048 und 8192 Eingabetokens beginnen. 256 Ausgabetokens anfordern. Für die Tiefenmessung den Kontext tatsächlich auf 4K, 16K, 64K und bei hinreichendem VRAM 262K füllen. Eine konfigurierte Kontextgrenze belegt keine Inferenz an dieser Tiefe. KV-Varianten F16, Q8_0 und Q4_0 getrennt behandeln.
- Je Lauf TTFT, neue Prompt-Tokens laut Log, Decode, Gesamtdauer, Ladezeit, VRAM und Energie je Ausgabetoken erfassen. Bei 1, 2 und 4 Clients zusätzlich Gesamtdurchsatz und p95-Latenz ab mindestens 30 abgeschlossenen Anfragen ausweisen. Timeouts und Fehler mitzählen.
- Akzeptanz pro Einsatzprofil ab 5 % mehr Decode oder 10 % mehr Prefill, bei Dialogoptimierungen ab 20 % niedrigerer Folge-TTFT. Höchstens 2 % Rückgang in den übrigen Referenzmetriken. Bei großer Streuung wiederholen. Keine Promotion bei instabiler Richtung, Xid, OOM, unerwartetem CPU-Offload oder falscher Ausgabe.
- Für exakte Änderungen Greedy-Tokenfolgen mit festen Seeds prüfen. Bei numerischen Änderungen zusätzlich die Logprob-Prüfung in `scripts/quality-gate.py`, Perplexität für Deutsch, Englisch und Code sowie feste Nadel- und Programmieraufgaben auswerten. Text-Hashes allein reichen nicht für die Qualitätsfreigabe.
- Nur abgenommene Zeilen aus den Messungen zusammen mit der Linktabelle schreibgeschützt als `/etc/ollama/perf.json` bereitstellen. Die Build-ID muss KV-, FA-, Batch- und Hardwarekonfiguration eindeutig kennzeichnen. `OLLAMA_PERF_PROFILE=adaptive` wählt anhand der erwarteten Zeit für 256 Ausgabetokens. Explizite Geräteangaben und Betreiberwerte haben Vorrang. Unbekannte oder veraltete Profile führen zur bisherigen Platzierung.

## 5. Einführung und Rückweg

Mit dem Vergleichspool 11435 beginnen, danach 11436 und zuletzt 11434. Nach jedem Schritt Aufwärmen, zehn kurze Requests, zwei längere Gespräche und die Vergleichsmessungen wiederholen. Vor dem nächsten Pool Fehlerzähler, p95, RAM-/VRAM-Trend und Modellwechsel kontrollieren. Bei einer Grenzverletzung den betroffenen Schalter entfernen und den Runner neu laden. Bei wiederholten Fehlern zum gesicherten Image-Digest und der ursprünglichen Containerkonfiguration zurückkehren. Die Baseline-Logs und Ergebnisse beider Builds zur späteren Auswertung behalten.

## 6. Branch in das gemeinsame Repository übernehmen

Der lokale Fork-Klon liegt unter `/opt/deployment/pimp-ollama/ollama-perf`. Das gemeinsame Git-Verzeichnis unter `/opt/deployment/ollama/fork/repo` war beim Anlegen des Branches schreibgeschützt. Das inkrementelle Bundle benötigt den bereits dort vorhandenen Basispunkt `d79ea0f`. Sobald das Repository beschreibbar ist, kann der Branch mit folgenden Befehlen übernommen werden. Der aktive Worktree bleibt dabei auf seinem bisherigen Branch.

```bash
repo=/opt/deployment/ollama/fork/repo
bundle=/opt/deployment/pimp-ollama/ollama-feat-n04-adaptive-gpu.bundle
ref=refs/heads/feat/n04-adaptive-gpu
git -C "$repo" bundle verify "$bundle"
git -C "$repo" fetch "$bundle" "$ref:$ref"
git -C "$repo" log --oneline "d79ea0f..$ref"
```
