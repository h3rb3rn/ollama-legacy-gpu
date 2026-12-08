# MTP auf Maxwell (Xid 31): Nachprüfung im aktuellen Fork-Image

Aufgabe A. Image `ghcr.io/h3rb3rn/ollama-legacy@sha256:42e4e0af…cfe2f4` (Ollama v0.40.18, llama.cpp b12651, Bonsai 001-016).
Hardware: N02, ein Tesla-M60-Chip (`GPU-62aaef8b…`, sm_52, 8 GiB). Sonst keine GPU berührt.

## Ergebnis in einem Satz

**Der Absturz (Xid 31 / `illegal memory access` in `common_speculative_impl_draft_mtp::draft`) ist im aktuellen Image auf einer einzelnen M60 nicht reproduzierbar**: 0 Xid, 0 CUDA-Fehler über alle Läufe. Ein Patch ist daher nicht nötig und wird nicht vorgeschlagen. MTP ist funktional, bringt aber nur beim Bonsai-Modell einen Gewinn (draft 2: +30 %), bei `qwen3.5:4b` ist es langsamer. `OLLAMA_DRAFT_NUM_PREDICT=0` bleibt als Produktionsvorgabe vertretbar.

## Aufbau

* Testcontainer per `docker run --gpus device=<UUID>`, privates Datenverzeichnis, ro-Mounts von `blobs`/`manifests`; `OLLAMA_AUTO_OPTIMIZE=0`, `OLLAMA_INTERNAL_PORT=11434`, `OLLAMA_HOST=0.0.0.0:11434`, `OLLAMA_NOPRUNE=true`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q4_0`, `num_ctx 8192` (Langprompt-Test 16384), `OLLAMA_DRAFT_NUM_PREDICT` = 0 / 2 / 3.
* Der Produktionscontainer `ollama-m60-gpu11` war idle (kein Modell geladen, 0 MiB), musste nicht entladen werden und lief unverändert weiter.
* Modelle: `qwen3.5:4b` (3,4 GB, `mtp.*`-Tensoren im Header, Store von N02) und `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (6,2 GB, `blk.64.nextn.*`, von Hugging Face nach `/var/tmp` geladen, per Modelfile `FROM /gguf/… PARAMETER num_ctx 8192` in privatem Datenverzeichnis importiert, ohne den ro-Store).
* Server-Kommandozeile laut Log: `--spec-type draft-mtp --spec-draft-n-max N --spec-draft-backend-sampling`.
* Messung: 3 Prompts (Code, JSON, Prosa) x 2 Wiederholungen, 150 Token, `temperature 0`, `seed 1`. Xid per `sudo dmesg | grep -ci xid` nach jedem Lauf (immer 0, auch am Anfang).
* Zusätzlich "prodenv": Produktions-Variablen `LLAMA_ARG_BATCH=64`, `LLAMA_ARG_UBATCH=64`, `OLLAMA_NUM_BATCH=64`, `OLLAMA_MAX_BATCH_SIZE=64`, `LLAMA_ARG_BACKEND_SAMPLING=1`, `OLLAMA_FORCE_GPU_LAYERS=1`, `LLAMA_ARG_FIT_TARGET=256`, `OLLAMA_GPU_OVERHEAD=268435456`.

## Messwerte (Decode tok/s, Median; Spannweite in Klammern)

| Modell | Konfiguration | draft 0 (MTP aus) | draft 2 | draft 3 | Xid |
|---|---|---|---|---|---|
| qwen3.5:4b | Standard (Batch 1024) | 25,25 (25,0-25,4) | 19,0 (10,4-20,8) | 15,3 (14,6-16,0) | 0 |
| qwen3.5:4b | prodenv (Batch 64) | 16,2 (16,2-16,3) | nicht gemessen | 10,4 (10,2-11,0) | 0 |
| Bonsai PTQ1_0-mtp | Standard | 5,8 (4,4-6,3) | 7,5 (7,1-8,1) | 5,9 (4,3-7,2) | 0 |

Annahmequote des Drafts: qwen3.5:4b 23-30 % bei draft 3, 30 % bei draft 2 (mittlere Länge 1,6-1,7); Bonsai 60-67 % bei draft 2 (mittlere Länge 2,2-2,35), 48-62 % bei draft 3 (2,4-2,9).

Einordnung: Bei `qwen3.5:4b` ist die Annahme zu niedrig, die Verifikation von 3-4 Spalten kostet mehr als sie spart. Bei Bonsai (hohe Annahme, teurer Einzel-Token) rechnet sich draft 2 (+30 %); draft 3 nicht. Die Bonsai-Messreihe streut stark (Baseline 4,4-6,3, auch ohne MTP), der Gewinn von draft 2 liegt außerhalb der Spannweite der Baseline, ist aber nur mit 6 Läufen je Konfiguration belegt. Das früher dokumentierte Ergebnis (PQ2_0 auf 4x M60, draft 1: +6 %, draft 2: -7 %) widerspricht dem nicht, da anderes Quantformat und Poolbetrieb.

Auffälligkeit (nicht Teil der Aufgabe): Mit den Produktions-Batchwerten (64) sinkt bei `qwen3.5:4b` selbst ohne MTP der Decode von 25,3 auf 16,2 tok/s und der Prefill von rund 256 auf rund 125 tok/s.

## Langer Prompt (Reproduktionsversuch des alten Absturzes)

Der dokumentierte Absturz (`BUG-hybrid-arch-degeneration.md`, qwen3.6:35b auf 4-GPU-Pool N02-M60, `draft_num_predict=2`) trat beim Übergang Prompt zu Generierung eines echten Prompts von rund 11k Token auf, Batch 64 und 128. Nachgestellt mit `qwen3.5:4b`, `num_ctx 16384`, 11 026 Prompt-Token (zweimal, zweiter Lauf aus dem Cache) und 6 026 Token, 150 Token generiert:

| Konfiguration | Decode tok/s (11k / 11k Cache / 6k) | Xid / CUDA-Fehler |
|---|---|---|
| draft 0, prodenv | 23,7 / 23,7 / 26,3 | 0 |
| draft 2, prodenv | 18,9 / 19,0 / 20,9 | 0 |
| draft 3, prodenv | 15,5 / 15,5 / 17,2 | 0 |
| draft 3, Standard | 15,7 / 15,8 / 17,3 | 0 |

Außerdem Bonsai mit draft 3 (prodenv und Standard) bei Prompts von 168, 1268, 3068 Token (wiederholt, Cache-Wiederverwendung): kein Fehler. Draft-Prefill ist mit MTP und Batch 64 langsam (Bonsai rund 45 tok/s bei 3k Token), weil die Catch-up-Decodes auf `ctx_dft` jede Batch begleiten.

## Ausgabegleichheit (greedy, 150 Token)

* qwen3.5:4b: JSON und Prosa mit draft 2 und 3 byte-identisch zu draft 0; Code-Prompt weicht bei beiden ab. Im prodenv-Lauf (draft 3) ebenso: Code weicht ab, JSON und Prosa identisch.
* Bonsai: JSON bei draft 3 identisch; alle anderen Prompts weichen ab (erste Abweichung bei Zeichen 156, JSON bei draft 2 bei Zeichen 256).
* Ursache wie in `handoff/spec/RESULT.md`: Verifikation läuft über andere Kernel (mehrere Spalten) als der Ein-Spalten-Decode, Beinahe-Gleichstände kippen. Kein Rollback-Fehler erkennbar, die Texte bleiben kohärent. Eine Abweichung ist bei Maxwell mit MTP also zu erwarten und kein Absturzindikator.

## Befund zur Ursache des früheren Absturzes

Nicht reproduzierbar, daher keine bestätigte Ursache im Quelltext. Gesichert ist nur:

1. Die Stack-Spur des alten Absturzes (`common_speculative_impl_draft_mtp::draft` → `common_sampler_sample` → `ggml_backend_cuda_synchronize`) zeigt nur, wo der asynchrone Fehler gemeldet wurde, nicht den verursachenden Kernel. In `~/bonsai-port/base/common/speculative.cpp` hängt diese Stelle an den Zeilenreihen `process()` (Catch-up-Decode auf `ctx_dft`, `llama_set_embeddings_nextn_rows` mit Zeile `n_batch_tgt + seq_id`, `GGML_ASSERT(n_tokens <= n_batch_tgt)`) und `draft()` (Sampling mit Backend-Sampler).
2. Unterschiede zum früheren Fall, die ich nicht prüfen konnte, weil nur ein Chip freigegeben war: Mehr-GPU-Pool (Zeilen des Target-Hidden-State liegen auf einem Gerät, `ctx_dft` evtl. auf einem anderen), MoE-Modell `qwen3.6:35b` (`blk.40.nextn.*`), älteres Image (Ollama 0.3x, vor `dev_rows`/`llama_set_embeddings_nextn_dev` und den Schichten 014-016). `docs/MEASUREMENT-2026-11-29-bonsai25-maxwell.md` vermerkt bereits "no Xid / CUDA error any more" für den 4x-M60-Pool mit Bonsai PQ2_0.
3. Keine Maßnahme für das Image nötig. Falls der Fehler auf einem Mehr-GPU-Pool mit `qwen3.6:35b` wieder auftaucht: mit `CUDA_LAUNCH_BLOCKING=1` und `compute-sanitizer --tool memcheck` auf dem Dev-Build (`~/bonsai-port/devbuild*`, CUDA 12.0.1) auf genau einer GPU des Pools einschränken und `n_batch_tgt` gegen `LLAMA_ARG_BATCH` prüfen. Das Image enthält kein `compute-sanitizer`; es musste hier nicht eingesetzt werden, weil kein Fehler auftrat.

## Empfehlung

* `OLLAMA_DRAFT_NUM_PREDICT=0` in Produktion beibehalten. MTP ist auf einer einzelnen M60 stabil (kein Xid, keine CUDA-Fehler, 11k-Prompts), aber nur für Modelle mit hoher Annahmequote lohnend (Bonsai draft 2, +30 % gemessen, 1 Modell, 1 Chip).
* Falls MTP für Bonsai pro Anfrage getestet werden soll: `draft_num_predict 2` setzen, nicht 3.
* Vor einer Freigabe von MTP für den Pool oder `qwen3.6:35b` den Mehr-GPU-Fall getrennt prüfen (nicht Teil dieses Auftrags). Kein Patch-Vorschlag, da kein Fehler nachgewiesen.

## Aufräumen

Alle Testcontainer (`mtptest-*`) entfernt, Testdaten und das geladene GGUF (6,2 GB) in `/var/tmp` auf N02 gelöscht, `/var/tmp/r4test` (nicht von mir) unberührt. Produktionscontainer (9 Stück) durchgehend `healthy`, `ollama-m60-gpu11` ohne geladenes Modell wie vorher. `~/bonsai-port/repo`, `/opt/deployment/ollama/fork/repo` nicht angefasst, nichts gepusht.

## Dateien

`scripts/` (Skripte und Rohdaten): `run.sh`, `runb*.sh`, `gen.py`, `stress.py`, `long.py`, `bon.sh`, `stress.sh`, `long.sh`, `Modelfile`, Logs `bon.log`, `stress.log`, `long.log`, Ausgaben `out*.json`.
