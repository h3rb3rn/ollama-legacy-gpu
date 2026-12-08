# Backend-Sampling auf Tesla M10 (4 Chips): Ursache und Fix

Image `ghcr.io/h3rb3rn/ollama-legacy@sha256:42e4e0af...`, llama.cpp b12651, N04, Chips 7-10 (4x M10), `GGML_CUDA_GRAPHS_LEGACY=1`, FA, KV q4_0, ctx 8192.
Messung: llama-server aus dem Image direkt, `backend_sampling` pro Request umgeschaltet (gleicher Prozess, gleiche Last), 150 Token, 2 Läufe pro Konfiguration. Zusätzlich Ollama-Container (Produktions-Env) mit `bench.py`. Rohdaten in `data/`, Skripte in `scripts/`.

## Kurzfassung

1. **Der gemeldete Fall (-12 %, bench.py, temperature 0, Standardkette top-k 40) ließ sich mit dem Image nicht reproduzieren.** `bench.py` gpt-oss:20b, 4x M10, Produktions-Env: BS aus 10.71 / 10.30, BS an 11.10 / 11.09 tok/s (+5 %). Auch mit `bstest.py` (greedy, default, k40/p0.9, json, stop) ist BS an 0..+9 % schneller. Die Absolutwerte 6.94/6.12 liegen deutlich unter dem, was ich auf diesen vier Chips sehe (10.3-11.1). Ein Dev-Build der ggml-cuda ohne `GGML_CUDA_GRAPHS_LEGACY`-Patch liefert genau diese Größenordnung (BS aus 7.4, BS an 6.5-6.8, also ebenfalls -8 %). Verdacht: die ursprüngliche Messung lief mit einer Bibliothek ohne legacy CUDA Graphs oder mit anderer Last; das konnte ich nicht klären.
2. **Reproduziert und erklärt ist ein verwandter Fall: Sampler-Kette ohne Top-k** (`top_k=0`, z. B. nur `top_p`, nur `min_p` oder volle Verteilung). Dort bricht BS an auf M10 ein:

| gpt-oss:20b, 4x M10 | BS aus | BS an (Image) | BS an (mit Fix 018) |
|---|---|---|---|
| top_k=0, top_p=0.9, T=0.8 | 9.86 / 10.02 | **7.57 / 7.55 (-24 %)** | 9.82 / 9.52 (-5 %) |
| top_k=0, min_p=0.05 | 10.37 / 10.48 | 10.12 / 10.26 (-3 %) | 10.0 / 10.07 (-3 %) |
| top_k=0, volle Verteilung | 9.86 / 10.06 | 9.93 / 9.99 | 10.04 / 10.19 |
| qwen3.5:9b, top_k=0, top_p=0.9 | 7.73 / 7.87 | **5.64 / 5.66 (-27 %)** | 7.40 / 7.24 (-5 %) |
| qwen3.6:35b, top_k=0, top_p=0.9 | 12.06 / 12.04 | **8.03 / 7.99 (-34 %)** | 10.96 / 10.87 (-9 %) |

Mit Top-k (Ollama-Standard 40 und alle Werte bis 20000) ist BS an auf M10 gleich schnell oder schneller (+0..+9 %).

## Ursache (nvprof, 2x150 Token gpt-oss:20b, top_k=0 top_p=0.9)

`nvprof` (CUDA 12.0.1, aus dem Builder-Image, in den Container gemountet) auf `llama-server`:

| Kernel / Kopie | BS an | BS aus |
|---|---|---|
| `k_get_rows_float<float,float>` | **9423 ms** (8547 Aufrufe, max 32.6 ms) | 54 ms |
| `memcpy DtoH` | 3374 ms (2448) | 1141 ms (1548) |
| cub radix sort (argsort), softmax, cumsum, scan, Rest des Samplers | zusammen ca. 0.4 s | 0 |

Das sind rund 31 ms pro Token (Token-Zeit 97 -> 133 ms) und erklärt den Einbruch vollständig. Quelle: Der Backend-Top-p-Sampler (`llama_sampler_top_p_backend_apply`) sortiert die 201k Logits per `ggml_argsort` und holt sie mit `ggml_get_rows` auf einer `(1 x n_vocab)`-Matrix in Sortierreihenfolge. Der CUDA-Kernel `k_get_rows_float` startet pro Zeile einen Block mit 256 Threads (`grid = ne10 = 201088 Blöcke`, `ne00 = 1`), also 201k Blöcke mit je einem arbeitenden Thread. Ein M10-Chip hat 5 SMs; das dauert ~31 ms pro Aufruf (auf RTX mit 28-60 SMs ein Bruchteil). Die eigentliche Sortierung (cub radix sort, ca. 0.6 ms) und Softmax/Cumsum (ca. 0.3 ms) sind dagegen unauffällig.

Mit Top-k vor Top-p (Standardkette) sortiert Top-p nur k Elemente, deshalb tritt das Problem dort nicht auf. Der Stock-Sweep zeigt es trotzdem schon bei sehr großem k: top_k=20000: BS aus 10.32 / 10.41, BS an 9.78 / 9.75 (-6 %).

Zweiter, kleinerer Anteil bei Ketten ohne Top-k: Die vollen 201k Kandidaten und Logits (2x ca. 0.8 MB) werden pro Token zum Host kopiert (+7 ms/Token DtoH unter nvprof). Das bleibt auch nach Fix 018 und erklärt die restlichen -3..-9 %.

Warum qwen3.5:9b (vocab 248k) ±0 % zeigte und qwen3.6 +6 %: Ihre Standard-Requests liefen mit Top-k > 0. Mit `top_k=0` sind sie genauso betroffen (siehe Tabelle). Das Vokabular ist nicht die Ursache, sondern das Fehlen von Top-k.

## Fix

Zwei kleine Patches (`~/bonsai-port/wt-bs`, Kopie von `base` plus Änderungen; `repo` und `base` unverändert, nichts gepusht):

* `018-getrows-narrow-rows.patch` (`ggml/src/ggml-cuda/getrows.cu`): neuer Kernel `k_get_rows_float_narrow` für `ne00 <= 8 && ne10 >= 1024`, ein Thread pro Zeile statt ein Block pro Zeile. Wirkt für alle Modelle und GPUs (getestet nur M10, aber die Semantik ist unverändert). nvprof danach: `k_get_rows_float` 9423 -> 57 ms, neuer Kernel 27 ms für 300 Token. Entscheidung: `top_k=0, top_p=0.9` 7.57 -> 9.7 tok/s.
* `019-backend-sampling-wide-chain-host.patch` (`common/sampling.cpp/.h`, `tools/server/server-context.cpp`): `common_sampler_backend_sampling_ok()`; der Server nutzt BS nur für Greedy oder Ketten mit `top_k > 0`. Ketten ohne Top-k laufen auf dem Host, also exakt wie BS aus (Gate erfüllt per Konstruktion). `LLAMA_BACKEND_SAMPLING_WIDE=1` schaltet das ab. Der Patch ist übersetzt (libllama-common, server-context.cpp.o), aber nicht im Container gelaufen; sein Effekt entspricht `backend_sampling:false` je Request, das ich gemessen habe (Spalte "BS aus").

Die Bibliothek für 018 wurde mit der Image-Toolchain (CUDA 12.0.1, sm_50/52, `GGML_CUDA_PEER_MAX_BATCH_SIZE=512`, dem Legacy-Graphs-Patch aus `repo/scripts/patch-llama-cuda-graphs-legacy.py`, ohne NCCL) gebaut und als `libggml-cuda.so` in das Image gemountet (`build-ggml-cuda.sh`). Kontrolle: Mit dieser Bibliothek und BS aus stimmen die Werte mit dem Image überein (gpt-oss 10.2 / 10.73 gegen 10.39 / 10.64).

## Gate: kein Modell langsamer als BS aus (4x M10, 2 Läufe, tok/s)

Fix 018 allein (Tabelle `data/patched-*.txt` gegen `data/stock-*.txt`): Alle Ketten mit Top-k und Greedy sind mit BS an gleich schnell oder schneller als BS aus; die Ketten ohne Top-k liegen mit 018 allein noch 3-9 % unter BS aus. Erst Patch 019 schließt das Gate für diese Fälle, indem sie auf dem Host bleiben.

| Modell / Kette | BS aus | BS an (018) | Politik 018+019 |
|---|---|---|---|
| gpt-oss:20b greedy | 10.20 / 10.73 | 10.81 / 11.07 | BS an (+5 %) |
| gpt-oss:20b k40 p0.95 | 10.72 / 10.39 | 10.61 / 11.15 | BS an (+2 %) |
| gpt-oss:20b k=0 p0.9 / minp / voll | 10.0 / 10.3, 10.3 / 10.2, 10.2 / 9.9 | 9.8 / 9.5, 10.0 / 10.1, 10.0 / 10.2 | Host = BS aus |
| qwen3.5:9b greedy | 8.11 / 7.89 | 8.41 / 8.47 | BS an (+4 %) |
| qwen3.5:9b k40 p0.95 | 7.90 / 8.05 | 8.25 / 8.24 | BS an (+3 %) |
| qwen3.5:9b k=0 (p0.9 / minp / voll) | 7.67 / 8.02 / 7.86 | 7.40 / 7.62 / 7.58 | Host = BS aus |
| qwen3.6:35b greedy | 12.93 / 12.75 | 14.11 / 13.75 | BS an (+8 %) |
| qwen3.6:35b k40 p0.95 | 12.54 / 12.48 | 13.24 / 13.25 | BS an (+6 %) |
| qwen3.6:35b k=0 (p0.9 / minp / voll) | 12.04 / 12.44 / 12.12 | 10.96 / 11.66 / 11.69 | Host = BS aus |
| gpt-oss:20b top_k 100 / 1000 / 4000 / 20000, p0.95 | 10.6-10.7 / 10.3-10.6 / 10.2-10.6 / 10.4 | 10.8-11.1 / 10.6-11.1 / 10.5-11.2 / 10.5-10.8 | BS an |

Messrauschen: etwa +-3 % (M10-Taktrampe); Werte unter 3 % Unterschied sind nicht belastbar.

## Ausgabe-Identität

Alle Konfigurationen (greedy, Top-k, Top-p, Min-p, volle Verteilung, mit festem Seed) liefern für BS aus, BS an (Image) und BS an (Fix) denselben md5 der 150 Token (z. B. gpt-oss greedy `6010a0`, k0/p0.9 `a8b98d`, qwen3.6 greedy `b94886`). Sampling mit Seed ist demnach auch bitidentisch zwischen Host- und Backend-Sampler. Im Ollama-Pfad schwankt der md5 bei temperature 0 zwischen zwei identischen Läufen (z. B. `860c66` / `6d6b8f`), unabhängig von BS; im llama-server-Pfad mit `cache_prompt=false` ist er stabil. Auffällig: `top_k=40, top_p=1.0, temperature=1.0, seed=1` über Ollama ergibt mit BS an wechselnde md5 (`3b7f36` / `0cdfc4`), mit BS aus `17da16`; nicht weiter untersucht (nicht Teil des Fix).

## Empfehlung

* Sofort ohne Rebuild: `LLAMA_ARG_BACKEND_SAMPLING=1` kann auf M10 bleiben, solange Clients `top_k > 0` senden (Ollama-Standard 40). Clients, die `top_k=0` schicken (z. B. mit nur top_p), laufen mit BS an bis zu 34 % langsamer. Für solche Clients: BS pro Modell/Host aus, oder Top-k > 0 erzwingen.
* Mit Rebuild: Patch 018 (kleine, risikoarme Verbesserung, nützt auch RTX/M60 bei großen k) und 019 (Host-Sampling für Ketten ohne Top-k). Beide vor dem Merge noch auf M60 und RTX gegenprüfen; dort habe ich nicht gemessen (Hardware-Vorgabe).
* Die -12 % aus der Ausgangsmessung bleiben unerklärt (siehe Punkt 1); falls sie mit einem anderen Client oder Build entstanden, bitte mit `top_k` des Clients und `GGML_CUDA_GRAPHS_LEGACY` abgleichen.

## Aufräumen

Testcontainer (`mx`, `sw`, `ls1`, `pr1`, `v*`, `p*`, `bs*`) und `~/bs-m10-test` auf N04 entfernt, Build-Verzeichnisse lokal gelöscht (`~/bonsai-port/wt-bs` bleibt als Patch-Quelle). `ollama-m10` lief durchgehend (healthy, v0.40.18); sein Modell (qwen3.6:35b) ist entladen und muss nicht neu geladen werden. Andere GPUs unberührt. Nichts gepusht.
