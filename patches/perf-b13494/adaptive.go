package server

import (
	"encoding/json"
	"io"
	"log/slog"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

// A profile describes one measured runner. Keep the parent process environment
// untouched, including when unrelated runners load concurrently.
type perfRun struct {
	Digest, Build, KV          string
	Context, Parallel, Samples int
	GPUs                       []string
	PromptTokens               int
	TTFT, Decode               float64
	Env                        map[string]string
}
type perfTable struct {
	Runs []perfRun
	// Measured microseconds for 16 KiB plus 8 MiB in the selected transport.
	Links map[string]map[string]float64
}

func (r perfRun) compatible() bool {
	if r.Samples < 5 || r.TTFT <= 0 || r.Decode <= 0 || r.KV == "" || r.KV != os.Getenv("OLLAMA_KV_CACHE_TYPE") ||
		r.Build == "" || r.Build != os.Getenv("OLLAMA_PERF_BUILD") {
		return false
	}
	for k, v := range r.Env {
		switch k {
		case "GGML_CUDA_GRAPHS_LEGACY", "GGML_CUDA_MMQ_MOE_MAXWELL", "GGML_CUDA_M60_MMVQ",
			"GGML_CUDA_KEPLER_MMVQ", "GGML_CUDA_AMPERE_INT8_PREFILL", "GGML_CUDA_AMPERE_GDN_MMA",
			"GGML_CUDA_PTQ1_MULTI", "LLAMA_ARG_BACKEND_SAMPLING", "OLLAMA_GPU_CHECKPOINTS", "OLLAMA_EXPERT_HITS_FIRST":
			if v != "0" && v != "1" {
				return false
			}
		case "GGML_CUDA_MMQ_MOE_MAXWELL_MIN_NE11":
			if !slices.Contains([]string{"8", "16", "32", "64", "128", "256", "512"}, v) {
				return false
			}
		default:
			return false
		}
		if existing, ok := os.LookupEnv(k); ok && existing != v {
			return false
		}
	}
	return true
}

// Ollama renumbers devices after filtering. The runner UUID survives in FilterID.
func perfUUID(g ml.DeviceInfo) string {
	if g.FilterID != "" {
		return g.FilterID
	}
	return g.ID
}

func adaptivePlacement(info ml.SystemInfo, gpus []ml.DeviceInfo, needed uint64, opts api.Options, digest string, parallel int) ([]ml.DeviceInfo, map[string]string) {
	adaptive := os.Getenv("OLLAMA_PERF_PROFILE") == "adaptive"
	topo := os.Getenv("OLLAMA_SCHED_TOPOLOGY") == "1"
	if (!adaptive && !topo) || opts.MainGPU != nil || opts.NumGPU >= 0 || envconfig.SchedSpread() ||
		!envconfig.SchedMinimal(true) || needed == 0 || len(gpus) == 0 || len(gpus) > 12 ||
		os.Getenv("OLLAMA_RPC_SERVERS") != "" || os.Getenv("OLLAMA_NUM_GPU") != "" {
		return nil, nil
	}
	path := os.Getenv("OLLAMA_PERF_TABLE")
	if path == "" {
		path = "/etc/ollama/perf.json"
	}
	f, err := os.Open(path)
	if err != nil {
		slog.Warn("performance table unavailable", "error", err)
		return nil, nil
	}
	defer f.Close()
	var t perfTable
	raw, err := io.ReadAll(io.LimitReader(f, 1<<20+1))
	if err != nil || len(raw) > 1<<20 || json.Unmarshal(raw, &t) != nil {
		slog.Warn("invalid performance table", "path", path)
		return nil, nil
	}
	capacity := make([]uint64, len(gpus))
	seen := map[string]bool{}
	for i, g := range gpus {
		if g.Library != "CUDA" || !strings.HasPrefix(perfUUID(g), "GPU-") || seen[perfUUID(g)] {
			return nil, nil
		}
		seen[perfUUID(g)] = true
		free := availableMemoryForGPU(info, g)
		reserve := envconfig.GpuOverhead() + max(g.MinimumMemory(), uint64(fewestGPUsReserve))
		if free > reserve {
			pct := uint64(80)
			if llm.LlamaServerFlashAttention([]ml.DeviceInfo{g}) == ml.FlashAttentionDisabled {
				pct = 60
			}
			capacity[i] = (free - reserve) / 100 * pct
		}
	}
	if !adaptive {
		t.Runs = nil
	}
	if !topo {
		t.Links = nil
	}
	return t.pick(gpus, capacity, needed, digest, opts.NumCtx, parallel, opts.NumPredict)
}

// A zero prompt class denotes legacy rows without a calibration length.
// Never compare their first-token latencies with a labelled workload.
func perfWorkload(predict, context int) (reply, prompt int, ok bool) {
	reply = 256
	switch value := os.Getenv("OLLAMA_PERF_REPLY_TOKENS"); value {
	case "":
	case "request":
		if predict > 0 {
			reply = predict
		}
	default:
		n, err := strconv.Atoi(value)
		if err != nil || n < 1 {
			return 0, 0, false
		}
		reply = n
	}
	if value := os.Getenv("OLLAMA_PERF_PROMPT_TOKENS"); value != "" {
		n, err := strconv.Atoi(value)
		if err != nil || n < 1 || n >= context {
			return 0, 0, false
		}
		prompt = n
	}
	if context <= 0 {
		return 0, 0, false
	}
	return min(reply, context-prompt), prompt, true
}

func (t perfTable) pick(gpus []ml.DeviceInfo, capacity []uint64, needed uint64, digest string, context, parallel, predict int) ([]ml.DeviceInfo, map[string]string) {
	var best []ml.DeviceInfo
	var env map[string]string
	fastest := math.Inf(1)
	// Only the request loading the runner influences placement. A resident
	// runner keeps its devices and caches across subsequent requests.
	reply, prompt, ok := perfWorkload(predict, context)
	if !ok {
		t.Runs = nil
	}
	for _, r := range t.Runs {
		if r.PromptTokens != prompt {
			continue
		}
		if r.Digest == "" || r.Digest != digest || r.Context != context || r.Parallel != parallel || !r.compatible() {
			continue
		}
		var total uint64
		var subset []ml.DeviceInfo
		for i, g := range gpus {
			if len(subset) < len(r.GPUs) && perfUUID(g) == r.GPUs[len(subset)] && capacity[i] > 0 {
				total += capacity[i]
				subset = append(subset, g)
			}
		}
		cost := r.TTFT + float64(reply-1)/r.Decode
		if total >= needed && len(subset) == len(r.GPUs) && cost < fastest {
			best, fastest, env = subset, cost, r.Env
		}
	}
	if best != nil {
		if env == nil {
			env = map[string]string{}
		}
		return best, env
	}
	if len(t.Links) == 0 {
		return nil, nil
	}
	// Compare complete directed paths of the minimum feasible cardinality.
	// A missing measurement must not make an unmeasured link look free.
	ordered := slices.Clone(capacity)
	slices.Sort(ordered)
	count := 0
	var total uint64
	for count < len(ordered) && total < needed {
		count++
		total += ordered[len(ordered)-count]
	}
	if count < 2 || count >= len(gpus) {
		return nil, nil
	}
	for mask := 1; mask < 1<<len(gpus); mask++ {
		total = 0
		subset := make([]ml.DeviceInfo, 0, count)
		for i, g := range gpus {
			if mask&(1<<i) != 0 {
				total += capacity[i]
				subset = append(subset, g)
			}
		}
		if len(subset) != count || total < needed {
			continue
		}
		cost := 0.0
		for i, g := range subset {
			next := subset[(i+1)%count]
			us := t.Links[perfUUID(g)][perfUUID(next)]
			if us <= 0 {
				return nil, nil
			}
			cost += us
		}
		if cost < fastest {
			best, fastest = subset, cost
		}
	}
	if best == nil {
		return nil, nil
	}
	return best, map[string]string{}
}
