package server

import (
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
	"os"
	"path/filepath"
	"testing"
)

func perfGPUs() []ml.DeviceInfo {
	return []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"}, FilterID: "GPU-a", FreeMemory: 8 << 30},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "1"}, FilterID: "GPU-b", FreeMemory: 8 << 30},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "2"}, FilterID: "GPU-c", FreeMemory: 8 << 30},
	}
}

func TestAdaptiveMeasured(t *testing.T) {
	t.Setenv("OLLAMA_PERF_BUILD", "test")
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "f16")
	row := perfRun{Build: "test", KV: "f16", Digest: "m", Context: 4096, Parallel: 1, Samples: 5, TTFT: 1, Decode: 25, GPUs: []string{"GPU-a", "GPU-c"}}
	fast := row
	fast.GPUs = []string{"GPU-a", "GPU-b", "GPU-c"}
	fast.Decode = 40
	table := perfTable{Runs: []perfRun{row, fast}}
	pick := func() int {
		got, _ := table.pick(perfGPUs(), []uint64{5, 5, 5}, 10, "m", 4096, 1, -1)
		return len(got)
	}
	if pick() != 3 {
		t.Fatal("faster three-GPU set lost")
	}
	table.Runs[1].Samples = 4
	if pick() != 2 {
		t.Fatal("under-sampled run admitted")
	}
	table.Runs[0].Env = map[string]string{"CUDA_VISIBLE_DEVICES": "1"}
	if pick() != 0 {
		t.Fatal("unsupported setting admitted")
	}
	table.Runs[0].Env = map[string]string{"GGML_CUDA_M60_MMVQ": "1"}
	t.Setenv("GGML_CUDA_M60_MMVQ", "0")
	if pick() != 0 {
		t.Fatal("explicit override ignored")
	}
	table.Runs[0].Env = nil
	for _, bad := range []func(*perfRun){
		func(r *perfRun) { r.Digest = "other" }, func(r *perfRun) { r.Build = "other" },
		func(r *perfRun) { r.KV = "q4_0" }, func(r *perfRun) { r.Parallel = 2 },
		func(r *perfRun) { r.Context = 8192 }, func(r *perfRun) { r.GPUs = []string{"GPU-b"} },
		func(r *perfRun) { r.GPUs = []string{"GPU-c", "GPU-a"} },
	} {
		table.Runs[0] = row
		bad(&table.Runs[0])
		if pick() != 0 {
			t.Fatalf("accepted stale or invalid row: %+v", table.Runs[0])
		}
	}
}

func TestAdaptiveLinks(t *testing.T) {
	path := filepath.Join(t.TempDir(), "perf.json")
	t.Setenv("OLLAMA_PERF_TABLE", path)
	t.Setenv("OLLAMA_SCHED_TOPOLOGY", "1")
	t.Setenv("OLLAMA_SCHED_MINIMAL", "true")
	t.Setenv("OLLAMA_SCHED_SPREAD", "false")
	opts := api.Options{}
	opts.NumGPU = -1
	pick := func() string {
		got, _ := adaptivePlacement(ml.SystemInfo{}, perfGPUs(), 6<<30, opts, "m", 1)
		return ml.GetDevicesEnv(got)["CUDA_VISIBLE_DEVICES"]
	}
	if pick() != "" {
		t.Fatal("missing table")
	}
	for _, data := range []string{"{", `{"Links":{"GPU-a":{"GPU-b":0.1}}}`} {
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		if pick() != "" {
			t.Fatal("incomplete or broken table")
		}
	}
	data := `{"Links":{"GPU-a":{"GPU-b":100,"GPU-c":5},"GPU-b":{"GPU-a":9,"GPU-c":8},"GPU-c":{"GPU-a":5,"GPU-b":6}}}`
	if err := os.WriteFile(path, []byte(data), 0600); err != nil {
		t.Fatal(err)
	}
	if got := pick(); got != "GPU-a,GPU-c" {
		t.Fatal("unexpected mapping", got)
	}
	opts.MainGPU = new(int)
	if pick() != "" {
		t.Fatal("main_gpu ignored")
	}
	opts.MainGPU = nil
	t.Setenv("OLLAMA_SCHED_SPREAD", "1")
	if pick() != "" {
		t.Fatal("spread ignored")
	}
}

func TestAdaptiveWorkload(t *testing.T) {
	t.Setenv("OLLAMA_PERF_BUILD", "test")
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "f16")
	t.Setenv("OLLAMA_PERF_PROMPT_TOKENS", "512")
	t.Setenv("OLLAMA_PERF_REPLY_TOKENS", "request")
	short := perfRun{Build: "test", KV: "f16", Digest: "m", Context: 4096, Parallel: 1, Samples: 5, PromptTokens: 512, TTFT: 0.1, Decode: 10, GPUs: []string{"GPU-a"}}
	long := short
	long.TTFT, long.Decode, long.GPUs = 2, 100, []string{"GPU-b"}
	legacy := short
	legacy.PromptTokens, legacy.Decode, legacy.GPUs = 0, 200, []string{"GPU-c"}
	table := perfTable{Runs: []perfRun{legacy, short, long}}
	check := func(n int, want string) {
		t.Helper()
		got, _ := table.pick(perfGPUs(), []uint64{5, 5, 5}, 4, "m", 4096, 1, n)
		if id := ml.GetDevicesEnv(got)["CUDA_VISIBLE_DEVICES"]; id != want {
			t.Fatalf("predict %d: got %q, want %q", n, id, want)
		}
	}
	check(1, "GPU-a")
	check(16, "GPU-a")
	check(256, "GPU-b")
	check(-1, "GPU-b")
	t.Setenv("OLLAMA_PERF_REPLY_TOKENS", "8")
	check(256, "GPU-a")
	t.Setenv("OLLAMA_PERF_REPLY_TOKENS", "0")
	check(256, "")
	t.Setenv("OLLAMA_PERF_REPLY_TOKENS", "")
	for _, value := range []string{"4096", "invalid", "2048", "-1"} {
		t.Setenv("OLLAMA_PERF_PROMPT_TOKENS", value)
		check(1, "")
	}
	t.Setenv("OLLAMA_PERF_PROMPT_TOKENS", "")
	check(1, "GPU-c")
}
