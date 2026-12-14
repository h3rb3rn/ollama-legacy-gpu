#!/usr/bin/env python3
"""
patch-ollama-minimal-gpus.py — place each model on as few GPUs as it needs.

Upstream Ollama knows only two placements: one GPU if the model fits there, otherwise every GPU. With this patch a
model that does not fit one GPU goes to the smallest number of GPUs that holds it. On by default.

  OLLAMA_SCHED_MINIMAL=0     upstream behaviour
  OLLAMA_SCHED_SPREAD=true   every GPU, as upstream (an explicit operator request wins)

How many: the GPUs with the most free memory decide the count. Which: among sets of that size the newer compute
capability wins, so a mixed pool keeps the fast cards. Per GPU, 2 GiB are set aside and 80 % of the rest is planned for
weights and KV cache (60 % without flash attention, whose compute buffers are much larger). The 2 GiB cover the margin
llama.cpp's fit step keeps free (1 GiB, or the vision projector): a set that misses it gets per-layer overrides, which
turn pipeline parallelism off. If nothing fits, all GPUs are used and llama-server decides what goes to the host,
exactly as before.

Usage: patch-ollama-minimal-gpus.py <ollama source root>   (run after patch-ollama-dynamic-pool.py)
"""
import sys
from pathlib import Path

GUARD = "OLLAMA_SCHED_MINIMAL"

FUNC = '''
// fewestGPUs returns the smallest set of GPUs of one backend group that holds predictedVRAM (OLLAMA_SCHED_MINIMAL).
// The returned devices keep their original order, which fixes the CUDA ordinals of the runner.
// fewestGPUsReserve covers the free-memory target of llama.cpp's fit step. Sets that miss it lose pipeline parallelism.
const fewestGPUsReserve = 2 * format.GibiByte

func fewestGPUs(systemInfo ml.SystemInfo, groups [][]ml.DeviceInfo, predictedVRAM uint64) ([]ml.DeviceInfo, bool) {
	var best []ml.DeviceInfo
	for _, group := range groups {
		usable := func(i int) uint64 {
			gpu := group[i]
			free := availableMemoryForGPU(systemInfo, gpu)
			reserve := envconfig.GpuOverhead() + max(gpu.MinimumMemory(), uint64(fewestGPUsReserve))
			if free <= reserve {
				return 0
			}
			percent := uint64(80)
			if llm.LlamaServerFlashAttention([]ml.DeviceInfo{gpu}) == ml.FlashAttentionDisabled {
				percent = 60
			}
			return (free - reserve) / 100 * percent
		}
		fits := func(indexes []int) bool {
			var total uint64
			for _, i := range indexes {
				total += usable(i)
			}
			return total >= predictedVRAM
		}

		byMemory := make([]int, len(group))
		for i := range byMemory {
			byMemory[i] = i
		}
		slices.SortStableFunc(byMemory, func(a, b int) int { return cmp.Compare(usable(b), usable(a)) })
		bySpeed := slices.Clone(byMemory)
		slices.SortStableFunc(bySpeed, func(a, b int) int {
			return cmp.Or(
				cmp.Compare(group[b].ComputeMajor, group[a].ComputeMajor),
				cmp.Compare(group[b].ComputeMinor, group[a].ComputeMinor),
			)
		})

		// A set of all GPUs is not a reduction: that case stays with the caller.
		for count := 1; count < len(group); count++ {
			if !fits(byMemory[:count]) {
				continue
			}
			chosen := slices.Clone(byMemory[:count])
			if fits(bySpeed[:count]) {
				chosen = slices.Clone(bySpeed[:count])
			}
			if best == nil || count < len(best) {
				slices.Sort(chosen)
				best = make([]ml.DeviceInfo, 0, count)
				for _, i := range chosen {
					best = append(best, group[i])
				}
			}
			break
		}
	}
	return best, best != nil
}
'''

SELECT = '''	if envconfig.SchedMinimal(true) && !envconfig.SchedSpread() && predictedVRAM > 0 {
		if selected, ok := fewestGPUs(systemInfo, groups, predictedVRAM); ok {
			slog.Info("selecting fewest GPUs for llama-server model",
				"gpu_count", len(selected),
				"available_gpu_count", len(gpus),
				"predicted", format.HumanBytes2(predictedVRAM))
			if len(selected) == 1 {
				return singleLlamaServerGPUPlacement(selected[0], launchOpts)
			}
			return selected, launchOpts
		}
	}

'''


def replace_once(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"  minimal-gpus: expected exactly one {what}, found {text.count(old)}")
    return text.replace(old, new, 1)


def patch(root: Path) -> None:
    sched, envcfg = root / "server/sched.go", root / "envconfig/config.go"
    for path in (sched, envcfg):
        if not path.is_file():
            raise SystemExit(f"  minimal-gpus: missing {path}")
    code, env = sched.read_text(), envcfg.read_text()
    if GUARD in code:
        print("  Already patched: minimal GPU placement")
        return

    code = replace_once(code, "	selected := bestGPUGroupByAvailableMemory(systemInfo, groups)\n"
                              "	logSelectedGPUGroup(gpus, selected)\n"
                              "	return selected, launchOpts\n}\n\nfunc singleLlamaServerGPUPlacement(",
                        SELECT + "	selected := bestGPUGroupByAvailableMemory(systemInfo, groups)\n"
                                 "	logSelectedGPUGroup(gpus, selected)\n"
                                 "	return selected, launchOpts\n}\n" + FUNC + "\nfunc singleLlamaServerGPUPlacement(",
                        "final group placement")
    # The vision projector and draft model also need GPU memory; the upstream estimate covers only model and KV cache.
    code = replace_once(code, "loadGpus, launchOpts = selectLlamaServerPlacement(systemInfo, gpus, predicted, req.opts)",
                        "loadGpus, launchOpts = selectLlamaServerPlacement(systemInfo, gpus, predicted+modelFileSize(req.model.ProjectorPaths...), req.opts)",
                        "placement call")
    if '\t"cmp"\n' not in code:
        code = replace_once(code, "import (\n", 'import (\n\t"cmp"\n', "import block")
    env = replace_once(env, '	SchedSpread = Bool("OLLAMA_SCHED_SPREAD")\n',
                       '	SchedSpread = Bool("OLLAMA_SCHED_SPREAD")\n'
                       '	// SchedMinimal places a model on as few GPUs as it needs (on unless set to false).\n'
                       '	SchedMinimal = BoolWithDefault("OLLAMA_SCHED_MINIMAL")\n', "SchedSpread definition")
    env = replace_once(env, '		"OLLAMA_SCHED_SPREAD":',
                       '		"OLLAMA_SCHED_MINIMAL":        {"OLLAMA_SCHED_MINIMAL", SchedMinimal(true), "Place a model on as few GPUs as needed"},\n'
                       '		"OLLAMA_SCHED_SPREAD":', "environment map entry")
    sched.write_text(code)
    envcfg.write_text(env)
    print("  Minimal GPU placement patched (OLLAMA_SCHED_MINIMAL, default on)")


if __name__ == "__main__":
    patch(Path(sys.argv[1] if len(sys.argv) > 1 else "/src"))
