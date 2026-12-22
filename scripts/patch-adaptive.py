"""Install per-runner placement after the fork's minimal GPU and dynamic pool patches."""
from pathlib import Path
import sys


def patch(root, source):
    files = [root / name for name in ('server/sched.go', 'llm/server.go', 'llm/llama_server.go')]
    sched, config, runner = [p.read_text() for p in files]
    target = root / 'server/adaptive.go'
    if target.exists():
        if target.read_bytes() == source.read_bytes() and all('PlacementEnv' in p.read_text() for p in files):
            return
        raise SystemExit('adaptive: conflicting installation')

    def replace(src, old, new):
        if src.count(old) != 1:
            raise SystemExit('adaptive: missing or ambiguous anchor ' + old)
        return src.replace(old, new)

    original = 'loadGpus, launchOpts = selectLlamaServerPlacement(systemInfo, gpus, predicted+modelFileSize(req.model.ProjectorPaths...), req.opts)'
    sched = replace(sched, original, '''perfDigest := req.model.ManifestDigest
            if perfDigest == "" { perfDigest = req.model.Digest }
            placement, placementEnv := adaptivePlacement(systemInfo, gpus, predicted+modelFileSize(req.model.ProjectorPaths...), req.opts, perfDigest, numParallel)
            if placementEnv == nil {
                '''+original+'''
            } else {
                loadGpus, launchOpts = placement, req.opts
                if len(placement) == 1 {
                    loadGpus, launchOpts = singleLlamaServerGPUPlacement(placement[0], req.opts)
                }
                slog.Info("measured GPU placement", "devices", ml.GetDevicesEnv(loadGpus)["CUDA_VISIBLE_DEVICES"], "settings", placementEnv)
            }''')
    a = 'config := llamaServerConfigForModel(req.model)'
    sched = replace(sched, a, a+'\n            config.PlacementEnv = placementEnv')
    a = 'type LlamaServerConfig struct {'
    config = replace(config, a, a+'\n    PlacementEnv map[string]string')
    a = 'if _parentVis != "" && _childVis != "" && len(launch.gpus) < strings.Count(_parentVis, ",")+1 {'
    runner = replace(runner, a, '''if launch.config.PlacementEnv != nil {
        if launch.extraEnvs == nil { launch.extraEnvs = make(map[string]string) }
        for key, value := range launch.config.PlacementEnv {
            if _, set := os.LookupEnv(key); !set { launch.extraEnvs[key] = value }
        }
    }
    if launch.config.PlacementEnv != nil || ('''+a[3:-2]+''') {''')
    for p, text in zip(files, (sched,config,runner)):
        p.write_text(text)
    target.write_bytes(source.read_bytes())


if __name__ == '__main__':
    patch(Path(sys.argv[1]), Path(sys.argv[2]))
