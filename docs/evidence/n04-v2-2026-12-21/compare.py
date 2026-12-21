"""Summarize measured warm runs, rejecting mismatched models or test parameters."""
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
for port in (11434, 11435, 11436, 11442, "n02"):
    def read(stage):
        result = json.loads((root / f'{stage}-{port}.json').read_text())
        assert len(result['requests']) == 5
        for key in ('ttft_s', 'prefill_tps', 'decode_tps', 'wall_s'):
            assert result['median'][key] == median(r[key] for r in result['requests'])
        return result

    base = read('base')
    if port == "n02":
        m10 = json.loads((root / 'v2-11436.json').read_text())
        for key in ('digest', 'context_length', 'seed', 'tokens', 'words'):
            assert base[key] == m10[key], key
    for stage in ('v2', 'serial', 'repeat'):
        if stage != 'v2' and not (root / f'{stage}-{port}.json').exists():
            continue
        test = read(stage)
        for key in ('digest', 'context_length', 'model', 'port', 'tokens', 'words'):
            assert base[key] == test[key], (port, key)
        print(port, stage, test['model'], test['context_length'])
        if stage != 'repeat':
            assert base['seed'] == test['seed']
            pairs = list(zip(base['requests'], test['requests']))
            print('hash matches', sum(x['output_hash'] == y['output_hash'] for x, y in pairs))
            print('token count matches', sum(x['eval_count'] == y['eval_count'] for x, y in pairs))
            for key in base['median']:
                old, new = base['median'][key], test['median'][key]
                print(key, f'{old:.3f} -> {new:.3f} ({100*(new/old-1):+.1f}%)')
        else:
            print('separate seed', test['seed'], test['median'])
        for run in (base, test):
            print('prompt counts', [x['prompt_eval_count'] for x in run['requests']],
                  'VRAM', run['size_vram'], '/', run['size'])
