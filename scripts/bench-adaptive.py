#!/usr/bin/env python3
"""Compare two already-isolated, local Ollama runners. Never start, stop or reconfigure services."""
import argparse
import hashlib
import importlib.util
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path

spec = importlib.util.spec_from_file_location('turns', Path(__file__).with_name('bench-agent-turns.py'))
turns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(turns)


def request(port, endpoint, body=None):
    if not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError('invalid port')
    req = urllib.request.Request(f'http://127.0.0.1:{port}/api/{endpoint}',
                                 data=json.dumps(body).encode() if body else None,
                                 headers={'Content-Type': 'application/json'})
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as response:
        if body:
            return turns.read_stream(response, started)
        return json.load(response)


def sample(config, runner, prompt):
    opts = dict(temperature=0, seed=1, num_predict=256, num_ctx=config['Context'])
    answer, rec = request(runner['Port'], 'chat', dict(model=config['Model'], stream=True, think=False,
                           messages=[dict(role='user', content=prompt)], options=opts))
    loaded = request(runner['Port'], 'ps')['models']
    if len(loaded) != 1 or loaded[0]['digest'] != config['Digest']:
        raise ValueError('expected one model with the configured digest')
    m = loaded[0]
    if m.get('context_length') not in (config['Context'], config['Context'] * config['Parallel']):
        raise ValueError('context changed or unavailable')
    if rec['ttft_s'] is None or rec['eval_count'] < 16 or not rec['decode_tps'] or not rec['prompt_eval_duration']:
        raise ValueError('short or incomplete stream')
    rec['output'] = hashlib.sha256(answer.encode()).hexdigest()
    rec['prefill_tps'] = rec['prompt_eval_count'] * 1e9 / rec['prompt_eval_duration']
    rec['model_bytes'] = m['size']
    rec['vram_bytes'] = m['size_vram']
    return rec


def evaluate(pairs):
    if len(pairs) < 5:
        raise ValueError('five paired trials required')
    scores = []
    for side in range(2):
        scores.append({key: statistics.median(p[side][key] for p in pairs)
                       for key in ('ttft_s', 'decode_tps', 'prefill_tps')})
    base, test = scores
    ratios = {key: test[key]/base[key] for key in test}
    equal = all(a['output'] == b['output'] and a['eval_count'] == b['eval_count'] and
                a['prompt_eval_count'] == b['prompt_eval_count'] for a, b in pairs)
    gain = ratios['decode_tps'] >= 1.05 or ratios['prefill_tps'] >= 1.10
    stable = ratios['ttft_s'] <= 1.02 and min(ratios['decode_tps'], ratios['prefill_tps']) >= .98
    return dict(medians=scores, ratios=ratios, equal=equal, passed=equal and gain and stable)


def compare(config, count, seed):
    prompt_tokens = config.get('PromptTokens', 2048)
    if type(prompt_tokens) is not int or not 0 < prompt_tokens < config['Context']:
        raise ValueError('PromptTokens must be a positive integer below Context')
    runners = [config['Baseline'], config['Candidate']]
    if runners[0]['Port'] == runners[1]['Port'] or count < 5:
        raise ValueError('use separate ports and at least five pairs')
    for runner in runners:
        sample(config, runner, 'Write a short essay on CUDA memory hierarchy.')
    pairs = []
    for i in range(count):
        rng = random.Random(seed+i)
        # Unique early prefix per pair. A and B have independent prompt caches.
        prompt = (f'{rng.getrandbits(96):024x}\nWrite a detailed Python tutorial using the following vocabulary:\n'
                  + turns.words(rng, prompt_tokens))
        pair = [None, None]
        for j in ([1, 0] if i % 2 else [0, 1]):
            pair[j] = sample(config, runners[j], prompt)
        pairs.append(pair)
    result = evaluate(pairs)
    rows = []
    for runner, metrics in zip(runners, result['medians']):
        row = {k: config[k] for k in ('Build', 'Digest', 'KV', 'Context', 'Parallel')}
        row.update(PromptTokens=prompt_tokens, GPUs=runner['GPUs'], Env=runner['Env'], Samples=count,
                   TTFT=metrics['ttft_s'], Decode=metrics['decode_tps'])
        rows.append(row)
    result.update(pairs=pairs, config=config, seed=seed, Runs=rows if result['passed'] else [])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pairs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=time.time_ns())
    args = parser.parse_args()
    report = compare(json.loads(args.config.read_text()), args.pairs, args.seed)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report['ratios'], 'pass' if report['passed'] else 'reject')
    raise SystemExit(0 if report['passed'] else 1)
