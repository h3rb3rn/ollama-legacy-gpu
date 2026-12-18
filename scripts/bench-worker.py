#!/usr/bin/env python3
"""Measure a named Ollama worker, one request at a time. Never replace a different loaded model."""
import argparse
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import time
import urllib.request

spec = importlib.util.spec_from_file_location('turns', Path(__file__).with_name('bench-agent-turns.py'))
turns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(turns)


def run(args):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(path):
        with opener.open(args.url + '/api/' + path, timeout=15) as stream:
            return json.load(stream)

    def state():
        models = get('ps')['models']
        if any(m['name'] != args.model or (args.ctx and m['context_length'] != args.ctx) for m in models):
            raise RuntimeError('Another model or context is resident, skipping this instance')
        return models

    before = state()
    data = dict(start=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                version=get('version')['version'], model=args.model, seed=args.seed,
                context_requested=args.ctx, words=args.words, port=args.url.rsplit(':', 1)[-1],
                resident=bool(before), tokens=args.tokens, requests=[])
    if not any(m['name'] == args.model for m in get('tags')['models']):
        raise RuntimeError('missing model')

    def submit(body):
        if not before or args.short_lease:
            body['keep_alive'] = '2m'
        request = urllib.request.Request(args.url + '/api/chat', data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        start = time.monotonic()
        with opener.open(request, timeout=600) as stream:
            return turns.read_stream(stream, start)

    for i in range(args.repeats + 1):
        state()
        rng = random.Random(args.seed + i)
        words = ' '.join(rng.choice(turns.VOCAB) for _ in range(args.words if i else 16))
        prompt = (f'{rng.getrandbits(64):016x} Write a Python program including documentation, examples and tests '
                  'to count the following words and sort by frequency. Return code only.\n' + words)
        opts = dict(temperature=0, seed=1, num_predict=args.tokens if i else 8)
        if args.ctx:
            opts['num_ctx'] = args.ctx
        body = dict(model=args.model, messages=[dict(role='user', content=prompt)],
                    stream=True, think=False, options=opts)
        answer, row = submit(body)
        if not row['eval_duration'] or not row['prompt_eval_duration'] or not answer:
            raise RuntimeError(f'incomplete metrics in run {i}: {row}')
        loaded, = state()
        for k in ('digest', 'context_length', 'size', 'size_vram'):
            if data.setdefault(k, loaded[k]) != loaded[k]:
                raise RuntimeError('runner changed during test')
        row.update(output_hash=hashlib.sha256(answer.encode()).hexdigest(),
                   prefill_tps=row['prompt_eval_count'] * 1e9 / row['prompt_eval_duration'])
        if i and args.followup:
            body['messages'].extend([dict(role='assistant', content=answer),
                                     dict(role='user', content='Add a regression test for duplicate keys.')])
            body['options']['num_predict'] = 16
            reply, follow = submit(body)
            if not reply or not follow['eval_count']:
                raise RuntimeError('missing follow-up output')
            row['followup'] = follow
            state()
        if i:
            data['requests'].append(row)
        else:
            data['warmup'] = row
        print(args.url, i, *(round(row[k], 3) for k in ('ttft_s', 'prefill_tps', 'decode_tps')), flush=True)
        if i == args.repeats:
            data['median'] = {k: statistics.median(r[k] for r in data['requests'])
                              for k in ('ttft_s','prefill_tps','decode_tps','wall_s')}
            if args.followup:
                data['median']['followup_ttft_s'] = statistics.median(
                    r['followup']['ttft_s'] for r in data['requests'])
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('url')
    p.add_argument('model')
    p.add_argument('out', type=Path)
    p.add_argument('--ctx', type=int)
    p.add_argument('--seed', type=int, default=19001)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--words', type=int, default=384)
    p.add_argument('--tokens', type=int, default=64)
    p.add_argument('--followup', action='store_true')
    p.add_argument('--short-lease', action='store_true', help='Keep this test model for two minutes')
    run(p.parse_args())
