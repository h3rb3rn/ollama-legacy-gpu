"""Regression tests for the live-worker harness with no external network calls."""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('worker', Path(__file__).resolve().parents[1]/'scripts/bench-worker.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class FakeAPI:
    def __init__(self):
        self.bodies = []
        self.resident = []
        self.target = dict(name='demo', context_length=16384, digest='digest', size=700, size_vram=700)

    def open(self, request, timeout):
        if isinstance(request, str):
            info = {'ps': dict(models=self.resident), 'tags': dict(models=[self.target]), 'version': dict(version='v')}
            return io.BytesIO(json.dumps(info[request.split('/')[-1]]).encode())
        self.resident = [self.target]
        body = json.loads(request.data)
        self.bodies.append(body)
        chunks = [dict(message=dict(content='OK')), dict(done=True, eval_duration=1000000000,
                  prompt_eval_duration=2000000000, eval_count=body['options']['num_predict'], prompt_eval_count=64)]
        return io.BytesIO(b'\n'.join(json.dumps(c).encode() for c in chunks))


class Worker(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = argparse.Namespace(model='demo', ctx=16384, words=100, url='http://example.test:11434',
                                       seed=42, repeats=5, tokens=32, short_lease=False, followup=True,
                                       out=Path(tmp.name)/'results.json')
        self.api = FakeAPI()

    def run_bench(self):
        with patch.object(worker.urllib.request, 'build_opener', return_value=self.api):
            worker.run(self.args)

    def test_skip_resident_conflicts(self):
        for other in [dict(name='other'), dict(name='demo',context_length=8192)]:
            self.api.resident = [other]
            with self.assertRaises(RuntimeError):
                self.run_bench()
        self.assertFalse(self.api.bodies)

    def test_warmup_and_followup(self):
        self.run_bench()
        r = json.loads(self.args.out.read_text())
        self.assertEqual(len(self.api.bodies),11)
        self.assertEqual(len(r['requests']),5)
        self.assertEqual(r['warmup']['eval_count'],8)
        self.assertEqual(r['median']['decode_tps'],32)
        self.assertEqual(r['median']['prefill_tps'],32)
        self.assertIn('followup_ttft_s',r['median'])
        self.assertEqual(len(set(b['messages'][0]['content'] for b in self.api.bodies[1::2])),5)
        for start, follow in zip(self.api.bodies[1::2],self.api.bodies[2::2]):
            self.assertEqual(start['messages'][0],follow['messages'][0])
            self.assertEqual(follow['messages'][1],dict(role='assistant',content='OK'))
            self.assertEqual(follow['keep_alive'],'2m')

    def test_resident_lease(self):
        self.api.resident = [self.api.target]
        self.run_bench()
        self.assertFalse(any('keep_alive' in b for b in self.api.bodies))
