import importlib.util
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('adaptive', ROOT/'scripts/bench-adaptive.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class Stream(unittest.TestCase):
    def test_metadata_not_first_token(self):
        chunks = [{'message': {}}, {'message': {'content': 'Hallo'}},
                  {'done': True, 'message': {'content': '!'}, 'eval_count': 4, 'eval_duration': 500000000}]
        with patch.object(bench.turns.time, 'monotonic', side_effect=[2, 3]):
            text, rec = bench.turns.read_stream(map(json.dumps, chunks), 1)
        self.assertEqual((text, rec['ttft_s'], rec['wall_s'], rec['decode_tps']), ('Hallo!', 1, 2, 8))
        self.assertEqual(bench.turns.summarise([rec])['median_ttft_s'], 1)

    def test_missing_final_or_error(self):
        for line in ['{"error":"OOM"}', '{"message":{"content":"partial"}}']:
            with self.assertRaises(RuntimeError):
                bench.turns.read_stream([line], 0)

    def test_empty_message(self):
        text, rec = bench.turns.read_stream(['', '{"done":true}'], 0)
        self.assertEqual(text, '')
        self.assertIsNone(rec['ttft_s'])


class Calibration(unittest.TestCase):
    def test_thresholds(self):
        row = dict(output='yes', prompt_eval_count=1000, eval_count=256, ttft_s=2, decode_tps=100, prefill_tps=100)
        def passed(**changes):
            return bench.evaluate([[row, dict(row, **changes)]]*5)['passed']
        self.assertFalse(passed())
        self.assertTrue(passed(decode_tps=105))
        self.assertTrue(passed(prefill_tps=110))
        self.assertFalse(passed(prefill_tps=110, ttft_s=2.1))
        self.assertFalse(passed(prefill_tps=110, decode_tps=97))
        self.assertFalse(passed(prefill_tps=110, output='no'))
        self.assertFalse(passed(prefill_tps=110, eval_count=255))
        with self.assertRaises(ValueError):
            bench.evaluate([])

    def test_paired_prompts_and_order(self):
        cfg = dict(Model='m', Digest='test', Build='image', Context=8192, KV='f16', Parallel=1,
                   Baseline=dict(Port=1, GPUs=['GPU-a'], Env={}),
                   Candidate=dict(Port=2, GPUs=['GPU-a'], Env={'GGML_CUDA_M60_MMVQ':'1'}))
        calls = []
        def sample(config, runner, prompt):
            calls.append((runner['Port'], prompt))
            return dict(output='yes', prompt_eval_count=100, eval_count=32, ttft_s=2,
                        decode_tps=runner['Port']*10, prefill_tps=70)
        with patch.object(bench, 'sample', sample):
            report = bench.compare(cfg, 5, 1)
        self.assertEqual([x[0] for x in calls[2:6]], [1,2,2,1])
        self.assertEqual([x[1] for x in calls[2::2]], [x[1] for x in calls[3::2]])
        self.assertEqual(len(set(x[1] for x in calls[2:])), 5)
        self.assertEqual(report['Runs'][1]['Decode'], 20)
        self.assertEqual([row['PromptTokens'] for row in report['Runs']], [2048, 2048])
        with patch.object(bench, 'sample', sample):
            report = bench.compare(dict(cfg, PromptTokens=512), 5, 1)
        self.assertEqual([row['PromptTokens'] for row in report['Runs']], [512, 512])
        for invalid in [True, -1, 0, '512', 8192]:
            with self.assertRaisesRegex(ValueError, 'PromptTokens'):
                bench.compare(dict(cfg, PromptTokens=invalid), 5, 1)


class Runtime(unittest.TestCase):
    def run_cache(self, **env):
        body = (ROOT/'scripts/ollama-entrypoint.sh').read_text()
        block = body[body.index('# Map the optional'):body.index('# ── Performance profile')]
        return subprocess.run(['bash','-eu','-c',block+'echo "${LLAMA_ARG_MOE_CACHE_MIB-unset} ${LLAMA_ARG_MOE_CACHE_CPU_SHARE-unset}"'],
                              env={'PATH': os.environ['PATH'], **env}, text=True, capture_output=True)

    def test_experts(self):
        self.assertEqual(self.run_cache().stdout.strip(), 'unset unset')
        self.assertEqual(self.run_cache(OLLAMA_EXPERT_CACHE_MB='512').stdout.strip(), '512 0.5')
        self.assertEqual(self.run_cache(OLLAMA_EXPERT_CACHE_MB='512', LLAMA_ARG_MOE_CACHE_MIB='256').stdout.strip(), '256 unset')
        self.assertEqual(self.run_cache(OLLAMA_EXPERT_CACHE_MB='512', LLAMA_ARG_MOE_CACHE_CPU_SHARE='1').stdout.strip(), '512 1')
        self.assertEqual(self.run_cache(OLLAMA_EXPERT_CACHE_MB='512', OLLAMA_LLAMA_SERVER_ARGS='--moe-cache-mib 64').stdout.strip(), 'unset unset')
        self.assertEqual(self.run_cache(OLLAMA_EXPERT_CACHE_MB='-1').returncode, 2)

    def test_image_wiring(self):
        for path in (ROOT/'dockerfiles').glob('Dockerfile.cuda*'):
            text = path.read_text()
            self.assertIn('ARG ADAPTIVE_GPU=OFF', text)
            self.assertLess(text.index('patches /tmp/perf'), text.index('cmake --build build/'))
            self.assertLess(text.index('patch-ollama-minimal-gpus.py /src'), text.index('patch-adaptive.py /src'))
            self.assertIn("grep -qxE 'b13085|b13494' LLAMA_CPP_VERSION", text)
            self.assertIn('COPY patches/perf-b13494 /tmp/perf-b13494', text)

class Integration(unittest.TestCase):
    def test_build_matrix_does_not_replace_release_tags(self):
        body = '''docker() { echo "$*"; }
export -f docker
ADAPTIVE_IMAGE= ADAPTIVE_GPU=ON bash scripts/build-local.sh all
'''
        p = subprocess.run(['bash','-c',body], cwd=ROOT, capture_output=True, text=True, check=True)
        builds = [line for line in p.stdout.splitlines() if line.startswith('build ')]
        self.assertEqual(len(builds), 3)
        for line in builds:
            self.assertIn('ADAPTIVE_GPU=ON', line)
            self.assertIn('GGML_CUDA_FA=ON', line)
            self.assertIn('BONSAI=OFF' if 'cuda11' in line else 'BONSAI=ON', line)
            self.assertIn('-t ollama-perf:', line)
            self.assertNotIn('latest', line)

        v2 = subprocess.run(['bash', '-c', body.replace('ADAPTIVE_IMAGE=', 'ADAPTIVE_IMAGE=ollama-perf-v2')],
                            cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(v2.stdout, p.stdout.replace('ollama-perf', 'ollama-perf-v2'))

    def test_http_metrics_and_digest_guard(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['content-length'])))
                self.send_response(200 if payload['stream'] and self.path == '/api/chat' else 400)
                self.end_headers()
                self.wfile.write(b'{"message":{"content":"yes"}}\n')
                self.wfile.write(b'{"done":true,"eval_count":32,"eval_duration":2000000000,'
                                 b'"prompt_eval_count":64,"prompt_eval_duration":500000000}\n')

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"models":[{"digest":"abc","context_length":4096,"size":80,"size_vram":64}]}')

        cfg = dict(Context=4096, Parallel=1, Model='test', Digest='abc')
        with HTTPServer(('127.0.0.1', 0), Endpoint) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                runner = dict(Port=server.server_port)
                result = bench.sample(cfg, runner, 'test')
                self.assertEqual(result['prefill_tps'], 128)
                self.assertEqual(result['decode_tps'], 16)
                self.assertEqual(result['vram_bytes'], 64)
                with self.assertRaises(ValueError):
                    bench.sample(dict(cfg, Digest='stale'), runner, 'test')
            finally:
                server.shutdown()
                thread.join()
