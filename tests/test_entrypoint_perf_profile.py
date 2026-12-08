"""OLLAMA_PERF_PROFILE=max picks the measured best switches per GPU class and never overrides what the operator set."""
import os
import re
import subprocess
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'ollama-entrypoint.sh'
VARS = ('LLAMA_ARG_BACKEND_SAMPLING', 'GGML_CUDA_GRAPHS_LEGACY', 'GGML_CUDA_MMVQ_WIDE', 'GGML_CUDA_MMQ_MOE_MAXWELL')


def block():
    text = SCRIPT.read_text()
    m = re.search(r'^# ── Performance profile.*?(?=^echo "\[entrypoint\] Effective GPU config:")', text, re.S | re.M)
    assert m, 'performance profile block missing in ollama-entrypoint.sh'
    return m.group(0)


def run(env):
    e = {'PATH': os.environ['PATH'], **env}
    tail = '\n' + '\n'.join(f'echo "{v}=${{{v}:-unset}}"' for v in VARS)
    out = subprocess.run(['bash', '-c', block() + tail], env=e, capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    return dict(l.split('=', 1) for l in out[-len(VARS):])


class PerfProfile(unittest.TestCase):
    def test_off_by_default(self):
        self.assertEqual(set(run({'OLLAMA_PERF_PROFILE_CC': '5.0'}).values()), {'unset'})

    def test_m10(self):
        r = run({'OLLAMA_PERF_PROFILE': 'max', 'OLLAMA_PERF_PROFILE_CC': '5.0,5.0,5.0,5.0'})
        self.assertEqual((r['GGML_CUDA_MMVQ_WIDE'], r['GGML_CUDA_MMQ_MOE_MAXWELL'], r['GGML_CUDA_GRAPHS_LEGACY'], r['LLAMA_ARG_BACKEND_SAMPLING']), ('1', '0', '1', '1'))

    def test_m60(self):
        r = run({'OLLAMA_PERF_PROFILE': 'max', 'OLLAMA_PERF_PROFILE_CC': '5.2,5.2'})
        self.assertEqual((r['GGML_CUDA_MMVQ_WIDE'], r['GGML_CUDA_MMQ_MOE_MAXWELL'], r['GGML_CUDA_GRAPHS_LEGACY']), ('0', '1', '1'))

    def test_mixed_maxwell_gets_no_maxwell_switch(self):
        r = run({'OLLAMA_PERF_PROFILE': 'max', 'OLLAMA_PERF_PROFILE_CC': '5.0,5.2'})
        self.assertEqual((r['GGML_CUDA_MMVQ_WIDE'], r['GGML_CUDA_MMQ_MOE_MAXWELL']), ('unset', 'unset'))

    def test_rtx_only_sampling(self):
        r = run({'OLLAMA_PERF_PROFILE': 'max', 'OLLAMA_PERF_PROFILE_CC': '7.5,8.6'})
        self.assertEqual((r['LLAMA_ARG_BACKEND_SAMPLING'], r['GGML_CUDA_GRAPHS_LEGACY'], r['GGML_CUDA_MMVQ_WIDE']), ('1', 'unset', 'unset'))

    def test_operator_value_wins(self):
        r = run({'OLLAMA_PERF_PROFILE': 'max', 'OLLAMA_PERF_PROFILE_CC': '5.0', 'GGML_CUDA_MMVQ_WIDE': '0', 'LLAMA_ARG_BACKEND_SAMPLING': '0'})
        self.assertEqual((r['GGML_CUDA_MMVQ_WIDE'], r['LLAMA_ARG_BACKEND_SAMPLING']), ('0', '0'))


if __name__ == '__main__':
    unittest.main()
