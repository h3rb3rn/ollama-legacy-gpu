"""OLLAMA_NUM_PARALLEL defaults to the number of GPUs of the instance (entrypoint), explicit values and the cap win."""
import os
import re
import subprocess
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'ollama-entrypoint.sh'


def block():
    text = SCRIPT.read_text()
    m = re.search(r'^# ── Default parallel slots.*?(?=^echo "\[entrypoint\] Effective GPU config:")', text, re.S | re.M)
    assert m, 'default-parallel block missing in ollama-entrypoint.sh'
    return m.group(0)


def run(env):
    e = {'PATH': os.environ['PATH'], **env}
    out = subprocess.run(['bash', '-c', block() + '\necho "NP=${OLLAMA_NUM_PARALLEL:-unset}"'], env=e, capture_output=True, text=True, timeout=10)
    return out.stdout.strip().splitlines()[-1]


class DefaultParallel(unittest.TestCase):
    def test_gpu_count_is_the_default(self):
        self.assertEqual(run({'CUDA_VISIBLE_DEVICES': 'GPU-a,GPU-b,GPU-c'}), 'NP=3')
        self.assertEqual(run({'CUDA_VISIBLE_DEVICES': '0'}), 'NP=1')

    def test_explicit_value_wins(self):
        self.assertEqual(run({'CUDA_VISIBLE_DEVICES': 'a,b,c', 'OLLAMA_NUM_PARALLEL': '1'}), 'NP=1')

    def test_cap(self):
        self.assertEqual(run({'CUDA_VISIBLE_DEVICES': 'a,b,c,d,e,f', 'OLLAMA_NUM_PARALLEL_CAP': '4'}), 'NP=4')

    def test_no_gpu_leaves_it_unset(self):
        self.assertEqual(run({'CUDA_VISIBLE_DEVICES': '-1'}), 'NP=unset')


if __name__ == '__main__':
    unittest.main()
