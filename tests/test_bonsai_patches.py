"""Guards for the Bonsai (Prism PQ2_0/PTQ1_0) patch series applied to Ollama's llama.cpp."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'patch-llama-bonsai.py'
BONSAI = ROOT / 'patches' / 'bonsai'
SERIES = BONSAI / 'llama'
MARKER = Path('ggml/src/ggml-cuda/ggml-cuda.cu')


def make_tree(root, text):
    tree = Path(root) / 'build' / 'llama-server-cuda_v12' / '_deps' / 'llama_cpp-src'
    (tree / MARKER).parent.mkdir(parents=True)
    (tree / MARKER).write_text(text)
    return tree


def write_patch(directory, name, old, new):
    (directory / name).write_text(
        '--- a/ggml/src/ggml-cuda/ggml-cuda.cu\n'
        '+++ b/ggml/src/ggml-cuda/ggml-cuda.cu\n'
        '@@ -1,3 +1,3 @@\n'
        ' line one\n'
        f'-{old}\n'
        f'+{new}\n'
        ' line three\n')


def run(root, patches):
    return subprocess.run([sys.executable, str(SCRIPT), str(root), '--patches', str(patches)],
                          capture_output=True, text=True, timeout=30)


class BonsaiPatchSeries(unittest.TestCase):
    def test_series_files_are_unified_diffs_in_order(self):
        names = sorted(p.name for p in SERIES.glob('*.patch'))
        self.assertEqual(names, ['001-types.patch', '002-cpu.patch', '003-cuda.patch', '004-mmq-ptq-lanes.patch', '005-maxwell-planar.patch', '006-cublas-slabs.patch', '007-maxwell-dp4a-multicol.patch', '008-ptq-pair-tables.patch', '009-maxwell-prefill-gemm.patch', '010-ptq1-mmvq-geometry.patch', '011-ptq1-balanced-vecdot.patch', '012-ptq1-four-rows.patch', '013-maxwell-mmvq-two-rows.patch', '014-ptq1-pt-activations.patch', '015-maxwell-ptq1-generic-decode.patch', '016-maxwell-block-layout-gemm.patch', '017-pq2-r4.patch', '018-getrows-narrow-rows.patch', '019-backend-sampling-wide-chain-host.patch', '020-maxwell-moe-mmq.patch', '021-sched-hash-set-2x.patch', '022-maxwell-wide-kq-mmvq.patch', '023-qwen4exp-qsa-gather.patch'])
        for name in names:
            text = (SERIES / name).read_text()
            self.assertRegex(text, r'(?m)^diff --git a/\S+ b/\S+$', name)
            self.assertNotRegex(text, r'(?m)^<<<<<<<|^>>>>>>>', name)
            self.assertNotIn('/home/', text, name)

    def test_series_only_adds_for_new_types(self):
        # The series must not change stock behaviour: only a handful of removed lines that existed in the
        # stock tree (enum/table terminators, one conversion hook). Lines that an earlier patch of the
        # series itself added may be rewritten by a later layer.
        added = set()
        removed = []
        for patch in sorted(SERIES.glob('*.patch')):
            for line in patch.read_text().splitlines():
                if line.startswith('+') and not line.startswith('+++'):
                    added.add(line[1:])
                elif line.startswith('-') and not line.startswith('---') and line[1:] not in added:
                    removed.append(line)
        self.assertLess(len(removed), 20, removed)

    def test_provenance_has_required_fields(self):
        data = json.loads((BONSAI / 'PROVENANCE.json').read_text())
        for key in ('ollama_version', 'llama_cpp_upstream', 'prism_release', 'prism_commit', 'prism_merge_base', 'model'):
            self.assertIn(key, data)
        self.assertRegex(data['prism_commit'], r'^[0-9a-f]{40}$')
        self.assertRegex(data['llama_cpp_upstream'], r'^b\d+$')

    def test_go_patch_declares_private_tensor_ids(self):
        text = (BONSAI / 'ollama-gguf.patch').read_text()
        for needle in ('TensorTypePQ2_0  TensorType = 142', 'TensorTypePTQ1_0 TensorType = 143',
                       'FileTypePQ2_0       FileType = 141', 'FileTypePTQ1_0      FileType = 143'):
            self.assertIn(needle, text)

    def test_dockerfiles_no_longer_swap_the_source_tree(self):
        for name in ('cuda12-maxwell', 'cuda13-ampere', 'cuda11-kepler'):
            text = (ROOT / 'dockerfiles' / f'Dockerfile.{name}').read_text()
            self.assertNotIn('prepare-bonsai', text, name)
            self.assertNotIn('FETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/src', text, name)
        for name in ('cuda12-maxwell', 'cuda13-ampere'):
            text = (ROOT / 'dockerfiles' / f'Dockerfile.{name}').read_text()
            self.assertIn('patch-llama-bonsai.py /src', text, name)
            # runs before the fork's own llama.cpp patches
            self.assertLess(text.index('patch-llama-bonsai.py /src'), text.index('patch-llama-tier-fitting.py /src'))
        legacy = (ROOT / 'dockerfiles' / 'Dockerfile.cuda11-kepler').read_text()
        self.assertIn('BONSAI=ON is not supported for cuda11-kepler', legacy)


class PatchScriptMechanics(unittest.TestCase):
    def test_applies_is_idempotent_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            patches = tmp / 'patches'
            patches.mkdir()
            write_patch(patches, '001-demo.patch', 'line two', 'line TWO')
            tree = make_tree(tmp / 'src', 'line one\nline two\nline three\n')

            first = run(tmp / 'src', patches)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual((tree / MARKER).read_text(), 'line one\nline TWO\nline three\n')

            again = run(tmp / 'src', patches)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn('already applied', again.stdout)
            self.assertEqual((tree / MARKER).read_text(), 'line one\nline TWO\nline three\n')

            (tree / MARKER).write_text('line one\nsomething else\nline three\n')
            broken = run(tmp / 'src', patches)
            self.assertNotEqual(broken.returncode, 0)
            self.assertEqual((tree / MARKER).read_text(), 'line one\nsomething else\nline three\n')

    def test_missing_tree_or_patches_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            empty = tmp / 'patches'
            empty.mkdir()
            make_tree(tmp / 'src', 'x\n')
            self.assertNotEqual(run(tmp / 'src', empty).returncode, 0)
            write_patch(empty, '001-demo.patch', 'a', 'b')
            self.assertNotEqual(run(tmp / 'nothing', empty).returncode, 0)


if __name__ == '__main__':
    unittest.main()
