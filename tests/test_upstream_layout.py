"""Guards for the llama.cpp layout changes between the b13085 and b13494 pins (Ollama v0.40.22 -> v0.40.25)."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreflightParser(unittest.TestCase):
    def setUp(self):
        self.module = load('preflight-patches')

    def steps(self, text, **args):
        with tempfile.TemporaryDirectory() as root:
            dockerfile = Path(root) / 'Dockerfile'
            dockerfile.write_text(text)
            return [(script, extra) for script, extra, _ in self.module.dockerfile_steps(dockerfile, args)]

    def test_unconditional_steps_keep_their_order(self):
        text = ('RUN python3 /tmp/patch-llama-tier-fitting.py /src\n'
                'RUN python3 /tmp/scripts/patch-llama-kolibri1.py /src\n'
                'COPY scripts/patch-ignored.py /tmp/patch-ignored.py\n')
        self.assertEqual([s for s, _ in self.steps(text)], ['patch-llama-tier-fitting.py', 'patch-llama-kolibri1.py'])

    def test_build_argument_conditions_and_continuations(self):
        text = ('RUN if [ "${BONSAI}" = ON ]; then python3 /tmp/patch-llama-bonsai.py /src \\\n'
                '      --patches /tmp/bonsai-patches/llama --max-layer "${BONSAI_MAX_LAYER}"; fi\n'
                'RUN case "$ADAPTIVE_GPU" in \\\n'
                '      ON) python3 /tmp/patch-llama-bonsai.py /src --patches /tmp/perf ;; \\\n'
                '      OFF) ;; esac\n')
        self.assertEqual(self.steps(text, BONSAI='OFF', ADAPTIVE_GPU='OFF'), [])
        on = self.steps(text, BONSAI='ON', ADAPTIVE_GPU='OFF')
        self.assertEqual(len(on), 1)
        self.assertEqual(on[0][1], ['--patches', str(ROOT / 'patches' / 'bonsai' / 'llama')])  # image paths -> repo
        self.assertEqual(len(self.steps(text, BONSAI='OFF', ADAPTIVE_GPU='ON')), 1)

    def test_every_dockerfile_step_exists(self):
        for variant in self.module.VARIANT_DIR:
            text = (ROOT / 'dockerfiles' / f'Dockerfile.{variant}').read_text()
            dockerfile = ROOT / 'dockerfiles' / f'Dockerfile.{variant}'
            found = list(self.module.dockerfile_steps(dockerfile, {'BONSAI': 'ON', 'ADAPTIVE_GPU': 'ON'}))
            self.assertTrue(found, text[:80])
            for script, _, _ in found:
                self.assertTrue((SCRIPTS / script).is_file(), f'{variant}: {script}')


class Kolibri11Layout(unittest.TestCase):
    def test_bienenelfe_layout_selects_its_own_patch_without_fuzz(self):
        module = load('patch-llama-kolibri11')
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            (base / 'src' / 'models').mkdir(parents=True)
            self.assertEqual(module.select_patch(base, module.PATCH_FILE), (module.PATCH_FILE, 2))
            (base / 'src' / 'models' / 'kolibri1.cpp').write_text('')
            self.assertEqual(module.select_patch(base, module.PATCH_FILE), (module.PATCH_FILE, 2))
            (base / 'src' / 'models' / 'kolibri1.cpp').unlink()
            (base / 'src' / 'models' / 'bienenelfe1.cpp').write_text('')
            self.assertEqual(module.select_patch(base, module.PATCH_FILE), (module.PATCH_FILE_BIENENELFE, 0))
        self.assertTrue(module.PATCH_FILE_BIENENELFE.is_file())


class KeplerCublasLayouts(unittest.TestCase):
    MM = ('static bool ggml_cuda_mul_mat_cublas_impl(int ne12) {\n'
          '    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {\n'
          '        CUBLAS_CHECK(\n'
          '            cublasSgemm(h));\n'
          '    }\n}\n'
          'static bool ggml_cuda_mul_mat_cublas(int a) {\n'
          '    // if the GEMM writes another type than dst, it writes a temporary tensor that is then converted into dst;\n'
          '}\n')

    def test_mm_cu_layout_gets_the_legacy_path_once(self):
        module = load('patch-llama-kepler-cublas')
        patched = module.patch_mm(self.MM)
        self.assertIn('kepler legacy cuBLAS: one cublasSgemm per broadcast matrix', patched)
        self.assertIn('compute_type = GGML_TYPE_F32;', patched)
        self.assertEqual(module.patch_mm(patched), patched)  # idempotent
        with self.assertRaises(SystemExit):
            module.patch_mm('static bool ggml_cuda_mul_mat_cublas() {}\n')  # anchors missing -> fail closed


class TierFittingBufferCheck(unittest.TestCase):
    NEW = ('static void ggml_backend_cuda_buffer_{op}_tensor(ggml_backend_buffer_t b, void * t) {{\n'
           '    ggml_cuda_set_device(ctx->device);\n'
           '#ifdef GGML_USE_HIP\n    if (x) {{\n        return;\n    }}\n#endif // GGML_USE_HIP\n'
           '    CUDA_CHECK(cudaMemcpyAsync(a, b));\n}}\n\n')

    def test_hip_block_between_device_selection_and_copy_is_accepted(self):
        module = load('patch-llama-tier-fitting')
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'ggml-cuda.cu'
            path.write_text(self.NEW.format(op='set') + self.NEW.format(op='get'))
            self.assertTrue(module.patch_ggml_cuda(path))
            # a function that never selects the device must still be refused
            path.write_text(self.NEW.format(op='set').replace('    ggml_cuda_set_device(ctx->device);\n', '') + self.NEW.format(op='get'))
            self.assertFalse(module.patch_ggml_cuda(path))


class DockerfileCopiesPatchFiles(unittest.TestCase):
    def test_every_kolibri11_patch_is_copied_into_every_image(self):
        # the preflight reads patches from the repository, the image build only sees what COPY brings in
        for dockerfile in sorted((ROOT / 'dockerfiles').glob('Dockerfile.cuda*')):
            copied = ' '.join(l for l in dockerfile.read_text().splitlines() if l.startswith('COPY'))
            for patch in (ROOT / 'patches' / 'kolibri11').glob('*.patch'):
                self.assertIn(patch.name, copied, f'{dockerfile.name} does not COPY {patch.name}')


class BonsaiSeriesSelection(unittest.TestCase):
    def test_new_cuda_layout_selects_the_b13494_series(self):
        module = load('patch-llama-bonsai')
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            patches = base / 'llama'
            (base / 'llama-b13494').mkdir()
            patches.mkdir()
            for directory, names in ((patches, ('001-a.patch', '002-b.patch')), (base / 'llama-b13494', ('001-x.patch',))):
                for name in names:
                    (directory / name).write_text('')
            tree = base / 'tree'
            (tree / 'ggml' / 'src' / 'ggml-cuda').mkdir(parents=True)
            self.assertEqual([p.name for p in module.series_for(tree, patches, 999)], ['001-a.patch', '002-b.patch'])
            (tree / module.NEW_LAYOUT_MARKER).write_text('')
            self.assertEqual([p.name for p in module.series_for(tree, patches, 999)], ['001-x.patch'])
            self.assertEqual(module.series_for(tree, patches, 0), [])

    def test_shipped_b13494_series_is_complete_and_ordered(self):
        names = sorted(p.name for p in (ROOT / 'patches' / 'bonsai' / 'llama-b13494').glob('*.patch'))
        # base types (001-003) plus the b13665-applicable Maxwell/perf layers; 006
        # (cublas-slabs) needs the unported maxwell-planar 005 and is left out; the
        # bonsai-codec layers (004/005/007/008/009/011/014/015/016/017) and the
        # M10-only wide-load (022) still need porting to b13665 and are not shipped.
        self.assertEqual([n[:3] for n in names],
                         ['001', '002', '003', '010', '012', '013',
                          '018', '019', '020', '021', '023'])


if __name__ == '__main__':
    unittest.main()
