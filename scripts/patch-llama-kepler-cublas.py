#!/usr/bin/env python3
"""Kepler (CC 3.x): run dense matmuls through the legacy cuBLAS API (issue #3).

libcublas 11.x has no sm_37 kernels behind the *Ex entry points: cublasGemmEx,
cublasGemmStridedBatchedEx and cublasGemmBatchedEx all return
CUBLAS_STATUS_ARCH_MISMATCH on a Tesla K80, while cublasSgemm works. On NVIDIA
devices below CC 5.0 the compute type is forced to F32 (F16/BF16/quantized
operands are converted by the existing code) and batches are looped over
cublasSgemm. Newer GPUs take the unchanged paths.
"""
import sys
from pathlib import Path

MARK = "kepler legacy cuBLAS"

COMPUTE_OLD = '''    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");'''
COMPUTE_END = '''    switch (compute_type) {'''

BRANCH_OLD = '''    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {'''
BRANCH_NEW = '''    if (compute_type == GGML_TYPE_F32 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500) {
        // kepler legacy cuBLAS: one cublasSgemm per broadcast matrix
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                CUBLAS_CHECK(
                    cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                            ne01, ne11, ne10,
                            (const float *) alpha, (const float *) src0_ptr + (i12/r2)*s02 + (i13/r3)*s03, s01,
                                                   (const float *) src1_ptr + i12*s12 + i13*s13, s11,
                            (const float *) beta,  (float *) (dst_ptr + i12*nbd2 + i13*nbd3), ldc));
            }
        }
    } else if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {'''


def patch(source: str) -> str:
    if MARK in source:
        return source
    start = source.index("static void ggml_cuda_mul_mat_cublas(")
    head, body = source[:start], source[start:]
    if head.count(BRANCH_OLD) != 1 or body.count(COMPUTE_OLD) != 1:
        raise SystemExit("patch-llama-kepler-cublas: anchors not found, llama.cpp changed")
    switch_at = body.index(COMPUTE_END, body.index(COMPUTE_OLD))
    body = (body[:switch_at]
            + "    // kepler legacy cuBLAS: only the F32 path exists below CC 5.0\n"
            + "    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500) {\n"
            + "        compute_type = GGML_TYPE_F32;\n"
            + "    }\n\n"
            + body[switch_at:])
    return head.replace(BRANCH_OLD, BRANCH_NEW) + body


def main() -> None:
    files = sorted(Path(sys.argv[1]).rglob("ggml-cuda/ggml-cuda.cu"))
    if not files:
        raise SystemExit("patch-llama-kepler-cublas: ggml-cuda.cu not found")
    for path in files:
        path.write_text(patch(path.read_text()))
        print(f"patch-llama-kepler-cublas: {path}")


if __name__ == "__main__":
    main()
