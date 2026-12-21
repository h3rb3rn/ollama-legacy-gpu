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

# --- llama.cpp >= b13269: the cuBLAS path moved to ggml-cuda/mm.cu and is split into a
# --- dispatcher (ggml_cuda_mul_mat_cublas) and a templated GEMM (ggml_cuda_mul_mat_cublas_impl).
MM_FORCE_ANCHOR = '''    // if the GEMM writes another type than dst, it writes a temporary tensor that is then converted into dst;'''
MM_FORCE_NEW = '''    // kepler legacy cuBLAS: only the F32 path exists below CC 5.0
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500) {
        compute_type = GGML_TYPE_F32;
    }

''' + MM_FORCE_ANCHOR

MM_BRANCH_OLD = '''    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm('''
MM_BRANCH_NEW = '''    if (compute_type == GGML_TYPE_F32 && GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[ctx.device].cc) &&
            ggml_cuda_info().devices[ctx.device].cc < 500) {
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
    } else if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm('''


def patch_mm(source: str) -> str:
    if MARK in source:
        return source
    if source.count(MM_FORCE_ANCHOR) != 1 or source.count(MM_BRANCH_OLD) != 1:
        raise SystemExit("patch-llama-kepler-cublas: mm.cu anchors not found, llama.cpp changed")
    return source.replace(MM_FORCE_ANCHOR, MM_FORCE_NEW, 1).replace(MM_BRANCH_OLD, MM_BRANCH_NEW, 1)


def main() -> None:
    root = Path(sys.argv[1])
    done = 0
    for path in sorted(root.rglob("ggml-cuda/ggml-cuda.cu")) + sorted(root.rglob("ggml-cuda/mm.cu")):
        text = path.read_text()
        if "static void ggml_cuda_mul_mat_cublas(" in text and path.name == "ggml-cuda.cu":
            path.write_text(patch(text))
        elif "ggml_cuda_mul_mat_cublas_impl" in text and path.name == "mm.cu":
            path.write_text(patch_mm(text))
        else:
            continue
        done += 1
        print(f"patch-llama-kepler-cublas: {path}")
    if not done:
        raise SystemExit("patch-llama-kepler-cublas: cuBLAS matmul source not found")


if __name__ == "__main__":
    main()
