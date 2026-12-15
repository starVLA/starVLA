"""Lossless autotuned cuBLASLt Linear custom ops (strictly CUBLAS_COMPUTE_32F, no TF32).

Compiles a lightweight pure-C++ PyTorch extension via `/usr/bin/g++` against PyTorch's
bundled `libcublasLt.so.12` (no `nvcc` required) and caches the fastest algorithm among
`cublasLtMatmulAlgoGetHeuristic` candidates and ATen/cuBLAS per `(device, op, dtype, M, K, N)`.

Key properties:
- Strictly `CUBLAS_COMPUTE_32F` (IEEE-754 FP32 for FP32 inputs; FP32-accumulated BF16 for BF16).
  Never uses TF32 or reduced precision.
- Forward fuses bias addition via `CUBLASLT_EPILOGUE_BIAS` (avoiding slow strided `addmm` paths).
- Backward computes `dW = dY^T @ X` and `db = sum(dY, dim=0)` in ONE fused kernel via
  `CUBLASLT_EPILOGUE_BGRADB`, eliminating separate 2-kernel bias-gradient split reductions.
- Monotonic non-regression: benchmarks ATen default alongside cuBLASLt candidates and caches
  whichever is strictly faster for each shape.
- Registered as `torch.library` custom ops with `register_fake` + `register_autograd` so they
  compose natively inside `torch.compile` and `torch.cuda.CUDAGraph`.
"""

import os
import threading
from typing import Optional

import torch
import torch.nn.functional as F

_EXT_LOCK = threading.Lock()
_EXT_MOD = None
_EXT_FAILED = False

_CPP_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <cublasLt.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

struct ShapeKey {
  int device;
  int op_kind;   // 0: fwd_nobias, 1: fwd_bias, 2: dx, 3: dw_nobias, 4: dw_bgrad
  int dtype_id;  // 0: fp32, 1: bf16
  int64_t M;
  int64_t K;
  int64_t N;

  bool operator==(const ShapeKey& o) const {
    return device == o.device && op_kind == o.op_kind && dtype_id == o.dtype_id &&
           M == o.M && K == o.K && N == o.N;
  }
};

struct ShapeKeyHash {
  size_t operator()(const ShapeKey& k) const {
    size_t h = std::hash<int>()(k.device);
    h ^= std::hash<int>()(k.op_kind) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>()(k.dtype_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>()(k.M) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>()(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>()(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

struct PairKey {
  int device;
  int kind;      // 0: bwd(dx||dw), 1: fwd_pair(y1||y2), 2: bwd_pair((dx1+dx2)||(dw1,dw2))
  int dtype_id;
  int extra;     // need_bias for bwd; 0 otherwise
  int64_t M;
  int64_t K;
  int64_t N1;
  int64_t N2;

  bool operator==(const PairKey& o) const {
    return device == o.device && kind == o.kind && dtype_id == o.dtype_id &&
           extra == o.extra && M == o.M && K == o.K && N1 == o.N1 && N2 == o.N2;
  }
};

struct PairKeyHash {
  size_t operator()(const PairKey& k) const {
    size_t h = std::hash<int>()(k.device);
    h ^= std::hash<int>()(k.kind) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>()(k.dtype_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>()(k.extra) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>()(k.M) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>()(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>()(k.N1) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>()(k.N2) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

struct PairPlan {
  bool use_par = false;
  bool use_beta1_acc = false;
};

struct CachedPlan {
  bool use_aten = true;
  cublasLtMatmulAlgo_t algo{};
  size_t ws_size = 0;
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr;
  cublasLtMatrixLayout_t layB = nullptr;
  cublasLtMatrixLayout_t layC = nullptr;
};

struct DevCtx {
  cublasLtHandle_t handle = nullptr;
  torch::Tensor workspace;
  // Auxiliary stream + dedicated handle/workspace for zero-contention 2-stream CUDA Graph concurrency
  bool aux_ready = false;
  cublasLtHandle_t handle_aux = nullptr;
  torch::Tensor workspace_aux;
  c10::optional<c10::cuda::CUDAStream> aux_stream;
  cudaEvent_t ev_fork = nullptr;
  cudaEvent_t ev_join = nullptr;
};

static std::mutex g_mutex;
static std::unordered_map<int, DevCtx> g_dev_ctx;
static std::unordered_map<ShapeKey, CachedPlan, ShapeKeyHash> g_plan_cache;
static std::unordered_map<PairKey, PairPlan, PairKeyHash> g_pair_cache;

static DevCtx& get_dev_ctx(int dev) {
  auto it = g_dev_ctx.find(dev);
  if (it != g_dev_ctx.end()) {
    return it->second;
  }
  c10::cuda::CUDAGuard guard(dev);
  DevCtx ctx;
  TORCH_CHECK(cublasLtCreate(&ctx.handle) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
  ctx.workspace = torch::empty({32 * 1024 * 1024}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, dev));
  auto res = g_dev_ctx.emplace(dev, std::move(ctx));
  return res.first->second;
}

static bool ensure_aux_ctx(DevCtx& ctx, int dev, cudaStream_t cur_stream) {
  if (ctx.aux_ready) {
    return true;
  }
  // Never allocate/init aux stream or cuBLAS handle during active CUDA graph capture
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cur_stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
    return false;
  }
  c10::cuda::CUDAGuard guard(dev);
  if (cublasLtCreate(&ctx.handle_aux) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  ctx.workspace_aux = torch::empty({32 * 1024 * 1024}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, dev));
  ctx.aux_stream = c10::cuda::getStreamFromPool(false, dev);
  cudaEventCreateWithFlags(&ctx.ev_fork, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&ctx.ev_join, cudaEventDisableTiming);
  // Warm up ATen cuBLAS handle on aux_stream once outside capture
  {
    c10::cuda::CUDAStreamGuard sguard(*ctx.aux_stream);
    auto t = torch::empty({16, 16}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, dev));
    auto _ = at::mm(t, t);
  }
  cudaStreamSynchronize(ctx.aux_stream->stream());
  ctx.aux_ready = true;
  return true;
}

static inline bool is_16b_aligned(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

static inline bool is_stream_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) {
    return false;
  }
  return st != cudaStreamCaptureStatusNone;
}

static cudaDataType_t to_cuda_dt(at::ScalarType st) {
  if (st == at::kFloat) return CUDA_R_32F;
  if (st == at::kBFloat16) return CUDA_R_16BF;
  TORCH_CHECK(false, "Unsupported dtype for cublaslt_linear");
}

static int dtype_to_id(at::ScalarType st) {
  if (st == at::kFloat) return 0;
  if (st == at::kBFloat16) return 1;
  return -1;
}

static CachedPlan build_and_tune_plan(
    int dev,
    int op_kind,
    at::ScalarType st,
    int64_t M,
    int64_t K,
    int64_t N,
    const void* ptrA,
    const void* ptrB,
    const void* ptrBias,
    const torch::Tensor& ref_arg0,
    const torch::Tensor& ref_arg1,
    const c10::optional<torch::Tensor>& ref_bias,
    cudaStream_t stream) {
  CachedPlan plan;
  plan.use_aten = true;
  DevCtx& ctx = get_dev_ctx(dev);
  cudaDataType_t cdt = to_cuda_dt(st);

  // Configure column-major descriptors for each op_kind:
  // 0/1: fwd Y[M,N] = X[M,K] @ W[N,K]^T (+ b[N])
  //      col-major: Y^T[N,M] = (W[K,N])^T @ X^T[K,M]  => opA=T, A=(K,N,ld=K); opB=N, B=(K,M,ld=K); C=(N,M,ld=N)
  // 2:   dx  dX[M,K] = dY[M,N] @ W[N,K]
  //      col-major: dX^T[K,M] = W^T[K,N] @ dY^T[N,M]  => opA=N, A=(K,N,ld=K); opB=N, B=(N,M,ld=N); C=(K,M,ld=K)
  // 3/4: dw  dW[N,K] = dY[M,N]^T @ X[M,K] (+ db[N] = sum_M dY)
  //      col-major: dW^T[K,N] = X^T[K,M] @ (dY^T[N,M])^T => opA=N, A=(K,M,ld=K); opB=T, B=(N,M,ld=N); C=(K,N,ld=K)
  cublasOperation_t opA, opB;
  int64_t rA, cA, ldA, rB, cB, ldB, rC, cC, ldC;
  cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
  if (op_kind == 0 || op_kind == 1) {
    opA = CUBLAS_OP_T; rA = K; cA = N; ldA = K;
    opB = CUBLAS_OP_N; rB = K; cB = M; ldB = K;
    rC = N; cC = M; ldC = N;
    if (op_kind == 1) epilogue = CUBLASLT_EPILOGUE_BIAS;
  } else if (op_kind == 2) {
    opA = CUBLAS_OP_N; rA = K; cA = N; ldA = K;
    opB = CUBLAS_OP_N; rB = N; cB = M; ldB = N;
    rC = K; cC = M; ldC = K;
  } else {
    opA = CUBLAS_OP_N; rA = K; cA = M; ldA = K;
    opB = CUBLAS_OP_T; rB = N; cB = M; ldB = N;
    rC = K; cC = N; ldC = K;
    if (op_kind == 4) epilogue = CUBLASLT_EPILOGUE_BGRADB;
  }

  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;

  auto cleanup_desc = [&]() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (desc) cublasLtMatmulDescDestroy(desc);
  };

  if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    return plan;
  }
  int32_t v_opA = static_cast<int32_t>(opA);
  int32_t v_opB = static_cast<int32_t>(opB);
  int32_t v_ep = static_cast<int32_t>(epilogue);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &v_opA, sizeof(v_opA));
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &v_opB, sizeof(v_opB));
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &v_ep, sizeof(v_ep));

  torch::Tensor tmp_db;
  const void* tune_bias_ptr = ptrBias;
  if (op_kind == 4) {
    tmp_db = torch::empty({N}, torch::TensorOptions().dtype(st).device(torch::kCUDA, dev));
    tune_bias_ptr = tmp_db.data_ptr();
  }
  if (op_kind == 1 || op_kind == 4) {
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &tune_bias_ptr, sizeof(tune_bias_ptr));
  }

  if (cublasLtMatrixLayoutCreate(&layA, cdt, rA, cA, ldA) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&layB, cdt, rB, cB, ldB) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&layC, cdt, rC, cC, ldC) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
    cleanup_desc();
    return plan;
  }

  uint64_t max_ws = static_cast<uint64_t>(ctx.workspace.numel());
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

  constexpr int MAX_ALGOS = 16;
  cublasLtMatmulHeuristicResult_t heur[MAX_ALGOS];
  int ret_cnt = 0;
  if (cublasLtMatmulAlgoGetHeuristic(ctx.handle, desc, layA, layB, layC, layC, pref, MAX_ALGOS, heur, &ret_cnt) != CUBLAS_STATUS_SUCCESS ||
      ret_cnt == 0) {
    cleanup_desc();
    return plan;
  }
  cublasLtMatmulPreferenceDestroy(pref);
  pref = nullptr;

  // Allocate temporary output buffer for benchmarking (never mutates caller outputs)
  torch::Tensor tmp_out = torch::empty({cC, rC}, torch::TensorOptions().dtype(st).device(torch::kCUDA, dev));

  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);

  constexpr int WARMUP = 6;
  constexpr int ITERS = 12;

  // Benchmark ATen baseline (after GPU clock warmup!)
  // Note: for op_kind==1 (fwd+bias), time at::mm + add since torch.compile decomposes addmm into mm+bias.
  auto run_aten = [&]() {
    if (op_kind == 0) {
      auto _ = at::mm(ref_arg0, ref_arg1.t());
    } else if (op_kind == 1) {
      auto _ = at::mm(ref_arg0, ref_arg1.t()).add_(*ref_bias);
    } else if (op_kind == 2) {
      auto _ = at::mm(ref_arg0, ref_arg1);
    } else if (op_kind == 3) {
      auto _ = at::mm(ref_arg0.t(), ref_arg1);
    } else {
      auto _dw = at::mm(ref_arg0.t(), ref_arg1);
      auto _db = ref_arg0.sum(0);
    }
  };
  for (int i = 0; i < WARMUP + 4; ++i) run_aten();
  cudaEventRecord(ev0, stream);
  for (int i = 0; i < ITERS; ++i) run_aten();
  cudaEventRecord(ev1, stream);
  cudaEventSynchronize(ev1);
  float aten_ms = std::numeric_limits<float>::max();
  cudaEventElapsedTime(&aten_ms, ev0, ev1);

  // Benchmark cublasLt candidates (skip non-deterministic atomic INPLACE split-K)
  float alpha = 1.0f, beta = 0.0f;
  float best_ms = aten_ms;
  int best_idx = -1;
  for (int i = 0; i < ret_cnt; ++i) {
    if (heur[i].state != CUBLAS_STATUS_SUCCESS || heur[i].workspaceSize > max_ws) continue;
    uint32_t red_scheme = 0;
    size_t red_sz = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(
            &heur[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
            &red_scheme, sizeof(red_scheme), &red_sz) == CUBLAS_STATUS_SUCCESS &&
        red_scheme == CUBLASLT_REDUCTION_SCHEME_INPLACE) {
      continue;
    }
    auto rc = cublasLtMatmul(
        ctx.handle, desc, &alpha,
        ptrA, layA, ptrB, layB, &beta,
        tmp_out.data_ptr(), layC, tmp_out.data_ptr(), layC,
        &heur[i].algo, ctx.workspace.data_ptr(), max_ws, stream);
    if (rc != CUBLAS_STATUS_SUCCESS) continue;
    for (int w = 0; w < WARMUP; ++w) {
      cublasLtMatmul(
          ctx.handle, desc, &alpha,
          ptrA, layA, ptrB, layB, &beta,
          tmp_out.data_ptr(), layC, tmp_out.data_ptr(), layC,
          &heur[i].algo, ctx.workspace.data_ptr(), max_ws, stream);
    }
    cudaEventRecord(ev0, stream);
    for (int it = 0; it < ITERS; ++it) {
      cublasLtMatmul(
          ctx.handle, desc, &alpha,
          ptrA, layA, ptrB, layB, &beta,
          tmp_out.data_ptr(), layC, tmp_out.data_ptr(), layC,
          &heur[i].algo, ctx.workspace.data_ptr(), max_ws, stream);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms = std::numeric_limits<float>::max();
    cudaEventElapsedTime(&ms, ev0, ev1);
    if (ms < best_ms) {
      best_ms = ms;
      best_idx = i;
    }
  }

  // Head-to-head confirmation re-check against warm ATen to eliminate any clock-ramp bias
  if (best_idx >= 0) {
    for (int i = 0; i < 4; ++i) run_aten();
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < ITERS; ++i) run_aten();
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float aten_ms2 = std::numeric_limits<float>::max();
    cudaEventElapsedTime(&aten_ms2, ev0, ev1);
    if (best_ms >= aten_ms2 * 0.995f) {
      best_idx = -1;
    }
  }

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);

  if (best_idx >= 0) {
    plan.use_aten = false;
    plan.algo = heur[best_idx].algo;
    plan.ws_size = heur[best_idx].workspaceSize;
    plan.desc = desc;
    plan.layA = layA;
    plan.layB = layB;
    plan.layC = layC;
  } else {
    cleanup_desc();
    plan.use_aten = true;
  }
  return plan;
}

static const CachedPlan* lookup_or_tune(
    const ShapeKey& key,
    at::ScalarType st,
    const void* ptrA,
    const void* ptrB,
    const void* ptrBias,
    const torch::Tensor& ref_arg0,
    const torch::Tensor& ref_arg1,
    const c10::optional<torch::Tensor>& ref_bias,
    cudaStream_t stream) {
  {
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
      return &it->second;
    }
  }
  if (is_stream_capturing(stream)) {
    return nullptr;  // never sync during CUDA graph capture on uncached shape
  }
  CachedPlan plan = build_and_tune_plan(
      key.device, key.op_kind, st, key.M, key.K, key.N,
      ptrA, ptrB, ptrBias, ref_arg0, ref_arg1, ref_bias, stream);
  std::lock_guard<std::mutex> lk(g_mutex);
  auto res = g_plan_cache.emplace(key, std::move(plan));
  return &res.first->second;
}

torch::Tensor cublaslt_fwd_cuda(
    const torch::Tensor& x_in,
    const torch::Tensor& w_in,
    const c10::optional<torch::Tensor>& bias_opt) {
  auto x = x_in.contiguous();
  auto w = w_in.contiguous();
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  c10::optional<torch::Tensor> bias_c;
  if (has_bias) bias_c = bias_opt->contiguous();

  int dt_id = dtype_to_id(x.scalar_type());
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = w.size(0);
  if (dt_id < 0 || w.scalar_type() != x.scalar_type() || M == 0 || K == 0 || N == 0 ||
      !is_16b_aligned(x.data_ptr()) || !is_16b_aligned(w.data_ptr()) ||
      (has_bias && (bias_c->scalar_type() != x.scalar_type() || !is_16b_aligned(bias_c->data_ptr())))) {
    return has_bias ? at::addmm(*bias_c, x, w.t()) : at::mm(x, w.t());
  }

  int dev = x.device().index();
  c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  ShapeKey key{dev, has_bias ? 1 : 0, dt_id, M, K, N};
  const void* bptr = has_bias ? bias_c->data_ptr() : nullptr;

  const CachedPlan* plan = lookup_or_tune(key, x.scalar_type(), w.data_ptr(), x.data_ptr(), bptr, x, w, bias_c, stream);
  if (!plan || plan->use_aten) {
    return has_bias ? at::mm(x, w.t()).add_(*bias_c) : at::mm(x, w.t());
  }

  auto out = torch::empty({M, N}, x.options());
  DevCtx& ctx = get_dev_ctx(dev);
  if (has_bias) {
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bptr, sizeof(bptr));
  }
  float alpha = 1.0f, beta = 0.0f;
  auto rc = cublasLtMatmul(
      ctx.handle, plan->desc, &alpha,
      w.data_ptr(), plan->layA,
      x.data_ptr(), plan->layB,
      &beta,
      out.data_ptr(), plan->layC,
      out.data_ptr(), plan->layC,
      &plan->algo, ctx.workspace.data_ptr(), ctx.workspace.numel(), stream);
  if (rc != CUBLAS_STATUS_SUCCESS) {
    return has_bias ? at::addmm(*bias_c, x, w.t()) : at::mm(x, w.t());
  }
  return out;
}

torch::Tensor cublaslt_dx_cuda(
    const torch::Tensor& dy_in,
    const torch::Tensor& w_in) {
  auto dy = dy_in.contiguous();
  auto w = w_in.contiguous();
  int dt_id = dtype_to_id(dy.scalar_type());
  const int64_t M = dy.size(0);
  const int64_t N = dy.size(1);
  const int64_t K = w.size(1);
  if (dt_id < 0 || w.scalar_type() != dy.scalar_type() || M == 0 || K == 0 || N == 0 ||
      !is_16b_aligned(dy.data_ptr()) || !is_16b_aligned(w.data_ptr())) {
    return at::mm(dy, w);
  }

  int dev = dy.device().index();
  c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  ShapeKey key{dev, 2, dt_id, M, K, N};

  const CachedPlan* plan = lookup_or_tune(key, dy.scalar_type(), w.data_ptr(), dy.data_ptr(), nullptr, dy, w, c10::nullopt, stream);
  if (!plan || plan->use_aten) {
    return at::mm(dy, w);
  }

  auto dx = torch::empty({M, K}, dy.options());
  DevCtx& ctx = get_dev_ctx(dev);
  float alpha = 1.0f, beta = 0.0f;
  auto rc = cublasLtMatmul(
      ctx.handle, plan->desc, &alpha,
      w.data_ptr(), plan->layA,
      dy.data_ptr(), plan->layB,
      &beta,
      dx.data_ptr(), plan->layC,
      dx.data_ptr(), plan->layC,
      &plan->algo, ctx.workspace.data_ptr(), ctx.workspace.numel(), stream);
  if (rc != CUBLAS_STATUS_SUCCESS) {
    return at::mm(dy, w);
  }
  return dx;
}

std::tuple<torch::Tensor, torch::Tensor> cublaslt_dw_bgrad_cuda(
    const torch::Tensor& dy_in,
    const torch::Tensor& x_in,
    bool need_bias) {
  auto dy = dy_in.contiguous();
  auto x = x_in.contiguous();
  int dt_id = dtype_to_id(dy.scalar_type());
  const int64_t M = dy.size(0);
  const int64_t N = dy.size(1);
  const int64_t K = x.size(1);
  if (dt_id < 0 || x.scalar_type() != dy.scalar_type() || M == 0 || K == 0 || N == 0 ||
      !is_16b_aligned(dy.data_ptr()) || !is_16b_aligned(x.data_ptr())) {
    auto dw = at::mm(dy.t(), x);
    auto db = need_bias ? dy.sum(0) : torch::empty({0}, dy.options());
    return std::make_tuple(dw, db);
  }

  int dev = dy.device().index();
  c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  ShapeKey key{dev, need_bias ? 4 : 3, dt_id, M, K, N};

  const CachedPlan* plan = lookup_or_tune(key, dy.scalar_type(), x.data_ptr(), dy.data_ptr(), nullptr, dy, x, c10::nullopt, stream);
  if (!plan || plan->use_aten) {
    auto dw = at::mm(dy.t(), x);
    auto db = need_bias ? dy.sum(0) : torch::empty({0}, dy.options());
    return std::make_tuple(dw, db);
  }

  auto dw = torch::empty({N, K}, dy.options());
  auto db = need_bias ? torch::empty({N}, dy.options()) : torch::empty({0}, dy.options());
  DevCtx& ctx = get_dev_ctx(dev);
  if (need_bias) {
    const void* db_ptr = db.data_ptr();
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &db_ptr, sizeof(db_ptr));
  }
  float alpha = 1.0f, beta = 0.0f;
  auto rc = cublasLtMatmul(
      ctx.handle, plan->desc, &alpha,
      x.data_ptr(), plan->layA,
      dy.data_ptr(), plan->layB,
      &beta,
      dw.data_ptr(), plan->layC,
      dw.data_ptr(), plan->layC,
      &plan->algo, ctx.workspace.data_ptr(), ctx.workspace.numel(), stream);
  if (rc != CUBLAS_STATUS_SUCCESS) {
    auto dw_f = at::mm(dy.t(), x);
    auto db_f = need_bias ? dy.sum(0) : torch::empty({0}, dy.options());
    return std::make_tuple(dw_f, db_f);
  }
  return std::make_tuple(dw, db);
}

torch::Tensor cublaslt_dw_cuda(
    const torch::Tensor& dy_in,
    const torch::Tensor& x_in) {
  auto dy = dy_in.contiguous();
  auto x = x_in.contiguous();
  int dt_id = dtype_to_id(dy.scalar_type());
  const int64_t M = dy.size(0);
  const int64_t N = dy.size(1);
  const int64_t K = x.size(1);
  if (dt_id < 0 || x.scalar_type() != dy.scalar_type() || M == 0 || K == 0 || N == 0 ||
      !is_16b_aligned(dy.data_ptr()) || !is_16b_aligned(x.data_ptr())) {
    return at::mm(dy.t(), x);
  }

  int dev = dy.device().index();
  c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  ShapeKey key{dev, 3, dt_id, M, K, N};

  const CachedPlan* plan = lookup_or_tune(key, dy.scalar_type(), x.data_ptr(), dy.data_ptr(), nullptr, dy, x, c10::nullopt, stream);
  if (!plan || plan->use_aten) {
    return at::mm(dy.t(), x);
  }

  auto dw = torch::empty({N, K}, dy.options());
  DevCtx& ctx = get_dev_ctx(dev);
  float alpha = 1.0f, beta = 0.0f;
  auto rc = cublasLtMatmul(
      ctx.handle, plan->desc, &alpha,
      x.data_ptr(), plan->layA,
      dy.data_ptr(), plan->layB,
      &beta,
      dw.data_ptr(), plan->layC,
      dw.data_ptr(), plan->layC,
      &plan->algo, ctx.workspace.data_ptr(), ctx.workspace.numel(), stream);
  if (rc != CUBLAS_STATUS_SUCCESS) {
    return at::mm(dy.t(), x);
  }
  return dw;
}

static inline void exec_fwd_nobias(
    const CachedPlan* plan,
    cublasLtHandle_t handle,
    const torch::Tensor& ws,
    const torch::Tensor& x,
    const torch::Tensor& w,
    torch::Tensor& out,
    cudaStream_t stream) {
  if (plan && !plan->use_aten) {
    float alpha = 1.0f, beta = 0.0f;
    auto rc = cublasLtMatmul(
        handle, plan->desc, &alpha,
        w.data_ptr(), plan->layA,
        x.data_ptr(), plan->layB,
        &beta,
        out.data_ptr(), plan->layC,
        out.data_ptr(), plan->layC,
        &plan->algo, ws.data_ptr(), ws.numel(), stream);
    if (rc == CUBLAS_STATUS_SUCCESS) return;
  }
  at::mm_out(out, x, w.t());
}

static inline bool exec_dx(
    const CachedPlan* plan,
    cublasLtHandle_t handle,
    const torch::Tensor& ws,
    const torch::Tensor& dy,
    const torch::Tensor& w,
    torch::Tensor& dx,
    float beta_val,
    cudaStream_t stream) {
  if (plan && !plan->use_aten) {
    float alpha = 1.0f, beta = beta_val;
    auto rc = cublasLtMatmul(
        handle, plan->desc, &alpha,
        w.data_ptr(), plan->layA,
        dy.data_ptr(), plan->layB,
        &beta,
        dx.data_ptr(), plan->layC,
        dx.data_ptr(), plan->layC,
        &plan->algo, ws.data_ptr(), ws.numel(), stream);
    if (rc == CUBLAS_STATUS_SUCCESS) return true;
  }
  if (beta_val == 0.0f) {
    at::mm_out(dx, dy, w);
  } else {
    dx.addmm_(dy, w, 1.0f, 1.0f);
  }
  return false;
}

static inline void exec_dw(
    const CachedPlan* plan,
    cublasLtHandle_t handle,
    const torch::Tensor& ws,
    const torch::Tensor& dy,
    const torch::Tensor& x,
    torch::Tensor& dw,
    torch::Tensor& db,
    bool need_bias,
    cudaStream_t stream) {
  if (plan && !plan->use_aten) {
    if (need_bias) {
      const void* db_ptr = db.data_ptr();
      cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &db_ptr, sizeof(db_ptr));
    }
    float alpha = 1.0f, beta = 0.0f;
    auto rc = cublasLtMatmul(
        handle, plan->desc, &alpha,
        x.data_ptr(), plan->layA,
        dy.data_ptr(), plan->layB,
        &beta,
        dw.data_ptr(), plan->layC,
        dw.data_ptr(), plan->layC,
        &plan->algo, ws.data_ptr(), ws.numel(), stream);
    if (rc == CUBLAS_STATUS_SUCCESS) return;
  }
  at::mm_out(dw, dy.t(), x);
  if (need_bias) {
    at::sum_out(db, dy, {0}, false);
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> cublaslt_bwd_cuda(
    const torch::Tensor& dy_in,
    const torch::Tensor& x_in,
    const torch::Tensor& w_in,
    bool need_bias) {
  auto dy = dy_in.contiguous();
  auto x = x_in.contiguous();
  auto w = w_in.contiguous();
  int dt_id = dtype_to_id(dy.scalar_type());
  const int64_t M = dy.size(0);
  const int64_t N = dy.size(1);
  const int64_t K = x.size(1);
  auto dx = torch::empty({M, K}, dy.options());
  auto dw = torch::empty({N, K}, dy.options());
  auto db = need_bias ? torch::empty({N}, dy.options()) : torch::empty({0}, dy.options());
  if (dt_id < 0 || x.scalar_type() != dy.scalar_type() || w.scalar_type() != dy.scalar_type() ||
      M == 0 || K == 0 || N == 0 ||
      !is_16b_aligned(dy.data_ptr()) || !is_16b_aligned(x.data_ptr()) || !is_16b_aligned(w.data_ptr())) {
    at::mm_out(dx, dy, w);
    at::mm_out(dw, dy.t(), x);
    if (need_bias) at::sum_out(db, dy, {0}, false);
    return std::make_tuple(dx, dw, db);
  }

  int dev = dy.device().index();
  c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  ShapeKey k_dx{dev, 2, dt_id, M, K, N};
  ShapeKey k_dw{dev, need_bias ? 4 : 3, dt_id, M, K, N};
  const CachedPlan* p_dx = lookup_or_tune(k_dx, dy.scalar_type(), w.data_ptr(), dy.data_ptr(), nullptr, dy, w, c10::nullopt, stream);
  const CachedPlan* p_dw = lookup_or_tune(k_dw, dy.scalar_type(), x.data_ptr(), dy.data_ptr(), nullptr, dy, x, c10::nullopt, stream);
  DevCtx& ctx = get_dev_ctx(dev);

  PairKey pkey{dev, 0, dt_id, need_bias ? 1 : 0, M, K, N, 0};
  bool use_par = false;
  bool found = false;
  {
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = g_pair_cache.find(pkey);
    if (it != g_pair_cache.end()) {
      use_par = it->second.use_par;
      found = true;
    }
  }
  if (!found && !is_stream_capturing(stream) && ensure_aux_ctx(ctx, dev, stream)) {
    cudaStream_t aux_s = ctx.aux_stream->stream();
    auto run_ser = [&]() {
      exec_dx(p_dx, ctx.handle, ctx.workspace, dy, w, dx, 0.0f, stream);
      exec_dw(p_dw, ctx.handle, ctx.workspace, dy, x, dw, db, need_bias, stream);
    };
    auto run_par = [&]() {
      cudaEventRecord(ctx.ev_fork, stream);
      cudaStreamWaitEvent(aux_s, ctx.ev_fork, 0);
      exec_dx(p_dx, ctx.handle, ctx.workspace, dy, w, dx, 0.0f, stream);
      {
        c10::cuda::CUDAStreamGuard sguard(*ctx.aux_stream);
        exec_dw(p_dw, ctx.handle_aux, ctx.workspace_aux, dy, x, dw, db, need_bias, aux_s);
      }
      cudaEventRecord(ctx.ev_join, aux_s);
      cudaStreamWaitEvent(stream, ctx.ev_join, 0);
    };
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 6; ++i) run_ser();
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 16; ++i) run_ser();
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ser_ms = 0.0f;
    cudaEventElapsedTime(&ser_ms, e0, e1);

    for (int i = 0; i < 6; ++i) run_par();
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 16; ++i) run_par();
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float par_ms = 0.0f;
    cudaEventElapsedTime(&par_ms, e0, e1);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    use_par = (par_ms < ser_ms * 0.995f);
    std::lock_guard<std::mutex> lk(g_mutex);
    g_pair_cache.emplace(pkey, PairPlan{use_par, false});
  }

  if (use_par && ctx.aux_ready) {
    cudaStream_t aux_s = ctx.aux_stream->stream();
    cudaEventRecord(ctx.ev_fork, stream);
    cudaStreamWaitEvent(aux_s, ctx.ev_fork, 0);
    exec_dx(p_dx, ctx.handle, ctx.workspace, dy, w, dx, 0.0f, stream);
    {
      c10::cuda::CUDAStreamGuard sguard(*ctx.aux_stream);
      exec_dw(p_dw, ctx.handle_aux, ctx.workspace_aux, dy, x, dw, db, need_bias, aux_s);
    }
    cudaEventRecord(ctx.ev_join, aux_s);
    cudaStreamWaitEvent(stream, ctx.ev_join, 0);
  } else {
    exec_dx(p_dx, ctx.handle, ctx.workspace, dy, w, dx, 0.0f, stream);
    exec_dw(p_dw, ctx.handle, ctx.workspace, dy, x, dw, db, need_bias, stream);
  }
  return std::make_tuple(dx, dw, db);
}

std::tuple<torch::Tensor, torch::Tensor> cublaslt_fwd_pair_cuda(
    const torch::Tensor& x_in,
    const torch::Tensor& w1_in,
    const torch::Tensor& w2_in) {
  auto x = x_in.contiguous();
  auto w1 = w1_in.contiguous();
  auto w2 = w2_in.contiguous();
  int dt_id = dtype_to_id(x.scalar_type());
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N1 = w1.size(0);
  const int64_t N2 = w2.size(0);
  auto y1 = torch::empty({M, N1}, x.options());
  auto y2 = torch::empty({M, N2}, x.options());
  if (dt_id < 0 || w1.scalar_type() != x.scalar_type() || w2.scalar_type() != x.scalar_type() ||
      M == 0 || K == 0 || N1 == 0 || N2 == 0 ||
      !is_16b_aligned(x.data_ptr()) || !is_16b_aligned(w1.data_ptr()) || !is_16b_aligned(w2.data_ptr())) {
    at::mm_out(y1, x, w1.t());
    at::mm_out(y2, x, w2.t());
    return std::make_tuple(y1, y2);
  }

  int dev = x.device().index();
  c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  ShapeKey k1{dev, 0, dt_id, M, K, N1};
  ShapeKey k2{dev, 0, dt_id, M, K, N2};
  const CachedPlan* p1 = lookup_or_tune(k1, x.scalar_type(), w1.data_ptr(), x.data_ptr(), nullptr, x, w1, c10::nullopt, stream);
  const CachedPlan* p2 = lookup_or_tune(k2, x.scalar_type(), w2.data_ptr(), x.data_ptr(), nullptr, x, w2, c10::nullopt, stream);
  DevCtx& ctx = get_dev_ctx(dev);

  PairKey pkey{dev, 1, dt_id, 0, M, K, N1, N2};
  bool use_par = false;
  bool found = false;
  {
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = g_pair_cache.find(pkey);
    if (it != g_pair_cache.end()) {
      use_par = it->second.use_par;
      found = true;
    }
  }
  if (!found && !is_stream_capturing(stream) && ensure_aux_ctx(ctx, dev, stream)) {
    cudaStream_t aux_s = ctx.aux_stream->stream();
    auto run_ser = [&]() {
      exec_fwd_nobias(p1, ctx.handle, ctx.workspace, x, w1, y1, stream);
      exec_fwd_nobias(p2, ctx.handle, ctx.workspace, x, w2, y2, stream);
    };
    auto run_par = [&]() {
      cudaEventRecord(ctx.ev_fork, stream);
      cudaStreamWaitEvent(aux_s, ctx.ev_fork, 0);
      exec_fwd_nobias(p1, ctx.handle, ctx.workspace, x, w1, y1, stream);
      {
        c10::cuda::CUDAStreamGuard sguard(*ctx.aux_stream);
        exec_fwd_nobias(p2, ctx.handle_aux, ctx.workspace_aux, x, w2, y2, aux_s);
      }
      cudaEventRecord(ctx.ev_join, aux_s);
      cudaStreamWaitEvent(stream, ctx.ev_join, 0);
    };
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 6; ++i) run_ser();
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 16; ++i) run_ser();
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ser_ms = 0.0f;
    cudaEventElapsedTime(&ser_ms, e0, e1);

    for (int i = 0; i < 6; ++i) run_par();
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 16; ++i) run_par();
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float par_ms = 0.0f;
    cudaEventElapsedTime(&par_ms, e0, e1);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    use_par = (par_ms < ser_ms * 0.995f);
    std::lock_guard<std::mutex> lk(g_mutex);
    g_pair_cache.emplace(pkey, PairPlan{use_par, false});
  }

  if (use_par && ctx.aux_ready) {
    cudaStream_t aux_s = ctx.aux_stream->stream();
    cudaEventRecord(ctx.ev_fork, stream);
    cudaStreamWaitEvent(aux_s, ctx.ev_fork, 0);
    exec_fwd_nobias(p1, ctx.handle, ctx.workspace, x, w1, y1, stream);
    {
      c10::cuda::CUDAStreamGuard sguard(*ctx.aux_stream);
      exec_fwd_nobias(p2, ctx.handle_aux, ctx.workspace_aux, x, w2, y2, aux_s);
    }
    cudaEventRecord(ctx.ev_join, aux_s);
    cudaStreamWaitEvent(stream, ctx.ev_join, 0);
  } else {
    exec_fwd_nobias(p1, ctx.handle, ctx.workspace, x, w1, y1, stream);
    exec_fwd_nobias(p2, ctx.handle, ctx.workspace, x, w2, y2, stream);
  }
  return std::make_tuple(y1, y2);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> cublaslt_bwd_pair_cuda(
    const torch::Tensor& dy1_in,
    const torch::Tensor& dy2_in,
    const torch::Tensor& x_in,
    const torch::Tensor& w1_in,
    const torch::Tensor& w2_in) {
  auto dy1 = dy1_in.contiguous();
  auto dy2 = dy2_in.contiguous();
  auto x = x_in.contiguous();
  auto w1 = w1_in.contiguous();
  auto w2 = w2_in.contiguous();
  int dt_id = dtype_to_id(dy1.scalar_type());
  const int64_t M = dy1.size(0);
  const int64_t N1 = dy1.size(1);
  const int64_t N2 = dy2.size(1);
  const int64_t K = x.size(1);
  auto dx = torch::empty({M, K}, dy1.options());
  auto dw1 = torch::empty({N1, K}, dy1.options());
  auto dw2 = torch::empty({N2, K}, dy1.options());
  auto empty_db = torch::empty({0}, dy1.options());
  if (dt_id < 0 || dy2.scalar_type() != dy1.scalar_type() || x.scalar_type() != dy1.scalar_type() ||
      w1.scalar_type() != dy1.scalar_type() || w2.scalar_type() != dy1.scalar_type() ||
      M == 0 || K == 0 || N1 == 0 || N2 == 0 ||
      !is_16b_aligned(dy1.data_ptr()) || !is_16b_aligned(dy2.data_ptr()) ||
      !is_16b_aligned(x.data_ptr()) || !is_16b_aligned(w1.data_ptr()) || !is_16b_aligned(w2.data_ptr())) {
    at::mm_out(dx, dy1, w1);
    dx.addmm_(dy2, w2, 1.0f, 1.0f);
    at::mm_out(dw1, dy1.t(), x);
    at::mm_out(dw2, dy2.t(), x);
    return std::make_tuple(dx, dw1, dw2);
  }

  int dev = dy1.device().index();
  c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  ShapeKey k_dx1{dev, 2, dt_id, M, K, N1};
  ShapeKey k_dx2{dev, 2, dt_id, M, K, N2};
  ShapeKey k_dw1{dev, 3, dt_id, M, K, N1};
  ShapeKey k_dw2{dev, 3, dt_id, M, K, N2};
  const CachedPlan* p_dx1 = lookup_or_tune(k_dx1, dy1.scalar_type(), w1.data_ptr(), dy1.data_ptr(), nullptr, dy1, w1, c10::nullopt, stream);
  const CachedPlan* p_dx2 = lookup_or_tune(k_dx2, dy2.scalar_type(), w2.data_ptr(), dy2.data_ptr(), nullptr, dy2, w2, c10::nullopt, stream);
  const CachedPlan* p_dw1 = lookup_or_tune(k_dw1, dy1.scalar_type(), x.data_ptr(), dy1.data_ptr(), nullptr, dy1, x, c10::nullopt, stream);
  const CachedPlan* p_dw2 = lookup_or_tune(k_dw2, dy2.scalar_type(), x.data_ptr(), dy2.data_ptr(), nullptr, dy2, x, c10::nullopt, stream);
  DevCtx& ctx = get_dev_ctx(dev);

  PairKey pkey{dev, 2, dt_id, 0, M, K, N1, N2};
  PairPlan pp{false, true};
  bool found = false;
  {
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = g_pair_cache.find(pkey);
    if (it != g_pair_cache.end()) {
      pp = it->second;
      found = true;
    }
  }
  if (!found && !is_stream_capturing(stream) && ensure_aux_ctx(ctx, dev, stream)) {
    cudaStream_t aux_s = ctx.aux_stream->stream();
    // Test whether beta=1.0 accumulation succeeds on p_dx2 without fallback
    bool beta1_ok = exec_dx(p_dx2, ctx.handle, ctx.workspace, dy2, w2, dx, 1.0f, stream);
    auto run_ser = [&]() {
      exec_dx(p_dx1, ctx.handle, ctx.workspace, dy1, w1, dx, 0.0f, stream);
      exec_dx(p_dx2, ctx.handle, ctx.workspace, dy2, w2, dx, 1.0f, stream);
      exec_dw(p_dw1, ctx.handle, ctx.workspace, dy1, x, dw1, empty_db, false, stream);
      exec_dw(p_dw2, ctx.handle, ctx.workspace, dy2, x, dw2, empty_db, false, stream);
    };
    auto run_par = [&]() {
      cudaEventRecord(ctx.ev_fork, stream);
      cudaStreamWaitEvent(aux_s, ctx.ev_fork, 0);
      exec_dx(p_dx1, ctx.handle, ctx.workspace, dy1, w1, dx, 0.0f, stream);
      exec_dx(p_dx2, ctx.handle, ctx.workspace, dy2, w2, dx, 1.0f, stream);
      {
        c10::cuda::CUDAStreamGuard sguard(*ctx.aux_stream);
        exec_dw(p_dw1, ctx.handle_aux, ctx.workspace_aux, dy1, x, dw1, empty_db, false, aux_s);
        exec_dw(p_dw2, ctx.handle_aux, ctx.workspace_aux, dy2, x, dw2, empty_db, false, aux_s);
      }
      cudaEventRecord(ctx.ev_join, aux_s);
      cudaStreamWaitEvent(stream, ctx.ev_join, 0);
    };
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 6; ++i) run_ser();
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 16; ++i) run_ser();
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ser_ms = 0.0f;
    cudaEventElapsedTime(&ser_ms, e0, e1);

    for (int i = 0; i < 6; ++i) run_par();
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 16; ++i) run_par();
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float par_ms = 0.0f;
    cudaEventElapsedTime(&par_ms, e0, e1);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    pp.use_par = (par_ms < ser_ms * 0.995f);
    pp.use_beta1_acc = beta1_ok;
    std::lock_guard<std::mutex> lk(g_mutex);
    g_pair_cache.emplace(pkey, pp);
  }

  if (pp.use_par && ctx.aux_ready) {
    cudaStream_t aux_s = ctx.aux_stream->stream();
    cudaEventRecord(ctx.ev_fork, stream);
    cudaStreamWaitEvent(aux_s, ctx.ev_fork, 0);
    exec_dx(p_dx1, ctx.handle, ctx.workspace, dy1, w1, dx, 0.0f, stream);
    exec_dx(p_dx2, ctx.handle, ctx.workspace, dy2, w2, dx, 1.0f, stream);
    {
      c10::cuda::CUDAStreamGuard sguard(*ctx.aux_stream);
      exec_dw(p_dw1, ctx.handle_aux, ctx.workspace_aux, dy1, x, dw1, empty_db, false, aux_s);
      exec_dw(p_dw2, ctx.handle_aux, ctx.workspace_aux, dy2, x, dw2, empty_db, false, aux_s);
    }
    cudaEventRecord(ctx.ev_join, aux_s);
    cudaStreamWaitEvent(stream, ctx.ev_join, 0);
  } else {
    exec_dx(p_dx1, ctx.handle, ctx.workspace, dy1, w1, dx, 0.0f, stream);
    exec_dx(p_dx2, ctx.handle, ctx.workspace, dy2, w2, dx, 1.0f, stream);
    exec_dw(p_dw1, ctx.handle, ctx.workspace, dy1, x, dw1, empty_db, false, stream);
    exec_dw(p_dw2, ctx.handle, ctx.workspace, dy2, x, dw2, empty_db, false, stream);
  }
  return std::make_tuple(dx, dw1, dw2);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> cublaslt_fwd_triple_cuda(
    const torch::Tensor& x_in,
    const torch::Tensor& w1_in,
    const torch::Tensor& w2_in,
    const torch::Tensor& w3_in) {
  auto x = x_in.contiguous();
  auto w1 = w1_in.contiguous();
  auto w2 = w2_in.contiguous();
  auto w3 = w3_in.contiguous();
  int dt_id = dtype_to_id(x.scalar_type());
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N1 = w1.size(0);
  const int64_t N2 = w2.size(0);
  const int64_t N3 = w3.size(0);
  auto y1 = torch::empty({M, N1}, x.options());
  auto y2 = torch::empty({M, N2}, x.options());
  auto y3 = torch::empty({M, N3}, x.options());
  if (dt_id < 0 || w1.scalar_type() != x.scalar_type() || w2.scalar_type() != x.scalar_type() ||
      w3.scalar_type() != x.scalar_type() || M == 0 || K == 0 || N1 == 0 || N2 == 0 || N3 == 0 ||
      !is_16b_aligned(x.data_ptr()) || !is_16b_aligned(w1.data_ptr()) ||
      !is_16b_aligned(w2.data_ptr()) || !is_16b_aligned(w3.data_ptr())) {
    at::mm_out(y1, x, w1.t());
    at::mm_out(y2, x, w2.t());
    at::mm_out(y3, x, w3.t());
    return std::make_tuple(y1, y2, y3);
  }

  int dev = x.device().index();
  c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  ShapeKey k1{dev, 0, dt_id, M, K, N1};
  ShapeKey k2{dev, 0, dt_id, M, K, N2};
  ShapeKey k3{dev, 0, dt_id, M, K, N3};
  const CachedPlan* p1 = lookup_or_tune(k1, x.scalar_type(), w1.data_ptr(), x.data_ptr(), nullptr, x, w1, c10::nullopt, stream);
  const CachedPlan* p2 = lookup_or_tune(k2, x.scalar_type(), w2.data_ptr(), x.data_ptr(), nullptr, x, w2, c10::nullopt, stream);
  const CachedPlan* p3 = lookup_or_tune(k3, x.scalar_type(), w3.data_ptr(), x.data_ptr(), nullptr, x, w3, c10::nullopt, stream);
  DevCtx& ctx = get_dev_ctx(dev);

  PairKey pkey{dev, 3, dt_id, static_cast<int>(N3), M, K, N1, N2};
  bool use_par = false;
  bool found = false;
  {
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = g_pair_cache.find(pkey);
    if (it != g_pair_cache.end()) {
      use_par = it->second.use_par;
      found = true;
    }
  }
  if (!found && !is_stream_capturing(stream) && ensure_aux_ctx(ctx, dev, stream)) {
    cudaStream_t aux_s = ctx.aux_stream->stream();
    auto run_ser = [&]() {
      exec_fwd_nobias(p1, ctx.handle, ctx.workspace, x, w1, y1, stream);
      exec_fwd_nobias(p2, ctx.handle, ctx.workspace, x, w2, y2, stream);
      exec_fwd_nobias(p3, ctx.handle, ctx.workspace, x, w3, y3, stream);
    };
    auto run_par = [&]() {
      cudaEventRecord(ctx.ev_fork, stream);
      cudaStreamWaitEvent(aux_s, ctx.ev_fork, 0);
      exec_fwd_nobias(p1, ctx.handle, ctx.workspace, x, w1, y1, stream);
      {
        c10::cuda::CUDAStreamGuard sguard(*ctx.aux_stream);
        exec_fwd_nobias(p2, ctx.handle_aux, ctx.workspace_aux, x, w2, y2, aux_s);
        exec_fwd_nobias(p3, ctx.handle_aux, ctx.workspace_aux, x, w3, y3, aux_s);
      }
      cudaEventRecord(ctx.ev_join, aux_s);
      cudaStreamWaitEvent(stream, ctx.ev_join, 0);
    };
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 6; ++i) run_ser();
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 16; ++i) run_ser();
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ser_ms = 0.0f;
    cudaEventElapsedTime(&ser_ms, e0, e1);

    for (int i = 0; i < 6; ++i) run_par();
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 16; ++i) run_par();
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float par_ms = 0.0f;
    cudaEventElapsedTime(&par_ms, e0, e1);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    use_par = (par_ms < ser_ms * 0.995f);
    std::lock_guard<std::mutex> lk(g_mutex);
    g_pair_cache.emplace(pkey, PairPlan{use_par, false});
  }

  if (use_par && ctx.aux_ready) {
    cudaStream_t aux_s = ctx.aux_stream->stream();
    cudaEventRecord(ctx.ev_fork, stream);
    cudaStreamWaitEvent(aux_s, ctx.ev_fork, 0);
    exec_fwd_nobias(p1, ctx.handle, ctx.workspace, x, w1, y1, stream);
    {
      c10::cuda::CUDAStreamGuard sguard(*ctx.aux_stream);
      exec_fwd_nobias(p2, ctx.handle_aux, ctx.workspace_aux, x, w2, y2, aux_s);
      exec_fwd_nobias(p3, ctx.handle_aux, ctx.workspace_aux, x, w3, y3, aux_s);
    }
    cudaEventRecord(ctx.ev_join, aux_s);
    cudaStreamWaitEvent(stream, ctx.ev_join, 0);
  } else {
    exec_fwd_nobias(p1, ctx.handle, ctx.workspace, x, w1, y1, stream);
    exec_fwd_nobias(p2, ctx.handle, ctx.workspace, x, w2, y2, stream);
    exec_fwd_nobias(p3, ctx.handle, ctx.workspace, x, w3, y3, stream);
  }
  return std::make_tuple(y1, y2, y3);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> cublaslt_bwd_triple_cuda(
    const torch::Tensor& dy1_in,
    const torch::Tensor& dy2_in,
    const torch::Tensor& dy3_in,
    const torch::Tensor& x_in,
    const torch::Tensor& w1_in,
    const torch::Tensor& w2_in,
    const torch::Tensor& w3_in) {
  auto dy1 = dy1_in.contiguous();
  auto dy2 = dy2_in.contiguous();
  auto dy3 = dy3_in.contiguous();
  auto x = x_in.contiguous();
  auto w1 = w1_in.contiguous();
  auto w2 = w2_in.contiguous();
  auto w3 = w3_in.contiguous();
  int dt_id = dtype_to_id(dy1.scalar_type());
  const int64_t M = dy1.size(0);
  const int64_t N1 = dy1.size(1);
  const int64_t N2 = dy2.size(1);
  const int64_t N3 = dy3.size(1);
  const int64_t K = x.size(1);
  auto dx = torch::empty({M, K}, dy1.options());
  auto dw1 = torch::empty({N1, K}, dy1.options());
  auto dw2 = torch::empty({N2, K}, dy1.options());
  auto dw3 = torch::empty({N3, K}, dy1.options());
  auto empty_db = torch::empty({0}, dy1.options());
  if (dt_id < 0 || dy2.scalar_type() != dy1.scalar_type() || dy3.scalar_type() != dy1.scalar_type() ||
      x.scalar_type() != dy1.scalar_type() || w1.scalar_type() != dy1.scalar_type() ||
      w2.scalar_type() != dy1.scalar_type() || w3.scalar_type() != dy1.scalar_type() ||
      M == 0 || K == 0 || N1 == 0 || N2 == 0 || N3 == 0 ||
      !is_16b_aligned(dy1.data_ptr()) || !is_16b_aligned(dy2.data_ptr()) || !is_16b_aligned(dy3.data_ptr()) ||
      !is_16b_aligned(x.data_ptr()) || !is_16b_aligned(w1.data_ptr()) ||
      !is_16b_aligned(w2.data_ptr()) || !is_16b_aligned(w3.data_ptr())) {
    at::mm_out(dx, dy1, w1);
    dx.addmm_(dy2, w2, 1.0f, 1.0f);
    dx.addmm_(dy3, w3, 1.0f, 1.0f);
    at::mm_out(dw1, dy1.t(), x);
    at::mm_out(dw2, dy2.t(), x);
    at::mm_out(dw3, dy3.t(), x);
    return std::make_tuple(dx, dw1, dw2, dw3);
  }

  int dev = dy1.device().index();
  c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  ShapeKey k_dx1{dev, 2, dt_id, M, K, N1};
  ShapeKey k_dx2{dev, 2, dt_id, M, K, N2};
  ShapeKey k_dx3{dev, 2, dt_id, M, K, N3};
  ShapeKey k_dw1{dev, 3, dt_id, M, K, N1};
  ShapeKey k_dw2{dev, 3, dt_id, M, K, N2};
  ShapeKey k_dw3{dev, 3, dt_id, M, K, N3};
  const CachedPlan* p_dx1 = lookup_or_tune(k_dx1, dy1.scalar_type(), w1.data_ptr(), dy1.data_ptr(), nullptr, dy1, w1, c10::nullopt, stream);
  const CachedPlan* p_dx2 = lookup_or_tune(k_dx2, dy2.scalar_type(), w2.data_ptr(), dy2.data_ptr(), nullptr, dy2, w2, c10::nullopt, stream);
  const CachedPlan* p_dx3 = lookup_or_tune(k_dx3, dy3.scalar_type(), w3.data_ptr(), dy3.data_ptr(), nullptr, dy3, w3, c10::nullopt, stream);
  const CachedPlan* p_dw1 = lookup_or_tune(k_dw1, dy1.scalar_type(), x.data_ptr(), dy1.data_ptr(), nullptr, dy1, x, c10::nullopt, stream);
  const CachedPlan* p_dw2 = lookup_or_tune(k_dw2, dy2.scalar_type(), x.data_ptr(), dy2.data_ptr(), nullptr, dy2, x, c10::nullopt, stream);
  const CachedPlan* p_dw3 = lookup_or_tune(k_dw3, dy3.scalar_type(), x.data_ptr(), dy3.data_ptr(), nullptr, dy3, x, c10::nullopt, stream);
  DevCtx& ctx = get_dev_ctx(dev);

  PairKey pkey{dev, 4, dt_id, static_cast<int>(N3), M, K, N1, N2};
  bool use_par = false;
  bool found = false;
  {
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = g_pair_cache.find(pkey);
    if (it != g_pair_cache.end()) {
      use_par = it->second.use_par;
      found = true;
    }
  }
  if (!found && !is_stream_capturing(stream) && ensure_aux_ctx(ctx, dev, stream)) {
    cudaStream_t aux_s = ctx.aux_stream->stream();
    auto run_ser = [&]() {
      exec_dx(p_dx1, ctx.handle, ctx.workspace, dy1, w1, dx, 0.0f, stream);
      exec_dx(p_dx2, ctx.handle, ctx.workspace, dy2, w2, dx, 1.0f, stream);
      exec_dx(p_dx3, ctx.handle, ctx.workspace, dy3, w3, dx, 1.0f, stream);
      exec_dw(p_dw1, ctx.handle, ctx.workspace, dy1, x, dw1, empty_db, false, stream);
      exec_dw(p_dw2, ctx.handle, ctx.workspace, dy2, x, dw2, empty_db, false, stream);
      exec_dw(p_dw3, ctx.handle, ctx.workspace, dy3, x, dw3, empty_db, false, stream);
    };
    auto run_par = [&]() {
      cudaEventRecord(ctx.ev_fork, stream);
      cudaStreamWaitEvent(aux_s, ctx.ev_fork, 0);
      exec_dx(p_dx1, ctx.handle, ctx.workspace, dy1, w1, dx, 0.0f, stream);
      exec_dx(p_dx2, ctx.handle, ctx.workspace, dy2, w2, dx, 1.0f, stream);
      exec_dx(p_dx3, ctx.handle, ctx.workspace, dy3, w3, dx, 1.0f, stream);
      {
        c10::cuda::CUDAStreamGuard sguard(*ctx.aux_stream);
        exec_dw(p_dw1, ctx.handle_aux, ctx.workspace_aux, dy1, x, dw1, empty_db, false, aux_s);
        exec_dw(p_dw2, ctx.handle_aux, ctx.workspace_aux, dy2, x, dw2, empty_db, false, aux_s);
        exec_dw(p_dw3, ctx.handle_aux, ctx.workspace_aux, dy3, x, dw3, empty_db, false, aux_s);
      }
      cudaEventRecord(ctx.ev_join, aux_s);
      cudaStreamWaitEvent(stream, ctx.ev_join, 0);
    };
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 6; ++i) run_ser();
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 16; ++i) run_ser();
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ser_ms = 0.0f;
    cudaEventElapsedTime(&ser_ms, e0, e1);

    for (int i = 0; i < 6; ++i) run_par();
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 16; ++i) run_par();
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float par_ms = 0.0f;
    cudaEventElapsedTime(&par_ms, e0, e1);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    use_par = (par_ms < ser_ms * 0.995f);
    std::lock_guard<std::mutex> lk(g_mutex);
    g_pair_cache.emplace(pkey, PairPlan{use_par, false});
  }

  if (use_par && ctx.aux_ready) {
    cudaStream_t aux_s = ctx.aux_stream->stream();
    cudaEventRecord(ctx.ev_fork, stream);
    cudaStreamWaitEvent(aux_s, ctx.ev_fork, 0);
    exec_dx(p_dx1, ctx.handle, ctx.workspace, dy1, w1, dx, 0.0f, stream);
    exec_dx(p_dx2, ctx.handle, ctx.workspace, dy2, w2, dx, 1.0f, stream);
    exec_dx(p_dx3, ctx.handle, ctx.workspace, dy3, w3, dx, 1.0f, stream);
    {
      c10::cuda::CUDAStreamGuard sguard(*ctx.aux_stream);
      exec_dw(p_dw1, ctx.handle_aux, ctx.workspace_aux, dy1, x, dw1, empty_db, false, aux_s);
      exec_dw(p_dw2, ctx.handle_aux, ctx.workspace_aux, dy2, x, dw2, empty_db, false, aux_s);
      exec_dw(p_dw3, ctx.handle_aux, ctx.workspace_aux, dy3, x, dw3, empty_db, false, aux_s);
    }
    cudaEventRecord(ctx.ev_join, aux_s);
    cudaStreamWaitEvent(stream, ctx.ev_join, 0);
  } else {
    exec_dx(p_dx1, ctx.handle, ctx.workspace, dy1, w1, dx, 0.0f, stream);
    exec_dx(p_dx2, ctx.handle, ctx.workspace, dy2, w2, dx, 1.0f, stream);
    exec_dx(p_dx3, ctx.handle, ctx.workspace, dy3, w3, dx, 1.0f, stream);
    exec_dw(p_dw1, ctx.handle, ctx.workspace, dy1, x, dw1, empty_db, false, stream);
    exec_dw(p_dw2, ctx.handle, ctx.workspace, dy2, x, dw2, empty_db, false, stream);
    exec_dw(p_dw3, ctx.handle, ctx.workspace, dy3, x, dw3, empty_db, false, stream);
  }
  return std::make_tuple(dx, dw1, dw2, dw3);
}

int64_t cublaslt_cache_stats() {
  std::lock_guard<std::mutex> lk(g_mutex);
  int64_t lt_used = 0;
  for (const auto& kv : g_plan_cache) {
    if (!kv.second.use_aten) lt_used++;
  }
  return lt_used;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(starvla, m) {
  m.def("cublaslt_fwd(Tensor x, Tensor w, Tensor? bias) -> Tensor");
  m.def("cublaslt_dx(Tensor dy, Tensor w) -> Tensor");
  m.def("cublaslt_dw(Tensor dy, Tensor x) -> Tensor");
  m.def("cublaslt_dw_bgrad(Tensor dy, Tensor x, bool need_bias) -> (Tensor, Tensor)");
  m.def("cublaslt_bwd(Tensor dy, Tensor x, Tensor w, bool need_bias) -> (Tensor, Tensor, Tensor)");
  m.def("cublaslt_fwd_pair(Tensor x, Tensor w1, Tensor w2) -> (Tensor, Tensor)");
  m.def("cublaslt_bwd_pair(Tensor dy1, Tensor dy2, Tensor x, Tensor w1, Tensor w2) -> (Tensor, Tensor, Tensor)");
  m.def("cublaslt_fwd_triple(Tensor x, Tensor w1, Tensor w2, Tensor w3) -> (Tensor, Tensor, Tensor)");
  m.def("cublaslt_bwd_triple(Tensor dy1, Tensor dy2, Tensor dy3, Tensor x, Tensor w1, Tensor w2, Tensor w3) -> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(starvla, CUDA, m) {
  m.impl("cublaslt_fwd", &cublaslt_fwd_cuda);
  m.impl("cublaslt_dx", &cublaslt_dx_cuda);
  m.impl("cublaslt_dw", &cublaslt_dw_cuda);
  m.impl("cublaslt_dw_bgrad", &cublaslt_dw_bgrad_cuda);
  m.impl("cublaslt_bwd", &cublaslt_bwd_cuda);
  m.impl("cublaslt_fwd_pair", &cublaslt_fwd_pair_cuda);
  m.impl("cublaslt_bwd_pair", &cublaslt_bwd_pair_cuda);
  m.impl("cublaslt_fwd_triple", &cublaslt_fwd_triple_cuda);
  m.impl("cublaslt_bwd_triple", &cublaslt_bwd_triple_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cache_stats", &cublaslt_cache_stats);
}
"""


_USE_PAR_STREAMS = False


def _load_ext():
    global _EXT_MOD, _EXT_FAILED, _USE_PAR_STREAMS
    _USE_PAR_STREAMS = os.environ.get("OPT_CUBLASLT_PAR_STREAMS", "0") == "1"
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _EXT_FAILED:
        return None
    with _EXT_LOCK:
        if _EXT_MOD is not None:
            return _EXT_MOD
        if _EXT_FAILED:
            return None
        try:
            import glob
            from torch.utils.cpp_extension import load_inline

            torch_dir = os.path.dirname(torch.__file__)
            torch_lib = os.path.abspath(os.path.join(torch_dir, "lib"))
            cublas_inc = os.path.abspath(os.path.join(torch_dir, "..", "nvidia", "cublas", "include"))
            cublas_lib = os.path.abspath(os.path.join(torch_dir, "..", "nvidia", "cublas", "lib"))
            cudart_inc = os.path.abspath(os.path.join(torch_dir, "..", "nvidia", "cuda_runtime", "include"))
            cudart_lib = os.path.abspath(os.path.join(torch_dir, "..", "nvidia", "cuda_runtime", "lib"))
            if not (os.path.exists(os.path.join(cublas_inc, "cublasLt.h")) and os.path.exists(os.path.join(cublas_lib, "libcublasLt.so.12"))):
                _EXT_FAILED = True
                return None

            inc_paths = [cublas_inc, cudart_inc]
            for extra in (
                glob.glob("/usr/local/cuda*/targets/*/include")
                + ["/usr/local/cuda/include"]
            ):
                if os.path.isdir(extra) and extra not in inc_paths:
                    inc_paths.append(extra)

            mod = load_inline(
                name="starvla_cublaslt_linear_v6",
                cpp_sources=[_CPP_SRC],
                cuda_sources=None,
                extra_cflags=["-O3", "-std=c++17"],
                extra_include_paths=inc_paths,
                extra_ldflags=[
                    f"-L{torch_lib}",
                    f"-L{cublas_lib}",
                    f"-L{cudart_lib}",
                    f"-Wl,-rpath,{torch_lib}",
                    f"-Wl,-rpath,{cublas_lib}",
                    f"-Wl,-rpath,{cudart_lib}",
                    "-lc10_cuda",
                    "-ltorch_cuda",
                    "-l:libcublasLt.so.12",
                    "-l:libcudart.so.12",
                ],
                with_cuda=False,
                is_python_module=True,
                verbose=False,
            )

            # Register Meta/Fake implementations for torch.compile / AOTAutograd
            @torch.library.register_fake("starvla::cublaslt_fwd")
            def _fwd_fake(x, w, bias):
                return x.new_empty((x.shape[0], w.shape[0]))

            @torch.library.register_fake("starvla::cublaslt_dx")
            def _dx_fake(dy, w):
                return dy.new_empty((dy.shape[0], w.shape[1]))

            @torch.library.register_fake("starvla::cublaslt_dw")
            def _dw_fake(dy, x):
                return dy.new_empty((dy.shape[1], x.shape[1]))

            @torch.library.register_fake("starvla::cublaslt_dw_bgrad")
            def _dw_bgrad_fake(dy, x, need_bias):
                dw = dy.new_empty((dy.shape[1], x.shape[1]))
                db = dy.new_empty((dy.shape[1],)) if need_bias else dy.new_empty((0,))
                return dw, db

            @torch.library.register_fake("starvla::cublaslt_bwd")
            def _bwd_fake(dy, x, w, need_bias):
                dx = dy.new_empty((dy.shape[0], w.shape[1]))
                dw = dy.new_empty((dy.shape[1], x.shape[1]))
                db = dy.new_empty((dy.shape[1],)) if need_bias else dy.new_empty((0,))
                return dx, dw, db

            @torch.library.register_fake("starvla::cublaslt_fwd_pair")
            def _fwd_pair_fake(x, w1, w2):
                return x.new_empty((x.shape[0], w1.shape[0])), x.new_empty((x.shape[0], w2.shape[0]))

            @torch.library.register_fake("starvla::cublaslt_bwd_pair")
            def _bwd_pair_fake(dy1, dy2, x, w1, w2):
                dx = dy1.new_empty((dy1.shape[0], x.shape[1]))
                dw1 = dy1.new_empty((dy1.shape[1], x.shape[1]))
                dw2 = dy2.new_empty((dy2.shape[1], x.shape[1]))
                return dx, dw1, dw2

            @torch.library.register_fake("starvla::cublaslt_fwd_triple")
            def _fwd_triple_fake(x, w1, w2, w3):
                return (
                    x.new_empty((x.shape[0], w1.shape[0])),
                    x.new_empty((x.shape[0], w2.shape[0])),
                    x.new_empty((x.shape[0], w3.shape[0])),
                )

            @torch.library.register_fake("starvla::cublaslt_bwd_triple")
            def _bwd_triple_fake(dy1, dy2, dy3, x, w1, w2, w3):
                dx = dy1.new_empty((dy1.shape[0], x.shape[1]))
                dw1 = dy1.new_empty((dy1.shape[1], x.shape[1]))
                dw2 = dy2.new_empty((dy2.shape[1], x.shape[1]))
                dw3 = dy3.new_empty((dy3.shape[1], x.shape[1]))
                return dx, dw1, dw2, dw3

            # Register autograd for starvla::cublaslt_fwd directly so Inductor keeps a single
            # clean C++ op in forward and two C++ ops (or one fused 2-stream op) in backward!
            def _setup_ctx(ctx, inputs, output):
                x, w, bias = inputs
                ctx.has_bias = bias is not None
                ctx.save_for_backward(x, w)

            def _bwd(ctx, grad_out):
                x, w = ctx.saved_tensors
                need_dx, need_dw, need_db = ctx.needs_input_grad
                need_bias = bool(ctx.has_bias and need_db)
                if _USE_PAR_STREAMS and need_dx and need_dw:
                    dx, dw, db_raw = torch.ops.starvla.cublaslt_bwd(grad_out, x, w, need_bias)
                    db = db_raw if need_bias else None
                    return dx, dw, db
                dx = torch.ops.starvla.cublaslt_dx(grad_out, w) if need_dx else None
                if need_bias:
                    dw, db = torch.ops.starvla.cublaslt_dw_bgrad(grad_out, x, True)
                    if not need_dw:
                        dw = None
                elif need_dw:
                    dw = torch.ops.starvla.cublaslt_dw(grad_out, x)
                    db = None
                else:
                    dw = None
                    db = None
                return dx, dw, db

            torch.library.register_autograd(
                "starvla::cublaslt_fwd",
                _bwd,
                setup_context=_setup_ctx,
            )

            def _setup_pair_ctx(ctx, inputs, output):
                x, w1, w2 = inputs
                ctx.save_for_backward(x, w1, w2)

            def _bwd_pair(ctx, dy1, dy2):
                x, w1, w2 = ctx.saved_tensors
                need_dx, need_dw1, need_dw2 = ctx.needs_input_grad
                if need_dx and need_dw1 and need_dw2:
                    dx, dw1, dw2 = torch.ops.starvla.cublaslt_bwd_pair(dy1, dy2, x, w1, w2)
                    return dx, dw1, dw2
                dx = None
                if need_dx:
                    dx = torch.ops.starvla.cublaslt_dx(dy1, w1) + torch.ops.starvla.cublaslt_dx(dy2, w2)
                dw1 = torch.ops.starvla.cublaslt_dw(dy1, x) if need_dw1 else None
                dw2 = torch.ops.starvla.cublaslt_dw(dy2, x) if need_dw2 else None
                return dx, dw1, dw2

            torch.library.register_autograd(
                "starvla::cublaslt_fwd_pair",
                _bwd_pair,
                setup_context=_setup_pair_ctx,
            )

            def _setup_triple_ctx(ctx, inputs, output):
                x, w1, w2, w3 = inputs
                ctx.save_for_backward(x, w1, w2, w3)

            def _bwd_triple(ctx, dy1, dy2, dy3):
                x, w1, w2, w3 = ctx.saved_tensors
                need_dx, need_dw1, need_dw2, need_dw3 = ctx.needs_input_grad
                if need_dx and need_dw1 and need_dw2 and need_dw3:
                    dx, dw1, dw2, dw3 = torch.ops.starvla.cublaslt_bwd_triple(dy1, dy2, dy3, x, w1, w2, w3)
                    return dx, dw1, dw2, dw3
                dx = None
                if need_dx:
                    dx = (
                        torch.ops.starvla.cublaslt_dx(dy1, w1)
                        + torch.ops.starvla.cublaslt_dx(dy2, w2)
                        + torch.ops.starvla.cublaslt_dx(dy3, w3)
                    )
                dw1 = torch.ops.starvla.cublaslt_dw(dy1, x) if need_dw1 else None
                dw2 = torch.ops.starvla.cublaslt_dw(dy2, x) if need_dw2 else None
                dw3 = torch.ops.starvla.cublaslt_dw(dy3, x) if need_dw3 else None
                return dx, dw1, dw2, dw3

            torch.library.register_autograd(
                "starvla::cublaslt_fwd_triple",
                _bwd_triple,
                setup_context=_setup_triple_ctx,
            )

            _EXT_MOD = mod
            return _EXT_MOD
        except Exception:
            _EXT_FAILED = True
            return None


def is_available() -> bool:
    return torch.cuda.is_available() and (_load_ext() is not None)


def cublaslt_linear_pair_fast(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-graph-break 2-stream paired cublasLt linear `(x @ w1.T, x @ w2.T)` sharing input `x`."""
    target_dt = w1.dtype
    if x.dtype != target_dt:
        x = x.to(target_dt)
    if x.ndim == 2:
        return torch.ops.starvla.cublaslt_fwd_pair(x, w1, w2)
    orig_shape = x.shape
    y1, y2 = torch.ops.starvla.cublaslt_fwd_pair(x.reshape(-1, orig_shape[-1]), w1, w2)
    return y1.view(*orig_shape[:-1], w1.shape[0]), y2.view(*orig_shape[:-1], w2.shape[0])


def cublaslt_linear_triple_fast(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-graph-break 2-stream triple cublasLt linear `(x @ w1.T, x @ w2.T, x @ w3.T)` sharing input `x`."""
    target_dt = w1.dtype
    if x.dtype != target_dt:
        x = x.to(target_dt)
    if x.ndim == 2:
        return torch.ops.starvla.cublaslt_fwd_triple(x, w1, w2, w3)
    orig_shape = x.shape
    y1, y2, y3 = torch.ops.starvla.cublaslt_fwd_triple(x.reshape(-1, orig_shape[-1]), w1, w2, w3)
    return (
        y1.view(*orig_shape[:-1], w1.shape[0]),
        y2.view(*orig_shape[:-1], w2.shape[0]),
        y3.view(*orig_shape[:-1], w3.shape[0]),
    )


def cublaslt_linear_fast(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-graph-break cublasLt linear for use inside torch.compile (requires is_available() called once prior).

    Aligns input/bias to `weight.dtype` (BF16 for Qwen3-VL Vision/LLM, FP32 for Action DiT)
    without calling `torch.is_autocast_enabled` (which causes Dynamo graph breaks).
    """
    target_dt = weight.dtype
    if x.dtype != target_dt:
        x = x.to(target_dt)
    b = None if bias is None else (bias if bias.dtype == target_dt else bias.to(target_dt))
    # Keep FP32 bias addition/reduction in Python so Inductor fuses +bias with GELU/LN in fwd
    # and dy.sum(0) into Triton reductions in bwd (cuBLASLt FP32 BGRADB lacks fast heuristics).
    if b is not None and target_dt == torch.float32:
        if x.ndim == 2:
            return torch.ops.starvla.cublaslt_fwd(x, weight, None) + b
        orig_shape = x.shape
        out_2d = torch.ops.starvla.cublaslt_fwd(x.reshape(-1, orig_shape[-1]), weight, None)
        return out_2d.view(*orig_shape[:-1], weight.shape[0]) + b
    if x.ndim == 2:
        return torch.ops.starvla.cublaslt_fwd(x, weight, b)
    orig_shape = x.shape
    out_2d = torch.ops.starvla.cublaslt_fwd(x.reshape(-1, orig_shape[-1]), weight, b)
    return out_2d.view(*orig_shape[:-1], weight.shape[0])


def cublaslt_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Drop-in lossless replacement for `F.linear(x, weight, bias)` using autotuned cuBLASLt."""
    if (
        x.device.type != "cuda"
        or x.dtype not in (torch.float32, torch.bfloat16)
        or _load_ext() is None
    ):
        return F.linear(x, weight, bias)
    return cublaslt_linear_fast(x, weight, bias)
