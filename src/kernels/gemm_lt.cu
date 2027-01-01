#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>
#include <cstring>
#include <cstdio>

namespace {

struct LtHandle {
    cublasLtHandle_t lt;
    void* ws;
    size_t ws_bytes;
};

enum GemmKind : uint32_t {
    KIND_MXFP8_BF16 = 0,
    KIND_BF16_BF16 = 1,
    KIND_BF16_F32 = 2,
    KIND_MXFP8_F32 = 3,
};

struct CacheEntry {
    uint32_t valid;
    uint32_t kind;
    int M, N, K;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t aL, bL, cL;
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulHeuristicResult_t heur;
};

constexpr int CACHE_CAP = 2048;
CacheEntry g_cache[CACHE_CAP];
int g_cache_count = 0;

void destroy_entry(CacheEntry& e) {
    if (!e.valid) return;
    if (e.pref) cublasLtMatmulPreferenceDestroy(e.pref);
    if (e.aL) cublasLtMatrixLayoutDestroy(e.aL);
    if (e.bL) cublasLtMatrixLayoutDestroy(e.bL);
    if (e.cL) cublasLtMatrixLayoutDestroy(e.cL);
    if (e.op) cublasLtMatmulDescDestroy(e.op);
    e.valid = 0;
}

CacheEntry* find_entry(uint32_t kind, int M, int N, int K) {
    for (int i = 0; i < g_cache_count; ++i) {
        CacheEntry& e = g_cache[i];
        if (e.valid && e.kind == kind && e.M == M && e.N == N && e.K == K) return &e;
    }
    return nullptr;
}

// Logical GEMM: Y[M][N] = X[M][K] * W[N][K]^T, all row-major.
// cuBLASLt computes column-major C' = A' * B' with A' = W (N x K), B' = X^T (K x M),
// C' = Y^T (N x M) stored column-major, which is exactly Y row-major [M][N].
int create_desc_layouts(
    cudaDataType_t ab_type, cudaDataType_t out_type, int scale_mode,
    int M, int N, int K, void* dSA, void* dSB, size_t ws_bytes,
    cublasLtMatmulDesc_t* out_op,
    cublasLtMatrixLayout_t* out_aL,
    cublasLtMatrixLayout_t* out_bL,
    cublasLtMatrixLayout_t* out_cL,
    cublasLtMatmulPreference_t* out_pref)
{
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t aL = nullptr, bL = nullptr, cL = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (st == CUBLAS_STATUS_SUCCESS && scale_mode >= 0) {
        cublasLtMatmulMatrixScale_t sm = (scale_mode == 2) ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 : CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));
    }
    // A' = W (N x K) stored row-major [N][K] -> column-major K x N with ld=K.
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&aL, ab_type, K, N, K);
    // B' = X^T (K x M) stored as X row-major [M][K] -> column-major K x M with ld=K.
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&bL, ab_type, K, M, K);
    // C' = Y^T (N x M) column-major with ld=N -> row-major Y [M][N].
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&cL, out_type, N, M, N);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceCreate(&pref);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (aL) cublasLtMatrixLayoutDestroy(aL);
        if (bL) cublasLtMatrixLayoutDestroy(bL);
        if (cL) cublasLtMatrixLayoutDestroy(cL);
        if (op) cublasLtMatmulDescDestroy(op);
        return (int)st;
    }
    *out_op = op; *out_aL = aL; *out_bL = bL; *out_cL = cL; *out_pref = pref;
    return 0;
}

struct HeurPref {
    uint32_t kind;
    int M, N, K;
    int idx;
};

static const HeurPref kHeurPrefs[] = {
    // M = 4096
    { KIND_MXFP8_BF16, 4096, 18432, 3072, 4 },
    { KIND_MXFP8_BF16, 4096, 4608, 3072, 3 },
    { KIND_MXFP8_BF16, 4096, 3072, 4096, 3 },
    { KIND_MXFP8_BF16, 4096, 3072, 12288, 2 },
    { KIND_MXFP8_BF16, 4096, 4096, 3072, 3 },
    { KIND_BF16_BF16, 4096, 768, 3072, 2 },
    { KIND_BF16_BF16, 4096, 3072, 768, 5 },
    { KIND_BF16_F32, 4096, 512, 3072, 1 },
    { KIND_BF16_BF16, 4096, 132, 3072, 3 },
    // M = 8192
    { KIND_MXFP8_BF16, 8192, 4608, 3072, 3 },
    { KIND_MXFP8_BF16, 8192, 3072, 4096, 4 },
    { KIND_MXFP8_BF16, 8192, 12288, 3072, 3 },
    { KIND_MXFP8_BF16, 8192, 4096, 3072, 2 },
    // M = 16384
    { KIND_MXFP8_BF16, 16384, 18432, 3072, 2 },
    { KIND_MXFP8_BF16, 16384, 12288, 3072, 1 },
    { KIND_MXFP8_BF16, 16384, 512, 3072, 2 },
    // M = 32768
    { KIND_MXFP8_BF16, 32768, 18432, 3072, 1 },
    { KIND_MXFP8_BF16, 32768, 12288, 3072, 1 },
    { KIND_MXFP8_BF16, 32768, 3072, 12288, 3 },
    { KIND_MXFP8_BF16, 32768, 4096, 3072, 4 },
    { KIND_MXFP8_BF16, 32768, 512, 3072, 3 },
    { KIND_BF16_BF16, 32768, 768, 3072, 1 },
};

static int preferred_heur_index(uint32_t kind, int M, int N, int K) {
    for (size_t i = 0; i < sizeof(kHeurPrefs) / sizeof(kHeurPrefs[0]); ++i) {
        const HeurPref& p = kHeurPrefs[i];
        if (p.kind == kind && p.M == M && p.N == N && p.K == K) return p.idx;
    }
    return -1;
}

int pick_heuristic_det(cublasLtHandle_t lt, cublasLtMatmulDesc_t op,
                        cublasLtMatrixLayout_t aL, cublasLtMatrixLayout_t bL,
                        cublasLtMatrixLayout_t cL, cublasLtMatmulPreference_t pref,
                        uint32_t kind, int M, int N, int K,
                        cublasLtMatmulHeuristicResult_t* out_heur)
{
    cublasLtMatmulHeuristicResult_t heur[8];
    int found = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, op, aL, bL, cL, cL, pref, 8, heur, &found);
    if (st != CUBLAS_STATUS_SUCCESS || found <= 0) return (st != CUBLAS_STATUS_SUCCESS) ? (int)st : -1;
    int chosen = -1;
    int pref_idx = preferred_heur_index(kind, M, N, K);
    if (pref_idx >= 0 && pref_idx < found) {
        int splitk = -1, red = -1; size_t sw = 0;
        cublasLtMatmulAlgoConfigGetAttribute(&heur[pref_idx].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sw);
        cublasLtMatmulAlgoConfigGetAttribute(&heur[pref_idx].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sw);
        if (splitk == 1 && red == 0) chosen = pref_idx;
    }
    if (chosen < 0) {
        for (int i = 0; i < found; ++i) {
            int splitk = -1, red = -1; size_t sw = 0;
            cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sw);
            cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sw);
            if (splitk == 1 && red == 0) { chosen = i; break; }
        }
    }
    if (chosen < 0) chosen = 0;
    *out_heur = heur[chosen];
    return 0;
}

CacheEntry* get_or_create(LtHandle* h, uint32_t kind, int M, int N, int K,
                          void* dSA, void* dSB, void* dW, void* dX, void* dY)
{
    CacheEntry* found = find_entry(kind, M, N, K);
    if (found) {
        if (kind == KIND_MXFP8_BF16 || kind == KIND_MXFP8_F32) {
            cublasLtMatmulDescSetAttribute(found->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
            cublasLtMatmulDescSetAttribute(found->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));
        }
        return found;
    }
    if (g_cache_count >= CACHE_CAP) return nullptr;
    bool is_mx = (kind == KIND_MXFP8_BF16 || kind == KIND_MXFP8_F32);
    cudaDataType_t ab_type = is_mx ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    cudaDataType_t out_type = (kind == KIND_BF16_F32 || kind == KIND_MXFP8_F32) ? CUDA_R_32F : CUDA_R_16BF;
    int scale_mode = is_mx ? 2 : -1;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t aL = nullptr, bL = nullptr, cL = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    int rc = create_desc_layouts(ab_type, out_type, scale_mode, M, N, K, dSA, dSB, h->ws_bytes, &op, &aL, &bL, &cL, &pref);
    if (rc != 0) return nullptr;
    cublasLtMatmulHeuristicResult_t heur;
    rc = pick_heuristic_det(h->lt, op, aL, bL, cL, pref, kind, M, N, K, &heur);
    if (rc != 0) {
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(aL);
        cublasLtMatrixLayoutDestroy(bL);
        cublasLtMatrixLayoutDestroy(cL);
        cublasLtMatmulDescDestroy(op);
        return nullptr;
    }
    CacheEntry& e = g_cache[g_cache_count++];
    e.valid = 1; e.kind = kind; e.M = M; e.N = N; e.K = K;
    e.op = op; e.aL = aL; e.bL = bL; e.cL = cL; e.pref = pref; e.heur = heur;
    return &e;
}

} // namespace

extern "C" void* nc_lt_create() {
    LtHandle* h = new LtHandle();
    h->ws_bytes = 64ull * 1024ull * 1024ull;
    h->ws = nullptr;
    if (cudaMalloc(&h->ws, h->ws_bytes) != cudaSuccess) { delete h; return nullptr; }
    h->lt = nullptr;
    if (cublasLtCreate(&h->lt) != CUBLAS_STATUS_SUCCESS) { cudaFree(h->ws); delete h; return nullptr; }
    return h;
}

extern "C" void nc_lt_destroy(void* handle) {
    LtHandle* h = static_cast<LtHandle*>(handle);
    if (!h) return;
    for (int i = 0; i < g_cache_count; ++i) destroy_entry(g_cache[i]);
    g_cache_count = 0;
    if (h->lt) cublasLtDestroy(h->lt);
    if (h->ws) cudaFree(h->ws);
    delete h;
}

extern "C" int nc_lt_mxfp8_bf16(void* handle, const void* X_fp8, const void* X_scale,
                                const void* W_fp8, const void* W_scale, void* Y_bf16,
                                int M, int N, int K, void* stream)
{
    LtHandle* h = static_cast<LtHandle*>(handle);
    if (!h || M <= 0 || N <= 0 || K <= 0) return -1;
    void* dSA = const_cast<void*>(W_scale);
    void* dSB = const_cast<void*>(X_scale);
    void* dW = const_cast<void*>(W_fp8);
    void* dX = const_cast<void*>(X_fp8);
    CacheEntry* e = get_or_create(h, KIND_MXFP8_BF16, M, N, K, dSA, dSB, dW, dX, Y_bf16);
    if (!e) return -2;
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(h->lt, e->op, &alpha, dW, e->aL, dX, e->bL,
                                       &beta, Y_bf16, e->cL, Y_bf16, e->cL, &e->heur.algo,
                                       h->ws, h->ws_bytes, static_cast<cudaStream_t>(stream));
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

extern "C" int nc_lt_mxfp8_f32(void* handle, const void* X_fp8, const void* X_scale,
                                const void* W_fp8, const void* W_scale, void* Y_f32,
                                int M, int N, int K, void* stream)
{
    LtHandle* h = static_cast<LtHandle*>(handle);
    if (!h || M <= 0 || N <= 0 || K <= 0) return -1;
    void* dSA = const_cast<void*>(W_scale);
    void* dSB = const_cast<void*>(X_scale);
    void* dW = const_cast<void*>(W_fp8);
    void* dX = const_cast<void*>(X_fp8);
    CacheEntry* e = get_or_create(h, KIND_MXFP8_F32, M, N, K, dSA, dSB, dW, dX, Y_f32);
    if (!e) return -2;
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(h->lt, e->op, &alpha, dW, e->aL, dX, e->bL,
                                       &beta, Y_f32, e->cL, Y_f32, e->cL, &e->heur.algo,
                                       h->ws, h->ws_bytes, static_cast<cudaStream_t>(stream));
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

extern "C" int nc_lt_bf16_bf16(void* handle, const void* X, const void* W, void* Y,
                               int M, int N, int K, void* stream)
{
    LtHandle* h = static_cast<LtHandle*>(handle);
    if (!h || M <= 0 || N <= 0 || K <= 0) return -1;
    void* dW = const_cast<void*>(W);
    void* dX = const_cast<void*>(X);
    CacheEntry* e = get_or_create(h, KIND_BF16_BF16, M, N, K, nullptr, nullptr, dW, dX, Y);
    if (!e) return -2;
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(h->lt, e->op, &alpha, dW, e->aL, dX, e->bL,
                                       &beta, Y, e->cL, Y, e->cL, &e->heur.algo,
                                       h->ws, h->ws_bytes, static_cast<cudaStream_t>(stream));
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

extern "C" int nc_lt_bf16_f32(void* handle, const void* X, const void* W, void* Y,
                              int M, int N, int K, void* stream)
{
    LtHandle* h = static_cast<LtHandle*>(handle);
    if (!h || M <= 0 || N <= 0 || K <= 0) return -1;
    void* dW = const_cast<void*>(W);
    void* dX = const_cast<void*>(X);
    CacheEntry* e = get_or_create(h, KIND_BF16_F32, M, N, K, nullptr, nullptr, dW, dX, Y);
    if (!e) return -2;
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(h->lt, e->op, &alpha, dW, e->aL, dX, e->bL,
                                       &beta, Y, e->cL, Y, e->cL, &e->heur.algo,
                                       h->ws, h->ws_bytes, static_cast<cudaStream_t>(stream));
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

// Prewarm heuristic choices and force lazy kernel loading for BF16 and MXFP8 shapes.
extern "C" int nc_lt_prewarm_all(void* handle) {
    LtHandle* h = static_cast<LtHandle*>(handle);
    if (!h) return -1;
    struct Shape { int N, K, out_f32; };
    const Shape bf16_shapes[] = {
        {512, 3072, 1},
        {512, 3072, 0},
        {768, 3072, 0},
        {3072, 768, 0},
        {132, 3072, 0},
        {96, 3072, 0},
        {18432, 3072, 0},
        {3072, 1536, 0},
        {4608, 3072, 0},
        {3072, 4096, 0},
        {12288, 3072, 0},
        {3072, 12288, 0},
        {4096, 3072, 0},
    };
    struct MxShape { int N, K; };
    const MxShape mx_shapes[] = {
        {18432, 3072},
        {3072, 1536},
        {512, 3072},
        {4608, 3072},
        {3072, 4096},
        {12288, 3072},
        {3072, 12288},
        {4096, 3072},
        {3072, 4096},
    };
    const int maxM = 8192;
    const int maxN = 18432;
    const int maxK = 12288;
    void *dX = nullptr, *dW = nullptr, *dY = nullptr, *dSA = nullptr, *dSB = nullptr;
    if (cudaMalloc(&dX, (size_t)maxM * maxK * 2) != cudaSuccess) return -2;
    if (cudaMalloc(&dW, (size_t)maxN * maxK * 2) != cudaSuccess) { cudaFree(dX); return -2; }
    if (cudaMalloc(&dY, (size_t)maxM * maxN * 2) != cudaSuccess) { cudaFree(dX); cudaFree(dW); return -2; }
    if (cudaMalloc(&dSA, (size_t)maxN * (maxK / 32)) != cudaSuccess) { cudaFree(dX); cudaFree(dW); cudaFree(dY); return -2; }
    if (cudaMalloc(&dSB, (size_t)maxM * (maxK / 32)) != cudaSuccess) { cudaFree(dX); cudaFree(dW); cudaFree(dY); cudaFree(dSA); return -2; }
    cudaMemset(dX, 0x38, (size_t)maxM * maxK * 2);
    cudaMemset(dW, 0x38, (size_t)maxN * maxK * 2);
    cudaMemset(dSA, 127, (size_t)maxN * (maxK / 32));
    cudaMemset(dSB, 127, (size_t)maxM * (maxK / 32));
    int rc = 0;
    for (int M = 256; M <= 8192; M += 256) {
        for (const Shape& s : bf16_shapes) {
            if (find_entry(s.out_f32 ? KIND_BF16_F32 : KIND_BF16_BF16, M, s.N, s.K)) continue;
            CacheEntry* e = get_or_create(h, s.out_f32 ? KIND_BF16_F32 : KIND_BF16_BF16, M, s.N, s.K,
                                          nullptr, nullptr, nullptr, nullptr, nullptr);
            if (!e) { rc = -2; break; }
        }
        if (rc != 0) break;
    }
    const int mx_Ms[] = {2048, 4096, 8192};
    for (int mi = 0; mi < 3 && rc == 0; ++mi) {
        int M = mx_Ms[mi];
        for (const MxShape& s : mx_shapes) {
            CacheEntry* e = get_or_create(h, KIND_MXFP8_BF16, M, s.N, s.K, dSA, dSB, dW, dX, dY);
            if (!e) { rc = -2; break; }
            float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasLtMatmul(h->lt, e->op, &alpha, dW, e->aL, dX, e->bL,
                                               &beta, dY, e->cL, dY, e->cL, &e->heur.algo,
                                               h->ws, h->ws_bytes, 0);
            if (st != CUBLAS_STATUS_SUCCESS) { rc = (int)st; break; }
        }
    }
    const int bf_Ms[] = {2048, 4096, 8192};
    for (int mi = 0; mi < 3 && rc == 0; ++mi) {
        int M = bf_Ms[mi];
        for (const Shape& s : bf16_shapes) {
            CacheEntry* e = get_or_create(h, s.out_f32 ? KIND_BF16_F32 : KIND_BF16_BF16, M, s.N, s.K,
                                          nullptr, nullptr, nullptr, nullptr, nullptr);
            if (!e) { rc = -2; break; }
            float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasLtMatmul(h->lt, e->op, &alpha, dW, e->aL, dX, e->bL,
                                               &beta, dY, e->cL, dY, e->cL, &e->heur.algo,
                                               h->ws, h->ws_bytes, 0);
            if (st != CUBLAS_STATUS_SUCCESS) { rc = (int)st; break; }
        }
    }
    if (rc == 0) cudaDeviceSynchronize();
    cudaFree(dX); cudaFree(dW); cudaFree(dY); cudaFree(dSA); cudaFree(dSB);
    return rc;
}
