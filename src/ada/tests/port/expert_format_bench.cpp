// tests/port/expert_format_bench.cpp - decode time of one expert format against another on this card: the grouped kernels as
// a peer card runs them, on random weights at the DeepSeek-V4.1-Flash shape (5120 x 2304), blobs rotated past the L2.
//     build/port_expert_format_bench          every format the V41 1214 XQ-EXL3 pack holds
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = xolotl::kernels;
static void ck(cudaError_t e, int line) {
    if (e != cudaSuccess) { std::fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(e)); std::exit(1); }
}
#define CK(x) ck((x), __LINE__)

int main() {
    const int H = 5120, FF = 2304;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    struct F { const char* name; int gu, d; };
    const F fmts[] = {{"EXL3 1.5", 163, 163}, {"EXL3 2.0", 164, 164}, {"EXL3 3.0", 166, 166},
                      {"Q2_0", 42, 42}, {"Q3_K", 11, 11}, {"MXFP4", 39, 39},
                      {"IQ2XXS/MX", 16, 39}, {"IQ3XXS/MX", 18, 39}, {"IQ3XXS/3S", 18, 21}, {"IQ2_S/MX", 17, 39}};
    const std::pair<int, int> shapes[] = {{1, 1}, {3, 1}, {6, 1}, {6, 2}, {6, 4}};
    const size_t cap = (size_t) 1 << 30;
    std::vector<uint8_t> rnd(cap / 4);
    std::mt19937_64 rng(5);
    for (size_t i = 0; i + 8 <= rnd.size(); i += 8) { const uint64_t v = rng(); std::copy_n((const uint8_t*) &v, 8, rnd.data() + i); }
    uint8_t *w = nullptr, *q8 = nullptr;
    void* scr = nullptr;
    float *x = nullptr, *out = nullptr;
    CK(cudaMalloc(&w, cap / 4)); CK(cudaMalloc(&scr, cap / 4)); CK(cudaMalloc(&q8, 1 << 20));
    CK(cudaMalloc(&x, 64 * H * 4)); CK(cudaMalloc(&out, 64 * H * 4));
    CK(cudaMemcpy(w, rnd.data(), rnd.size(), cudaMemcpyHostToDevice));
    std::vector<float> hx(64 * H);
    for (auto& v : hx) v = (float) ((int) (rng() % 2001) - 1000) * 1e-3f;
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::printf("%-9s %6s", "us/call", "MB");
    for (auto [g, p] : shapes) std::printf("  %dx%d    ", g, p);
    std::printf(" (experts x tokens)\n");
    for (const F& f : fmts) {
        const bool x3 = f.gu >= 160;
        const auto L = x3 ? k::exl3_expert_layout(f.gu, f.d, H, FF) : k::native_expert_layout(f.gu, f.d, H, FF);
        if (!x3 && !k::native_expert_supported(f.gu, f.d, H, FF)) { std::printf("%-9s not supported\n", f.name); continue; }
        const size_t stride = (L.bytes + 255) / 256 * 256;
        const int pool = (int) (rnd.size() / stride);
        std::printf("%-9s %6.1f", f.name, (double) L.bytes / 1e6);
        for (auto [g, p] : shapes) {
            const int rot = pool / g, ne = g * p;
            std::vector<unsigned long long> tab((size_t) rot * g);
            for (size_t i = 0; i < tab.size(); ++i) tab[i] = (unsigned long long) (w + stride * i);
            std::vector<int32_t> m(256);   // start, count, dst, tok
            for (int i = 0; i <= g; ++i) m[i] = i * p;
            m[32] = g;
            for (int i = 0; i < ne; ++i) { m[64 + i] = i; m[128 + i] = i % p; }
            unsigned long long* dt; int32_t* dm;
            CK(cudaMalloc(&dt, tab.size() * 8)); CK(cudaMalloc(&dm, m.size() * 4));
            CK(cudaMemcpy(dt, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dm, m.data(), m.size() * 4, cudaMemcpyHostToDevice));
            auto run = [&](int i) {
                const auto* t = dt + (size_t) (i % rot) * g;
                if (x3) k::exl3_expert_grouped(L, t, dm, dm + 32, dm + 64, dm + 128, g, ne, x, scr, out, s, 0);
                else {
                    k::quantize_q8_1_rows(x, p, H, q8, s);
                    k::native_expert_grouped(L, t, dm, dm + 32, dm + 64, dm + 128, g, ne, q8, scr, out, s);
                }
            };
            for (int i = 0; i < 20; ++i) run(i);
            CK(cudaEventRecord(e0, s));
            for (int i = 0; i < 200; ++i) run(i);
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            std::printf("  %7.1f", 1e3 * ms / 200);
            cudaFree(dt); cudaFree(dm);
        }
        std::printf("\n");
    }
    return 0;
}
