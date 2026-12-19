// test_ds41_exl3_cross (llm-server fork, 19 Dec 2026): exl3::expert_grouped on --device2 (a V100, sm_70: the shuffle
// MMA in exl3_gemv.cu) against the same kernel on --device (tensor cores), on real XQ-EXL3 expert records.
//
//   test_ds41_exl3_cross --exl3 DIR/<stem>.exl3 [--device 0] [--device2 1] [--per-class 8] [--iters 50]
//
// Reads exl3_experts.txt + experts.exl3 (records inside the first file of the blob only).  PASS: rel max err <= 2e-2.
#include "strata/kernels/exl3.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
namespace x3 = strata::kernels::exl3;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
struct Dev {
    int id; cudaStream_t s; float* scr; std::vector<void*> blobs;
    float *x = nullptr, *o = nullptr; unsigned long long* ptr = nullptr; int32_t *st = nullptr, *ng = nullptr, *dst = nullptr, *tok = nullptr;
};
int main(int argc, char** argv) {
    std::string dir; int d0 = 0, d1 = 1, per = 8, iters = 50;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&] { return std::string(argv[++i]); };
        if (a == "--exl3") dir = nx(); else if (a == "--device") d0 = std::atoi(nx().c_str());
        else if (a == "--device2") d1 = std::atoi(nx().c_str()); else if (a == "--per-class") per = std::atoi(nx().c_str());
        else if (a == "--iters") iters = std::atoi(nx().c_str());
    }
    std::ifstream idx(dir + "/exl3_experts.txt");
    std::ifstream blob(dir + "/experts.exl3", std::ios::binary);
    if (!idx || !blob) { std::fprintf(stderr, "need %s/exl3_experts.txt and experts.exl3\n", dir.c_str()); return 2; }
    blob.seekg(0, std::ios::end); const long long bsz = (long long) blob.tellg();
    std::map<std::pair<int, int>, std::vector<std::pair<long long, long long>>> cls;   // (k2gu, k2dn) -> (offset, bytes)
    std::string line;
    while (std::getline(idx, line)) {
        if (line.empty() || line[0] == 35) continue;
        std::istringstream is(line); long long L, E, off, by; int kg, ku, kd, cb;
        is >> L >> E >> off >> by >> kg >> ku >> kd >> cb;
        if (kg != ku || off + by > bsz) continue;
        auto& v = cls[{kg, kd}]; if ((int) v.size() < per) v.push_back({off, by});
    }
    const int H = 5120, F = 2304, cap = 64; const float limit = 10.0f;
    Dev dv[2] = {{d0}, {d1}};
    for (Dev& d : dv) {
        cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, d.id)); CK(cudaSetDevice(d.id));
        std::printf("device %d %s sm_%d%d\n", d.id, p.name, p.major, p.minor);
        CK(cudaStreamCreate(&d.s)); CK(cudaMalloc(&d.scr, x3::expert_scratch_floats(cap, H, F) * 4));
    }
    bool all_ok = true;
    for (auto& kv : cls) {
        if (kv.second.size() < 6) continue;
        std::vector<std::vector<char>> h;
        for (auto& r : kv.second) { std::vector<char> b((size_t) r.second); blob.seekg(r.first); blob.read(b.data(), r.second); h.push_back(b); }
        for (Dev& d : dv) { CK(cudaSetDevice(d.id)); d.blobs.clear();
            for (auto& b : h) { void* p; CK(cudaMalloc(&p, b.size())); CK(cudaMemcpy(p, b.data(), b.size(), cudaMemcpyHostToDevice)); d.blobs.push_back(p); } }
        struct Case { const char* name; int nt, ng; };
        const Case cases[] = {{"one", 1, 1}, {"decode6", 1, 6}, {"verify5x6", 5, 6}, {"prompt10x6", 10, 6}};
        for (const Case& c : cases) {
            if (c.ng > (int) h.size()) continue;
            std::mt19937 rng(77 + c.nt * 10 + c.ng); std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> hx((size_t) c.nt * H); for (float& v : hx) v = nd(rng);
            std::vector<int32_t> start, dst, tok;
            for (int g = 0; g < c.ng; ++g) { start.push_back((int32_t) dst.size());
                for (int t = 0; t < c.nt; ++t) { tok.push_back(t); dst.push_back((int32_t) dst.size()); } }
            start.push_back((int32_t) dst.size());
            const int ne = (int) dst.size(), ng = c.ng;
            std::vector<float> out[2]; float us[2];
            for (int k = 0; k < 2; ++k) {
                Dev& d = dv[k]; CK(cudaSetDevice(d.id));
                std::vector<unsigned long long> ptr; for (int g = 0; g < ng; ++g) ptr.push_back((unsigned long long) (uintptr_t) d.blobs[(size_t) g]);
                CK(cudaMalloc(&d.x, hx.size() * 4)); CK(cudaMemcpy(d.x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMalloc(&d.o, (size_t) ne * H * 4));
                CK(cudaMalloc(&d.ptr, 8 * ptr.size())); CK(cudaMemcpy(d.ptr, ptr.data(), 8 * ptr.size(), cudaMemcpyHostToDevice));
                CK(cudaMalloc(&d.st, 4 * start.size())); CK(cudaMemcpy(d.st, start.data(), 4 * start.size(), cudaMemcpyHostToDevice));
                CK(cudaMalloc(&d.ng, 4)); CK(cudaMemcpy(d.ng, &ng, 4, cudaMemcpyHostToDevice));
                CK(cudaMalloc(&d.dst, 4 * ne)); CK(cudaMemcpy(d.dst, dst.data(), 4 * ne, cudaMemcpyHostToDevice));
                CK(cudaMalloc(&d.tok, 4 * ne)); CK(cudaMemcpy(d.tok, tok.data(), 4 * ne, cudaMemcpyHostToDevice));
                auto run = [&] { CK(x3::expert_grouped(d.ptr, d.st, d.ng, d.dst, d.tok, ng, ne, d.x, H, H, F, d.scr, d.o, d.s, limit)); };
                run(); CK(cudaStreamSynchronize(d.s));
                out[k].resize((size_t) ne * H); CK(cudaMemcpy(out[k].data(), d.o, out[k].size() * 4, cudaMemcpyDeviceToHost));
                cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
                CK(cudaEventRecord(a, d.s)); for (int i = 0; i < iters; ++i) run(); CK(cudaEventRecord(b, d.s));
                CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); us[k] = 1000.f * ms / iters;
                for (void* p : {(void*) d.x, (void*) d.o, (void*) d.ptr, (void*) d.st, (void*) d.ng, (void*) d.dst, (void*) d.tok}) cudaFree(p);
            }
            double mx = 0, md = 0, se = 0, sr = 0; bool fin = true;
            for (size_t i = 0; i < out[0].size(); ++i) {
                if (!std::isfinite(out[1][i])) fin = false;
                mx = std::max(mx, (double) std::fabs(out[0][i])); md = std::max(md, (double) std::fabs(out[0][i] - out[1][i]));
                se += (double) (out[0][i] - out[1][i]) * (out[0][i] - out[1][i]); sr += (double) out[0][i] * out[0][i];
            }
            const double rel = md / std::max(mx, 1e-12), rrms = std::sqrt(se / std::max(sr, 1e-30));
            const bool ok = fin && rel <= 2e-2; all_ok = all_ok && ok;
            std::printf("class %d_%d %-10s entries %3d: rel max %.2e rms %.2e %s | dev%d %8.1f us  dev%d %8.1f us\n", kv.first.first,
                        kv.first.second, c.name, ne, rel, rrms, ok ? "OK" : "FAIL", d0, us[0], d1, us[1]);
        }
        for (Dev& d : dv) { CK(cudaSetDevice(d.id)); for (void* p : d.blobs) cudaFree(p); }
    }
    std::printf("%s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
