// ds41_remote_tcp.cpp - carries Xolotl's STRATA_DS41_REMOTE helper protocol (ds41_remote.hpp, shared memory) over TCP,
// so ds41_helper can run on another machine (two-box experiment: engine on llm-server, helper on the gaming PC's RTX 5080).
//
//   helper side (next to ds41_helper, Windows or Linux):
//       ds41_remote_tcp --helper-side [--name ds41_remote] (--listen 5041 | --connect HOST:5041)
//     opens the helper's segment like the engine would, waits for ready, then serves one engine at a time.
//   engine side (next to ds41_generate):
//       ds41_remote_tcp --engine-side [--name ds41_remote] (--connect 10.0.0.2:5041 | --listen 5041)
//     creates the segment the engine opens (STRATA_DS41_REMOTE=<name>), fills it from the helper's hello, serves ready=1,
//     and forwards each request: header + entries + x rows up, status + out rows down.
//
// Wire format (little-endian, host order on x86):
//   hello  (helper -> engine): Hello, then holds[n_layers * n_experts] bytes
//   request(engine -> helper): Req, ent_expert[n_ent] i32, ent_tok[n_ent] i32, x[nt * n_embd] f32 (or f16 with --f16)
//   reply  (helper -> engine): Rep, out[n_ent * n_embd] f32 (or f16) when status == 0
// No prompt-chunk segment (<name>_chunk): the engine then runs prompts without the helper (its message says so); use
// STRATA_DS41_REMOTE_DUP=1 so the RAM arena keeps the helper's experts for prompts.
//
// Build:  Linux   g++ -O2 -std=c++17 -I<xolotl>/tools/v41/engine ds41_remote_tcp.cpp -o ds41_remote_tcp -lpthread -lrt
//         Windows cl /O2 /std:c++17 /EHsc /I<xolotl>\tools\v41\engine ds41_remote_tcp.cpp ws2_32.lib
#ifdef _WIN32
// winsock2 must come before windows.h (which ds41_remote.hpp includes)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
#endif
#include "ds41_remote.hpp"

#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
#include <immintrin.h>
#define DS41_HAVE_F16C 1   // hardware f16 <-> f32 (round to nearest even, as the scalar code): -mf16c / /arch:AVX2
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
typedef SOCKET sock_t;
#define SOCK_BAD INVALID_SOCKET
static void sock_close(sock_t s) { closesocket(s); }
static int sock_err() { return WSAGetLastError(); }
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <errno.h>
typedef int sock_t;
#define SOCK_BAD (-1)
static void sock_close(sock_t s) { ::close(s); }
static int sock_err() { return errno; }
#endif

using namespace strata::v41;

namespace {

struct Hello {
    uint32_t magic = 0x44533454;   // "DS4T"
    uint32_t version = 3;          // 3: kind 3 (ping), kind 1 with pad = 1 (weights up, per-token sums back)
    int64_t n_layers = 0, n_experts = 0, n_embd = 0, held = 0, held_bytes = 0;
    int32_t f16 = 0, pad = 0;
    int64_t cap_tok = 0, cap_ent = 0;   // the helper's prompt-chunk segment (0 = none)
};
// kind 1 = a layer call (nt rows; pad 1 = ent_w follows ent_tok, the reply is one weighted sum per token),
// 2 = a prompt chunk (nt = rows), 3 = ping (version 3: Rep status 0 = the helper is serving)
struct Req { int32_t kind, layer, nt, n_ent, f16, pad; };
struct Rep { int32_t status, n_ent, f16, pad; };

/// the helper's heartbeat: it serves and has shown life lately (a helper that died leaves ready = 1 behind)
static bool helper_alive(const Ds41RemoteShm& S, double stale_ms) {
    return S.ready.load(std::memory_order_acquire) == 1 && (double) (ds41_mono_ms() - S.beat_ms.load(std::memory_order_relaxed)) < stale_ms;
}

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static constexpr size_t kPiece = (size_t) 4 << 20;
bool send_all(sock_t s, const void* p, size_t n) {
    const char* c = (const char*) p;
    while (n > 0) {
        // 4 MB pieces: one huge send/recv ran at 290-385 MB/s on the 5GbE, 4 MB loops at 610 (tcpbench.py, 2026-11-01)
#ifdef _WIN32
        const int k = send(s, c, (int) std::min<size_t>(n, kPiece), 0);
#else
        const ssize_t k = send(s, c, std::min<size_t>(n, kPiece), MSG_NOSIGNAL);
#endif
        if (k <= 0) return false;
        c += k;
        n -= (size_t) k;
    }
    return true;
}
bool recv_all(sock_t s, void* p, size_t n) {
    char* c = (char*) p;
    while (n > 0) {
#ifdef _WIN32
        const int k = recv(s, c, (int) std::min<size_t>(n, kPiece), 0);
#else
        const ssize_t k = recv(s, c, std::min<size_t>(n, kPiece), MSG_WAITALL);
#endif
        if (k <= 0) return false;
        c += k;
        n -= (size_t) k;
    }
    return true;
}
void tune(sock_t s) {
    int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*) &one, sizeof(one));
    int buf = 8 << 20;
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, (const char*) &buf, sizeof(buf));
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, (const char*) &buf, sizeof(buf));
}

// f16 <-> f32 (round to nearest even), for --f16
uint16_t f32_to_f16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t) (sign | 0x7c00u | (man ? 0x200u : 0));
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t h = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((uint32_t) exp << 10) | (man >> 13);
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return (uint16_t) (sign | h);
}
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ffu, x;
    if (exp == 0) {
        if (man == 0) x = sign;
        else { exp = 127 - 15 + 1; while (!(man & 0x400u)) { man <<= 1; --exp; } man &= 0x3ffu; x = sign | (exp << 23) | (man << 13); }
    } else if (exp == 31) x = sign | 0x7f800000u | (man << 13);
    else x = sign | ((exp - 15 + 127) << 23) | (man << 13);
    float f; std::memcpy(&f, &x, 4);
    return f;
}

static void cvt_to_f16(const float* f, uint16_t* h, size_t i0, size_t i1) {
    size_t i = i0;
#ifdef DS41_HAVE_F16C
    for (; i + 8 <= i1; i += 8)
        _mm_storeu_si128((__m128i*) (h + i), _mm256_cvtps_ph(_mm256_loadu_ps(f + i), _MM_FROUND_TO_NEAREST_INT));
#endif
    for (; i < i1; ++i) h[i] = f32_to_f16(f[i]);
}
static void cvt_to_f32(const uint16_t* h, float* f, size_t i0, size_t i1) {
    size_t i = i0;
#ifdef DS41_HAVE_F16C
    for (; i + 8 <= i1; i += 8) _mm256_storeu_ps(f + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (h + i))));
#endif
    for (; i < i1; ++i) f[i] = f16_to_f32(h[i]);
}
static int cvt_threads(size_t n) {
    static const int hw = (int) std::max(1u, std::thread::hardware_concurrency());
    return n > (1u << 20) ? std::min(8, hw) : 1;
}
void to_f16(const float* f, uint16_t* h, size_t n) {
    const int nth = cvt_threads(n);
    std::vector<std::thread> th;
    for (int q = 1; q < nth; ++q) th.emplace_back([=]() { cvt_to_f16(f, h, n * q / nth, n * (q + 1) / nth); });
    cvt_to_f16(f, h, 0, n / nth);
    for (auto& t : th) t.join();
}
/// Helper side: the per-token weighted sums of the helper's per-entry rows, one row per token in the order the tokens
/// first appear in the entries (the engine puts row q into the parts row of that token's first entry, weight 1).
/// Returns the row count, -1 on a bad token id.
static int token_sums(const int32_t* et, const float* ew, const float* out, int ne, int nt, int64_t H, std::vector<float>& csum) {
    std::vector<int32_t> tokq((size_t) nt, -1), qtok;
    qtok.reserve((size_t) ne);
    for (int p = 0; p < ne; ++p) {
        const int32_t t = et[p];
        if (t < 0 || t >= nt) return -1;
        if (tokq[(size_t) t] < 0) { tokq[(size_t) t] = (int32_t) qtok.size(); qtok.push_back(t); }
    }
    const int nq = (int) qtok.size();
    std::vector<int32_t> start((size_t) nq + 1, 0), ord((size_t) ne);
    for (int p = 0; p < ne; ++p) ++start[(size_t) tokq[(size_t) et[p]] + 1];
    for (int q = 0; q < nq; ++q) start[(size_t) q + 1] += start[(size_t) q];
    {
        std::vector<int32_t> cur(start.begin(), start.end() - 1);
        for (int p = 0; p < ne; ++p) ord[(size_t) cur[(size_t) tokq[(size_t) et[p]]]++] = p;
    }
    csum.resize((size_t) nq * (size_t) H);
    auto work = [&](int q0, int q1) {
        for (int q = q0; q < q1; ++q) {
            float* d = csum.data() + (size_t) q * (size_t) H;
            const int p0 = start[(size_t) q], p1 = start[(size_t) q + 1];
            {
                const float wgt = ew[ord[(size_t) p0]];
                const float* src = out + (size_t) ord[(size_t) p0] * (size_t) H;
                for (int64_t i = 0; i < H; ++i) d[i] = wgt * src[i];
            }
            for (int k = p0 + 1; k < p1; ++k) {
                const float wgt = ew[ord[(size_t) k]];
                const float* src = out + (size_t) ord[(size_t) k] * (size_t) H;
                for (int64_t i = 0; i < H; ++i) d[i] += wgt * src[i];
            }
        }
    };
    const int nth = (int64_t) ne * H > (1 << 20) ? cvt_threads((size_t) ne * (size_t) H) : 1;
    std::vector<std::thread> th;
    for (int t = 1; t < nth; ++t) th.emplace_back([=]() { work(nq * t / nth, nq * (t + 1) / nth); });
    work(0, nq / nth);
    for (auto& t : th) t.join();
    return nq;
}

void to_f32(const uint16_t* h, float* f, size_t n) {
    const int nth = cvt_threads(n);
    std::vector<std::thread> th;
    for (int q = 1; q < nth; ++q) th.emplace_back([=]() { cvt_to_f32(h, f, n * q / nth, n * (q + 1) / nth); });
    cvt_to_f32(h, f, 0, n / nth);
    for (auto& t : th) t.join();
}

struct Args {
    bool helper_side = false, engine_side = false, f16 = false, chunk_f32 = false, no_chunk = false, no_sums = false;
    bool persist = false;            // engine side: the shadow engine's bridge (see engine_side_persist)
    int64_t chunk_cap_tok = 12288;   // --persist: the prompt-chunk segment's rows (the helper may take fewer: lim_tok)
    double ping_ms = 300, dead_ms = 2500;   // --persist: ping when idle this long; no answer in dead_ms = the PC is gone
    std::string name = "ds41_remote", connect;
    int listen = 0;
};
bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (k == "--helper-side") a.helper_side = true;
        else if (k == "--engine-side") a.engine_side = true;
        else if (k == "--name") a.name = next();
        else if (k == "--listen") a.listen = std::atoi(next().c_str());
        else if (k == "--connect") a.connect = next();
        else if (k == "--f16") a.f16 = true;
        else if (k == "--chunk-f32") a.chunk_f32 = true;   // prompt-chunk rows as f32 (default f16: half the bytes)
        else if (k == "--no-sums") a.no_sums = true;   // engine side: the old reply (one row per entry) instead of per-token sums
        else if (k == "--no-chunk") a.no_chunk = true;     // do not carry the prompt-chunk segment
        else if (k == "--persist") a.persist = true;
        else if (k == "--chunk-cap") a.chunk_cap_tok = std::atoll(next().c_str());
        else if (k == "--ping-ms") a.ping_ms = std::atof(next().c_str());
        else if (k == "--dead-ms") a.dead_ms = std::atof(next().c_str());
        else { std::fprintf(stderr, "ds41_remote_tcp: unknown argument %s\n", k.c_str()); return false; }
    }
    return a.helper_side != a.engine_side && (a.listen > 0) != !a.connect.empty() && !(a.persist && (!a.engine_side || a.no_sums));
}

/// SO_RCVTIMEO / SO_SNDTIMEO: a peer that vanished (power, BSOD: no FIN) fails the next recv / send instead of hanging it
void set_timeouts(sock_t s, int ms) {
#ifdef _WIN32
    DWORD t = (DWORD) ms;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*) &t, sizeof(t));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char*) &t, sizeof(t));
#else
    timeval tv{ms / 1000, (ms % 1000) * 1000};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

// spin on an atomic until it differs from `last`, or stop is set; tight for kSpinMs after the last event, then short naps
// (a decode's requests come 2-5 ms apart; on Windows a nap is a scheduler tick unless timeBeginPeriod(1), so the tight
// window must cover the gap: a 15 ms nap in the middle of a decode was the 17-19 ms round-trip spikes)
static double kSpinMs = 50.0;
template <class F>
void wait_change(F changed, const std::atomic<int32_t>* stop, double& last_event_ms) {
    for (;;) {
        if (changed()) { last_event_ms = now_ms(); return; }
        if (stop && stop->load(std::memory_order_relaxed)) return;
        if (now_ms() - last_event_ms > kSpinMs) std::this_thread::sleep_for(std::chrono::microseconds(200));
        else ds41_remote_pause();
    }
}

// one TCP link: --listen PORT accepts the first peer, --connect HOST:PORT retries every 5 s until the peer is up
sock_t open_link(const Args& a) {
    if (a.listen > 0) {
        static sock_t ls = SOCK_BAD;
        if (ls == SOCK_BAD) {
            ls = socket(AF_INET, SOCK_STREAM, 0);
            int one = 1;
            setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*) &one, sizeof(one));
            sockaddr_in sa{};
            sa.sin_family = AF_INET;
            sa.sin_addr.s_addr = htonl(INADDR_ANY);
            sa.sin_port = htons((uint16_t) a.listen);
            if (ls == SOCK_BAD) { std::fprintf(stderr, "ds41_remote_tcp: socket: %d\n", sock_err()); return SOCK_BAD; }
            int tries = 0;
            while (bind(ls, (sockaddr*) &sa, sizeof(sa)) != 0) {   // the previous listener may still be going away
                if (++tries > 30) { std::fprintf(stderr, "ds41_remote_tcp: bind %d: %d\n", a.listen, sock_err()); return SOCK_BAD; }
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
            if (listen(ls, 1) != 0) { std::fprintf(stderr, "ds41_remote_tcp: listen %d: %d\n", a.listen, sock_err()); return SOCK_BAD; }
            std::fprintf(stderr, "ds41_remote_tcp: listening on port %d\n", a.listen);
        }
        for (;;) {
            sockaddr_in ca{};
#ifdef _WIN32
            int cl = sizeof(ca);
#else
            socklen_t cl = sizeof(ca);
#endif
            sock_t c = accept(ls, (sockaddr*) &ca, &cl);
            if (c == SOCK_BAD) { std::fprintf(stderr, "ds41_remote_tcp: accept: %d\n", sock_err()); continue; }
            char ip[64];
            inet_ntop(AF_INET, &ca.sin_addr, ip, sizeof(ip));
            std::fprintf(stderr, "ds41_remote_tcp: peer connected from %s\n", ip);
            tune(c);
            return c;
        }
    }
    const size_t colon = a.connect.rfind(':');
    if (colon == std::string::npos) { std::fprintf(stderr, "ds41_remote_tcp: --connect HOST:PORT\n"); return SOCK_BAD; }
    const std::string host = a.connect.substr(0, colon), port = a.connect.substr(colon + 1);
    for (;;) {
        addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
            std::fprintf(stderr, "ds41_remote_tcp: cannot resolve %s\n", host.c_str());
            return SOCK_BAD;
        }
        sock_t c = socket(AF_INET, SOCK_STREAM, 0);
        const bool ok = c != SOCK_BAD && connect(c, res->ai_addr, (int) res->ai_addrlen) == 0;
        freeaddrinfo(res);
        if (ok) { std::fprintf(stderr, "ds41_remote_tcp: connected to %s:%s\n", host.c_str(), port.c_str()); tune(c); return c; }
        if (c != SOCK_BAD) sock_close(c);
        std::fprintf(stderr, "ds41_remote_tcp: connect %s:%s failed (%d) - retrying in 5 s\n", host.c_str(), port.c_str(), sock_err());
        std::this_thread::sleep_for(std::chrono::seconds(5));
    }
}

// ---- helper side -----------------------------------------------------------------------------------------------
// Serves one engine at a time.  A helper that stops (exits, hangs, or its heartbeat goes stale) ends the link: the
// engine side sees the peer go and computes alone; this side then waits for a helper again and reconnects.
int helper_side(const Args& a) {
    static const double kHelperStaleMs = 5000.0;   // the helper beats every ~100 ms when idle; a long chunk holds it longer
    static const double kDecodeTimeoutMs = 3000.0, kChunkTimeoutMs = 60000.0;
    std::vector<uint16_t> ch16, h16;
    std::vector<uint8_t> creq, reqbuf;
    std::vector<float> csum;
    for (;;) {
        std::string err;
        Ds41RemoteMap map;
        // the helper creates the segment; wait for it (it may still be loading) then for ready and a fresh heartbeat
        for (;;) {
            if (map.open(a.name, false, err, sizeof(Ds41RemoteShm))) {
                const Ds41RemoteShm& S0 = *map.shm();
                if (S0.magic == Ds41RemoteShm::kMagic && S0.version == Ds41RemoteShm::kVersion && helper_alive(S0, kHelperStaleMs)) break;
                if (S0.ready.load() == -1) std::fprintf(stderr, "ds41_remote_tcp: the helper failed (ready=-1) - waiting for a new one\n");
                map.close();
            } else {
                std::fprintf(stderr, "ds41_remote_tcp: %s - waiting for ds41_helper\n", err.c_str());
            }
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
        Ds41RemoteShm& S = *map.shm();
        const int64_t H = S.n_embd, NP = S.n_layers * S.n_experts;
        std::fprintf(stderr, "ds41_remote_tcp: helper holds %lld experts (%.2f GiB), %lld layers x %lld experts, n_embd %lld\n",
                     (long long) S.held, S.held_bytes / 1073741824.0, (long long) S.n_layers, (long long) S.n_experts, (long long) H);
        // the helper's prompt-chunk segment (its --chunk-tok > 0)
        Ds41RemoteMap cmap;
        Ds41RemoteChunk* C = nullptr;
        if (!a.no_chunk && cmap.open(a.name + "_chunk", false, err, 0)) {
            C = (Ds41RemoteChunk*) cmap.data();
            if (C->magic != Ds41RemoteChunk::kMagic || C->n_embd != H) { std::fprintf(stderr, "ds41_remote_tcp: the chunk segment does not match - not carried\n"); C = nullptr; }
            else std::fprintf(stderr, "ds41_remote_tcp: prompt chunks too (up to %lld rows, %lld entries)\n", (long long) C->cap_tok, (long long) C->cap_ent);
        }
        h16.resize((size_t) std::max(Ds41RemoteShm::kMaxTok, Ds41RemoteShm::kMaxEnt) * (size_t) H);
        bool helper_gone = false;
        while (!helper_gone) {
            sock_t c = open_link(a);
            if (c == SOCK_BAD) return 1;
            if (!helper_alive(S, kHelperStaleMs)) { sock_close(c); helper_gone = true; break; }
            Hello hl;
            hl.n_layers = S.n_layers; hl.n_experts = S.n_experts; hl.n_embd = H; hl.held = S.held; hl.held_bytes = S.held_bytes;
            hl.f16 = a.f16 ? 1 : 0;
            hl.cap_tok = C ? C->cap_tok : 0;
            hl.cap_ent = C ? C->cap_ent : 0;
            if (!send_all(c, &hl, sizeof(hl)) || !send_all(c, S.holds, (size_t) NP)) { sock_close(c); continue; }
            int64_t served = 0;
            double busy = 0, t0 = now_ms();
            // wait for the helper to finish request `r` of `done`; false = it did not in `ms` (or it is gone)
            auto wait_done = [&](const std::atomic<int64_t>& done, int64_t r, double ms) {
                const double tw = now_ms();
                double ev = tw;
                for (;;) {
                    if (done.load(std::memory_order_acquire) == r) return true;
                    if (now_ms() - tw > ms || S.ready.load(std::memory_order_relaxed) != 1) return false;
                    if (now_ms() - ev > kSpinMs) std::this_thread::sleep_for(std::chrono::microseconds(200));
                    else ds41_remote_pause();
                }
            };
            for (;;) {
                Req rq;
                if (!recv_all(c, &rq, sizeof(rq))) break;
                if (rq.layer < 0 && rq.kind != 3) break;   // engine says goodbye
                if (rq.kind == 3) {   // ---- ping (version 3): is the helper still there ----
                    const bool up = helper_alive(S, kHelperStaleMs);
                    Rep rp{up ? 0 : 1, 0, 0, 0};
                    if (!send_all(c, &rp, sizeof(rp))) break;
                    if (!up) { std::fprintf(stderr, "ds41_remote_tcp: the helper stopped beating - link closed\n"); helper_gone = true; break; }
                    continue;
                }
                if (rq.kind == 2) {   // ---- a prompt chunk: into the helper's chunk segment, wait, rows (or per-token sums) back ----
                    if (!C || rq.nt <= 0 || rq.nt > C->cap_tok || rq.n_ent <= 0 || rq.n_ent > C->cap_ent) {
                        std::fprintf(stderr, "ds41_remote_tcp: bad chunk request (rows %d entries %d)\n", rq.nt, rq.n_ent);
                        break;
                    }
                    const bool sums = rq.pad == 1;   // the request carries the weights: reply with one weighted row per token
                    const size_t eb = (size_t) rq.n_ent * (sums ? 12 : 8);
                    const size_t xb = rq.f16 ? (size_t) rq.nt * H * 2 : (size_t) rq.nt * H * 4;
                    creq.resize(eb + xb);
                    if (!recv_all(c, creq.data(), creq.size())) break;
                    const double tr = now_ms();
                    std::memcpy(C->ent_expert(), creq.data(), (size_t) rq.n_ent * 4);
                    std::memcpy(C->ent_tok(), creq.data() + (size_t) rq.n_ent * 4, (size_t) rq.n_ent * 4);
                    const float* ew = sums ? (const float*) (creq.data() + (size_t) rq.n_ent * 8) : nullptr;
                    if (rq.f16) to_f32((const uint16_t*) (creq.data() + eb), C->x(), (size_t) rq.nt * H);
                    else std::memcpy(C->x(), creq.data() + eb, xb);
                    C->layer = rq.layer; C->n = rq.nt; C->n_ent = rq.n_ent;
                    const double ta = now_ms();
                    const int64_t cr = C->req.load() + 1;
                    C->req.store(cr, std::memory_order_release);
                    const bool fin = wait_done(C->done, cr, kChunkTimeoutMs);
                    int status = fin ? C->status.load(std::memory_order_relaxed) : (int) kDs41RemoteTimeout, nout = rq.n_ent;
                    const double tb = now_ms();
                    double ts = tb;
                    if (sums && status == 0) {
                        nout = token_sums(C->ent_tok(), ew, C->out(), rq.n_ent, rq.nt, H, csum);
                        if (nout < 0) { status = 7; nout = 0; }
                        ts = now_ms();
                    }
                    Rep rp{status, nout, rq.f16, sums ? 1 : 0};
                    double tc = ts;
                    if (!send_all(c, &rp, sizeof(rp))) break;
                    if (rp.status == 0) {
                        const float* src = sums ? csum.data() : C->out();
                        const size_t no = (size_t) nout * H;
                        if (rq.f16) { ch16.resize(no); to_f16(src, ch16.data(), no); tc = now_ms(); if (!send_all(c, ch16.data(), no * 2)) break; }
                        else if (!send_all(c, src, no * 4)) break;
                    }
                    if (rq.nt >= 1024)
                        std::fprintf(stderr, "ds41_remote_tcp: chunk layer %d: %d rows, %d entries: rows in cvt %.0f ms, helper %.0f ms, sums %.0f ms (%d rows), out cvt %.0f + send %.0f ms\n", rq.layer, rq.nt,
                                     rq.n_ent, ta - tr, tb - ta, ts - tb, nout, tc - ts, now_ms() - tc);
                    if (!fin) { std::fprintf(stderr, "ds41_remote_tcp: the helper did not finish a prompt chunk in %.0f s - link closed\n", kChunkTimeoutMs / 1000.0); helper_gone = true; break; }
                    continue;
                }
                if (rq.nt <= 0 || rq.nt > Ds41RemoteShm::kMaxTok || rq.n_ent <= 0 || rq.n_ent > Ds41RemoteShm::kMaxEnt) {
                    std::fprintf(stderr, "ds41_remote_tcp: bad request (layer %d nt %d n_ent %d)\n", rq.layer, rq.nt, rq.n_ent);
                    break;
                }
                const bool sums = rq.pad == 1;   // version 3: the weights come along, one weighted row per token goes back
                const size_t eb = (size_t) rq.n_ent * (sums ? 12 : 8);
                const size_t xb = rq.f16 ? (size_t) rq.nt * H * 2 : (size_t) rq.nt * H * 4;
                reqbuf.resize(eb + xb);
                if (!recv_all(c, reqbuf.data(), reqbuf.size())) break;
                const double ta = now_ms();
                std::memcpy(S.ent_expert, reqbuf.data(), (size_t) rq.n_ent * 4);
                std::memcpy(S.ent_tok, reqbuf.data() + (size_t) rq.n_ent * 4, (size_t) rq.n_ent * 4);
                const float* ew = sums ? (const float*) (reqbuf.data() + (size_t) rq.n_ent * 8) : nullptr;
                if (rq.f16) cvt_to_f32((const uint16_t*) (reqbuf.data() + eb), S.x, 0, (size_t) rq.nt * H);
                else std::memcpy(S.x, reqbuf.data() + eb, xb);
                S.layer = rq.layer; S.nt = rq.nt; S.n_ent = rq.n_ent; S.has_w = 0;
                const int64_t r = S.req.load() + 1;
                S.req.store(r, std::memory_order_release);
                const bool fin = wait_done(S.done, r, kDecodeTimeoutMs);
                int status = fin ? S.status.load(std::memory_order_relaxed) : (int) kDs41RemoteTimeout, nout = rq.n_ent;
                const float* src = S.out;
                if (sums && status == 0) {
                    nout = token_sums(S.ent_tok, ew, S.out, rq.n_ent, rq.nt, H, csum);
                    if (nout < 0) { status = 7; nout = 0; }
                    src = csum.data();
                }
                Rep rp{status, nout, rq.f16, sums ? 1 : 0};
                const size_t no = (size_t) nout * (size_t) H;
                busy += now_ms() - ta;
                if (!send_all(c, &rp, sizeof(rp))) break;
                if (status == 0) {
                    if (rq.f16) {
                        if (h16.size() < no) h16.resize(no);
                        cvt_to_f16(src, h16.data(), 0, no);
                        if (!send_all(c, h16.data(), no * 2)) break;
                    } else if (!send_all(c, src, no * 4)) break;
                }
                if (!fin) { std::fprintf(stderr, "ds41_remote_tcp: the helper did not answer in %.0f ms - link closed\n", kDecodeTimeoutMs); helper_gone = true; break; }
                if (++served % 20000 == 0) {
                    std::fprintf(stderr, "ds41_remote_tcp: %lld requests, helper %.1f us each, %.1f req/s\n", (long long) served,
                                 1000.0 * busy / 20000.0, 20000.0 * 1000.0 / (now_ms() - t0));
                    busy = 0; t0 = now_ms();
                }
            }
            sock_close(c);
            std::fprintf(stderr, "ds41_remote_tcp: engine disconnected after %lld requests\n", (long long) served);
        }
        // the helper is gone: let go of its segments and wait for the next one
    }
}

// ---- engine side -----------------------------------------------------------------------------------------------
int engine_side(const Args& a) {
    std::string err;
    Ds41RemoteMap map;
    if (!map.open(a.name, true, err, sizeof(Ds41RemoteShm))) { std::fprintf(stderr, "ds41_remote_tcp: %s\n", err.c_str()); return 1; }
    Ds41RemoteShm& S = *map.shm();
    std::memset(&S, 0, sizeof(Ds41RemoteShm));   // ready 0: the engine waits
    S.magic = Ds41RemoteShm::kMagic;
    S.version = Ds41RemoteShm::kVersion;

    sock_t c = open_link(a);
    if (c == SOCK_BAD) return 1;
    Hello hl;
    if (!recv_all(c, &hl, sizeof(hl)) || hl.magic != 0x44533454 || (hl.version != 2 && hl.version != 3)) {
        std::fprintf(stderr, "ds41_remote_tcp: bad hello from the helper side\n");
        return 1;
    }
    if (hl.n_embd > Ds41RemoteShm::kMaxEmbd || hl.n_layers * hl.n_experts > Ds41RemoteShm::kMaxPairs) {
        std::fprintf(stderr, "ds41_remote_tcp: the helper's model exceeds the segment's limits\n");
        return 1;
    }
    const int64_t H = hl.n_embd, NP = hl.n_layers * hl.n_experts;
    if (!recv_all(c, S.holds, (size_t) NP)) { std::fprintf(stderr, "ds41_remote_tcp: hello holds[] cut short\n"); return 1; }
    const bool f16 = a.f16 || hl.f16;
    S.n_layers = hl.n_layers; S.n_experts = hl.n_experts; S.n_embd = H; S.held = hl.held; S.held_bytes = hl.held_bytes;
    // the prompt-chunk segment the engine opens, sized like the helper's
    Ds41RemoteMap cmap;
    Ds41RemoteChunk* C = nullptr;
    const bool cf16 = !a.chunk_f32;
    if (!a.no_chunk && hl.cap_tok > 0 && hl.cap_ent > 0) {
        const size_t cb = Ds41RemoteChunk::size_for(hl.cap_tok, hl.cap_ent, H, !a.no_sums);
        if (cmap.open(a.name + "_chunk", true, err, cb)) {
            C = (Ds41RemoteChunk*) cmap.data();
            std::memset(C, 0, Ds41RemoteChunk::kHead);
            C->has_w = a.no_sums ? 0 : 1;   // the engine writes the top-k weights, the helper side returns per-token sums
            C->bytes = (int64_t) cb; C->cap_tok = hl.cap_tok; C->cap_ent = hl.cap_ent; C->n_embd = H;
            C->req.store(0); C->done.store(0); C->status.store(0);
            C->magic = Ds41RemoteChunk::kMagic;
            std::fprintf(stderr, "ds41_remote_tcp: prompt-chunk segment %s_chunk: %lld rows, %lld entries, %.0f MB (%s rows on the wire, %s back)\n",
                         a.name.c_str(), (long long) hl.cap_tok, (long long) hl.cap_ent, cb / 1e6, cf16 ? "f16" : "f32", a.no_sums ? "entry rows" : "per-token sums");
        } else std::fprintf(stderr, "ds41_remote_tcp: %s - prompts run without the helper\n", err.c_str());
    }
    std::vector<uint8_t> cbuf;
    std::vector<uint16_t> ch16;
    int64_t clast = C ? C->req.load() : 0;
    int64_t cp_n = 0;
    double cp_send = 0, cp_wait = 0, cp_recv = 0, cp_out = 0, cp_in = 0, cp_cvt = 0;
    S.ready.store(1, std::memory_order_release);
    std::fprintf(stderr, "ds41_remote_tcp: helper holds %lld experts (%.2f GiB); segment %s ready (%s rows)\n",
                 (long long) hl.held, hl.held_bytes / 1073741824.0, a.name.c_str(), f16 ? "f16" : "f32");

    std::vector<uint8_t> buf;
    std::vector<uint16_t> h16((size_t) Ds41RemoteShm::kMaxEnt * (size_t) H);
    int64_t last = S.req.load(), served = 0;
    double ev = now_ms(), rtt = 0, rtt_max = 0, t0 = now_ms(), rtt_all = 0, ent_all = 0, bytes_all = 0;
    int64_t n_all = 0;
    for (;;) {
        int64_t r;
        bool chunk = false;
        wait_change([&] { chunk = C && C->req.load(std::memory_order_acquire) != clast; return chunk || (r = S.req.load(std::memory_order_acquire)) != last; }, &S.stop, ev);
        if (chunk) {   // ---- a prompt chunk: header + entries (+ weights) + rows out; entry rows or per-token sums back ----
            const int64_t cr = C->req.load(std::memory_order_acquire);
            const int n = (int) C->n, ne = C->n_ent, layer = C->layer;
            int status = 1;
            const double ta = now_ms();
            if (n > 0 && n <= C->cap_tok && ne > 0 && ne <= C->cap_ent && layer >= 0 && layer < hl.n_layers) {
                const bool sums = C->has_w != 0;
                const size_t eb = (size_t) ne * (sums ? 12 : 8);
                const size_t xb = cf16 ? (size_t) n * H * 2 : (size_t) n * H * 4;
                cbuf.resize(sizeof(Req) + eb + xb);
                Req rq{2, layer, n, ne, cf16 ? 1 : 0, sums ? 1 : 0};
                std::memcpy(cbuf.data(), &rq, sizeof(rq));
                std::memcpy(cbuf.data() + sizeof(Req), C->ent_expert(), (size_t) ne * 4);
                std::memcpy(cbuf.data() + sizeof(Req) + (size_t) ne * 4, C->ent_tok(), (size_t) ne * 4);
                if (sums) std::memcpy(cbuf.data() + sizeof(Req) + (size_t) ne * 8, C->ent_w(), (size_t) ne * 4);
                const double t_c0 = now_ms();
                if (cf16) to_f16(C->x(), (uint16_t*) (cbuf.data() + sizeof(Req) + eb), (size_t) n * H);
                else std::memcpy(cbuf.data() + sizeof(Req) + eb, C->x(), xb);
                Rep rp;
                const double t_s0 = now_ms();
                cp_cvt += t_s0 - t_c0;
                if (!send_all(c, cbuf.data(), cbuf.size())) { std::fprintf(stderr, "ds41_remote_tcp: connection lost\n"); S.ready.store(-1); return 1; }
                const double t_s1 = now_ms();
                if (!recv_all(c, &rp, sizeof(rp))) { std::fprintf(stderr, "ds41_remote_tcp: connection lost\n"); S.ready.store(-1); return 1; }
                const double t_s2 = now_ms();
                status = rp.status;
                size_t ob = 0;
                double t_w = t_s2;
                if (status == 0) {
                    const int nrow = rp.pad == 1 ? rp.n_ent : ne;   // per-token sums: one row per token with an entry here
                    if (nrow < 0 || nrow > ne || (rp.pad == 1) != sums) { std::fprintf(stderr, "ds41_remote_tcp: bad chunk reply (%d rows, kind %d)\n", nrow, rp.pad); S.ready.store(-1); return 1; }
                    const size_t no = (size_t) nrow * H;
                    if (rp.f16) {
                        ch16.resize(no);
                        if (!recv_all(c, ch16.data(), no * 2)) { std::fprintf(stderr, "ds41_remote_tcp: connection lost\n"); S.ready.store(-1); return 1; }
                        t_w = now_ms();
                        to_f32(ch16.data(), C->out(), no);
                        ob = no * 2;
                    } else {
                        if (!recv_all(c, C->out(), no * 4)) { std::fprintf(stderr, "ds41_remote_tcp: connection lost\n"); S.ready.store(-1); return 1; }
                        t_w = now_ms();
                        ob = no * 4;
                    }
                }
                const double t_s3 = now_ms();
                // chunk profile: where the round trip goes (the f16 conversions are inside send / recv)
                cp_n++; cp_send += t_s1 - t_s0; cp_wait += t_s2 - t_s1; cp_recv += t_s3 - t_s2; cp_out += (double) cbuf.size(); cp_in += (double) ob;
                if (n >= 1024)
                    std::fprintf(stderr, "ds41_remote_tcp: chunk layer %d: %d rows, %d entries: cvt %.0f + send %.0f ms (%.1f MB = %.0f MB/s), helper+wait %.0f ms, recv %.0f ms (%.1f MB = %.0f MB/s) + cvt %.0f ms\n",
                                 layer, n, ne, t_s0 - t_c0, t_s1 - t_s0, cbuf.size() / 1e6, cbuf.size() / 1e3 / std::max(0.01, t_s1 - t_s0), t_s2 - t_s1,
                                 t_w - t_s2, ob / 1e6, ob / 1e3 / std::max(0.01, t_w - t_s2), t_s3 - t_w);
                if (cp_n % 40 == 0) {
                    std::fprintf(stderr, "ds41_remote_tcp: chunks %lld: per call cvt %.1f + send %.1f ms (%.2f MB), helper+wait %.1f ms, recv+cvt %.1f ms (%.2f MB)\n",
                                 (long long) cp_n, cp_cvt / 40, cp_send / 40, cp_out / 40 / 1e6, cp_wait / 40, cp_recv / 40, cp_in / 40 / 1e6);
                    cp_send = cp_wait = cp_recv = cp_out = cp_in = cp_cvt = 0;
                }
            }
            C->status.store(status, std::memory_order_relaxed);
            C->done.store(cr, std::memory_order_release);
            clast = cr;
            if (n >= 1024) std::fprintf(stderr, "ds41_remote_tcp: chunk layer %d: %d rows, %d entries, status %d: %.0f ms round trip\n", layer, n, ne, status, now_ms() - ta);
            ev = now_ms();
            continue;
        }
        if (S.stop.load(std::memory_order_relaxed)) {
            // the engine exits; keep serving the next engine (the real helper does the same)
            std::fprintf(stderr, "ds41_remote_tcp: engine stopped after %lld requests: %.1f entries/request, round trip %.0f us avg, %.1f MB moved - waiting for the next\n",
                         (long long) served, n_all ? ent_all / n_all : 0.0, n_all ? 1000.0 * rtt_all / n_all : 0.0, bytes_all / 1e6);
            rtt_all = ent_all = bytes_all = 0; n_all = 0; served = 0;
            S.stop.store(0);
            ev = now_ms();
            continue;
        }
        const double ta = now_ms();
        const int nt = S.nt, ne = S.n_ent, layer = S.layer;
        int status = 1;
        if (nt > 0 && nt <= Ds41RemoteShm::kMaxTok && ne > 0 && ne <= Ds41RemoteShm::kMaxEnt && layer >= 0 && layer < hl.n_layers) {
            const size_t xb = f16 ? (size_t) nt * H * 2 : (size_t) nt * H * 4;
            buf.resize(sizeof(Req) + (size_t) ne * 8 + xb);
            Req rq{1, layer, nt, ne, f16 ? 1 : 0, 0};
            std::memcpy(buf.data(), &rq, sizeof(rq));
            std::memcpy(buf.data() + sizeof(Req), S.ent_expert, (size_t) ne * 4);
            std::memcpy(buf.data() + sizeof(Req) + (size_t) ne * 4, S.ent_tok, (size_t) ne * 4);
            if (f16) {
                uint16_t* h = (uint16_t*) (buf.data() + sizeof(Req) + (size_t) ne * 8);
                for (size_t i = 0; i < (size_t) nt * H; ++i) h[i] = f32_to_f16(S.x[i]);
            } else std::memcpy(buf.data() + sizeof(Req) + (size_t) ne * 8, S.x, xb);
            Rep rp;
            if (!send_all(c, buf.data(), buf.size()) || !recv_all(c, &rp, sizeof(rp))) {
                std::fprintf(stderr, "ds41_remote_tcp: connection lost\n");
                S.ready.store(-1);
                return 1;
            }
            status = rp.status;
            if (status == 0) {
                if (rp.f16) {
                    if (!recv_all(c, h16.data(), (size_t) ne * H * 2)) { std::fprintf(stderr, "ds41_remote_tcp: connection lost\n"); S.ready.store(-1); return 1; }
                    for (size_t i = 0; i < (size_t) ne * H; ++i) S.out[i] = f16_to_f32(h16[i]);
                } else if (!recv_all(c, S.out, (size_t) ne * H * 4)) { std::fprintf(stderr, "ds41_remote_tcp: connection lost\n"); S.ready.store(-1); return 1; }
            }
        }
        S.status.store(status, std::memory_order_relaxed);
        S.done.store(r, std::memory_order_release);
        last = r;
        const double d = now_ms() - ta;
        rtt += d;
        rtt_max = std::max(rtt_max, d);
        rtt_all += d; ++n_all; ent_all += ne; bytes_all += (double) buf.size() + 16.0 + (f16 ? 2.0 : 4.0) * (double) ne * (double) H;
        if (++served % 500 == 0) {
            std::fprintf(stderr, "ds41_remote_tcp: %lld requests: round trip %.0f us avg, %.0f us max; %.0f req/s\n", (long long) served,
                         1000.0 * rtt / 500.0, 1000.0 * rtt_max, 500.0 * 1000.0 / (now_ms() - t0));
            rtt = rtt_max = 0;
            t0 = now_ms();
        }
    }
}

// ---- engine side, persistent (--persist): the bridge of a shadow engine (STRATA_DS41_REMOTE_SHADOW) -----------------
// The segments exist from the start and outlive any PC: ready = 1 only while a helper side is connected and answering.
// A link that goes (peer closed, a send / recv timed out, no pong in --dead-ms) closes out what was in flight
// (done = req, status kDs41RemoteAbandoned: the engine keeps its own rows), sets ready = 0, and the bridge listens
// again.  beat_ms = the last sign of life of the PC (any reply, a pong every --ping-ms when idle); the engine treats a
// stale one as no PC.  Each new connection bumps conn_gen after its holds[] are in place.  Both directions carry f16
// rows; both kinds of request carry the top-k weights and come back as one weighted sum per token.
static uint64_t random_instance() {
    const uint64_t t = (uint64_t) std::chrono::high_resolution_clock::now().time_since_epoch().count();
    uint64_t x = t ^ ((uint64_t) (uintptr_t) &t << 17) ^ 0x9E3779B97F4A7C15ull;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33;
    return x ? x : 1;
}

int engine_side_persist(const Args& a) {
    std::string err;
#ifndef _WIN32
    shm_unlink(("/" + a.name).c_str());              // a fresh segment (an old one may still be mapped by an engine)
    shm_unlink(("/" + a.name + "_chunk").c_str());
#endif
    Ds41RemoteMap map;
    if (!map.open(a.name, true, err, sizeof(Ds41RemoteShm))) { std::fprintf(stderr, "ds41_remote_tcp: %s\n", err.c_str()); return 1; }
    Ds41RemoteShm& S = *map.shm();
    std::memset((void*) &S, 0, sizeof(Ds41RemoteShm));
    S.instance = random_instance();
    S.magic = Ds41RemoteShm::kMagic;
    S.version = Ds41RemoteShm::kVersion;   // n_layers / n_experts / n_embd: from the first hello (the engine checks them)
    std::fprintf(stderr, "ds41_remote_tcp: persistent segment %s (instance %llx): waiting for a PC\n", a.name.c_str(),
                 (unsigned long long) S.instance);
    Ds41RemoteMap cmap;
    Ds41RemoteChunk* C = nullptr;
    int64_t H = 0, NP = 0, served = 0;
    std::vector<uint8_t> buf;
    std::vector<uint16_t> h16;
    // close out what is in flight: the engine sees done == req with a status that means "compute it yourself"
    auto abandon = [&]() {
        if (S.req.load() != S.done.load()) { S.status.store(kDs41RemoteAbandoned); S.done.store(S.req.load(), std::memory_order_release); }
        if (C && C->req.load() != C->done.load()) { C->status.store(kDs41RemoteAbandoned); C->done.store(C->req.load(), std::memory_order_release); }
    };
    for (int64_t conn = 1;; ++conn) {
        S.ready.store(0, std::memory_order_release);
        if (C) C->lim_tok = C->lim_ent = 0;
        abandon();
        sock_t c = open_link(a);
        if (c == SOCK_BAD) return 1;
        set_timeouts(c, 10000);   // a vanished PC (no FIN) fails a recv in 10 s; the engine stops trusting it after STALE_MS
        Hello hl;
        if (!recv_all(c, &hl, sizeof(hl)) || hl.magic != 0x44533454 || hl.version != 3) {
            std::fprintf(stderr, "ds41_remote_tcp: bad hello (version %u; --persist needs a version 3 helper side)\n", hl.version);
            sock_close(c);
            continue;
        }
        if (hl.n_embd > Ds41RemoteShm::kMaxEmbd || hl.n_layers * hl.n_experts > Ds41RemoteShm::kMaxPairs ||
            (H && (hl.n_embd != H || hl.n_layers * hl.n_experts != NP))) {
            std::fprintf(stderr, "ds41_remote_tcp: the helper's model does not fit this segment - dropped\n");
            sock_close(c);
            continue;
        }
        std::vector<uint8_t> holds((size_t) (hl.n_layers * hl.n_experts));
        if (!recv_all(c, holds.data(), holds.size())) { std::fprintf(stderr, "ds41_remote_tcp: hello holds[] cut short\n"); sock_close(c); continue; }
        if (!H) {   // the first PC: the geometry, and the prompt-chunk segment (the engine maps it once, so it stays)
            H = hl.n_embd;
            NP = hl.n_layers * hl.n_experts;
            S.n_layers = hl.n_layers; S.n_experts = hl.n_experts; S.n_embd = H;
            const int64_t cap_tok = a.chunk_cap_tok, cap_ent = a.chunk_cap_tok * 8;
            // header, entries (+ weights), x[cap_tok rows], out[cap_tok rows] (per-token sums: at most one row a token)
            const size_t cb = Ds41RemoteChunk::kHead + (size_t) cap_ent * 12 + 4096 + (size_t) (2 * cap_tok) * (size_t) H * 4;
            if (!a.no_chunk && cmap.open(a.name + "_chunk", true, err, cb)) {
                C = (Ds41RemoteChunk*) cmap.data();
                std::memset((void*) C, 0, Ds41RemoteChunk::kHead);
                C->has_w = 1;
                C->bytes = (int64_t) cb; C->cap_tok = cap_tok; C->cap_ent = cap_ent; C->n_embd = H; C->out_rows = cap_tok;
                C->magic = Ds41RemoteChunk::kMagic;
                std::fprintf(stderr, "ds41_remote_tcp: prompt-chunk segment %s_chunk: %lld rows, %lld entries, %.0f MB\n", a.name.c_str(),
                             (long long) cap_tok, (long long) cap_ent, cb / 1e6);
            } else if (!a.no_chunk) std::fprintf(stderr, "ds41_remote_tcp: %s - prompts run without the helper\n", err.c_str());
        }
        std::memcpy(S.holds, holds.data(), holds.size());
        S.held = hl.held; S.held_bytes = hl.held_bytes;
        if (C) { C->lim_tok = std::min<int64_t>(C->cap_tok, hl.cap_tok); C->lim_ent = std::min<int64_t>(C->cap_ent, hl.cap_ent); }
        abandon();
        S.beat_ms.store(ds41_mono_ms(), std::memory_order_relaxed);
        S.conn_gen.store(conn, std::memory_order_release);
        S.ready.store(1, std::memory_order_release);
        std::fprintf(stderr, "ds41_remote_tcp: connection %lld: the PC holds %lld experts (%.2f GiB), prompt chunks up to %lld rows / %lld entries - ready\n",
                     (long long) conn, (long long) hl.held, hl.held_bytes / 1073741824.0, (long long) (C ? C->lim_tok : 0), (long long) (C ? C->lim_ent : 0));
        int64_t last = S.req.load(), clast = C ? C->req.load() : 0, n_dec = 0, n_chk = 0, n_late = 0;
        double ev = now_ms(), last_io = now_ms(), rtt = 0, rtt_max = 0;
        bool up = true;
        while (up) {
            // the next request, or a ping when the link has been quiet for ping_ms
            bool chunk = false, dec = false;
            for (;;) {
                if (C && C->req.load(std::memory_order_acquire) != clast) { chunk = true; break; }
                if (S.req.load(std::memory_order_acquire) != last) { dec = true; break; }
                if (now_ms() - last_io > a.ping_ms) break;
                if (now_ms() - ev > kSpinMs) std::this_thread::sleep_for(std::chrono::microseconds(200));
                else ds41_remote_pause();
            }
            if (!chunk && !dec) {   // ---- ping ----
                Req rq{3, -1, 0, 0, 0, 0};
                Rep rp{};
                const double tp = now_ms();
                if (!send_all(c, &rq, sizeof(rq)) || !recv_all(c, &rp, sizeof(rp)) || now_ms() - tp > a.dead_ms) {
                    std::fprintf(stderr, "ds41_remote_tcp: no answer to a ping - the PC is gone\n"); up = false; break;
                }
                if (rp.status != 0) { std::fprintf(stderr, "ds41_remote_tcp: the PC's helper is not serving - link closed\n"); up = false; break; }
                last_io = now_ms();
                S.beat_ms.store(ds41_mono_ms(), std::memory_order_relaxed);
                continue;
            }
            ev = now_ms();
            if (chunk) {   // ---- a prompt chunk: header + entries + weights + f16 rows out; per-token f16 sums back ----
                const int64_t cr = C->req.load(std::memory_order_acquire);
                const int n = (int) C->n, ne = C->n_ent, layer = C->layer;
                int status = 1, nrow = 0;
                const double ta = now_ms();
                if (n > 0 && n <= C->lim_tok && ne > 0 && ne <= C->lim_ent && layer >= 0 && layer < hl.n_layers) {
                    const size_t eb = (size_t) ne * 12, xb = (size_t) n * (size_t) H * 2;
                    buf.resize(sizeof(Req) + eb + xb);
                    Req rq{2, layer, n, ne, 1, 1};
                    std::memcpy(buf.data(), &rq, sizeof(rq));
                    std::memcpy(buf.data() + sizeof(Req), C->ent_expert(), (size_t) ne * 4);
                    std::memcpy(buf.data() + sizeof(Req) + (size_t) ne * 4, C->ent_tok(), (size_t) ne * 4);
                    std::memcpy(buf.data() + sizeof(Req) + (size_t) ne * 8, C->ent_w(), (size_t) ne * 4);
                    to_f16(C->x(), (uint16_t*) (buf.data() + sizeof(Req) + eb), (size_t) n * (size_t) H);
                    Rep rp{};
                    if (!send_all(c, buf.data(), buf.size()) || !recv_all(c, &rp, sizeof(rp))) { up = false; std::fprintf(stderr, "ds41_remote_tcp: connection lost (chunk)\n"); }
                    else {
                        status = rp.status;
                        if (status == 0) {
                            nrow = rp.n_ent;
                            if (rp.pad != 1 || nrow < 0 || nrow > n || nrow > C->out_rows) { std::fprintf(stderr, "ds41_remote_tcp: bad chunk reply (%d rows, kind %d)\n", nrow, rp.pad); up = false; status = 1; }
                            else {
                                const size_t no = (size_t) nrow * (size_t) H;
                                if (h16.size() < no) h16.resize(no);
                                if (!recv_all(c, h16.data(), no * 2)) { up = false; status = kDs41RemoteAbandoned; std::fprintf(stderr, "ds41_remote_tcp: connection lost (chunk rows)\n"); }
                                else to_f32(h16.data(), C->out(), no);
                            }
                        }
                    }
                }
                C->n_out = nrow;
                C->status.store(up ? status : (int) kDs41RemoteAbandoned, std::memory_order_relaxed);
                C->done.store(cr, std::memory_order_release);
                clast = cr;
                ++n_chk;
                if (n >= 1024) std::fprintf(stderr, "ds41_remote_tcp: chunk layer %d: %d rows, %d entries, status %d: %.0f ms round trip\n", layer, n, ne, status, now_ms() - ta);
            } else {   // ---- a layer call (decode / verify) ----
                const int64_t r = S.req.load(std::memory_order_acquire);
                const int nt = S.nt, ne = S.n_ent, layer = S.layer;
                const bool sums = S.has_w != 0;
                int status = 1, nrow = 0;
                const double ta = now_ms();
                if (nt > 0 && nt <= Ds41RemoteShm::kMaxTok && ne > 0 && ne <= Ds41RemoteShm::kMaxEnt && layer >= 0 && layer < hl.n_layers) {
                    const size_t eb = (size_t) ne * (sums ? 12 : 8), xb = (size_t) nt * (size_t) H * 2;
                    buf.resize(sizeof(Req) + eb + xb);
                    Req rq{1, layer, nt, ne, 1, sums ? 1 : 0};
                    std::memcpy(buf.data(), &rq, sizeof(rq));
                    std::memcpy(buf.data() + sizeof(Req), S.ent_expert, (size_t) ne * 4);
                    std::memcpy(buf.data() + sizeof(Req) + (size_t) ne * 4, S.ent_tok, (size_t) ne * 4);
                    if (sums) std::memcpy(buf.data() + sizeof(Req) + (size_t) ne * 8, S.ent_w, (size_t) ne * 4);
                    cvt_to_f16(S.x, (uint16_t*) (buf.data() + sizeof(Req) + eb), 0, (size_t) nt * (size_t) H);
                    Rep rp{};
                    if (!send_all(c, buf.data(), buf.size()) || !recv_all(c, &rp, sizeof(rp))) { up = false; std::fprintf(stderr, "ds41_remote_tcp: connection lost\n"); }
                    else {
                        status = rp.status;
                        if (status == 0) {
                            nrow = rp.n_ent;
                            const int cap = sums ? nt : ne;
                            if ((rp.pad == 1) != sums || nrow < 0 || nrow > cap) { std::fprintf(stderr, "ds41_remote_tcp: bad reply (%d rows)\n", nrow); up = false; status = 1; }
                            else {
                                const size_t no = (size_t) nrow * (size_t) H;
                                if (h16.size() < no) h16.resize(no);
                                if (!recv_all(c, h16.data(), no * 2)) { up = false; std::fprintf(stderr, "ds41_remote_tcp: connection lost (rows)\n"); }
                                else cvt_to_f32(h16.data(), S.out, 0, no);
                            }
                        }
                    }
                }
                S.n_out = nrow;
                S.status.store(up ? status : (int) kDs41RemoteAbandoned, std::memory_order_relaxed);
                S.done.store(r, std::memory_order_release);
                last = r;
                ++n_dec;
                const double d = now_ms() - ta;
                rtt += d;
                rtt_max = std::max(rtt_max, d);
                if (d > 5.0) ++n_late;
                if (++served % 2000 == 0) {
                    std::fprintf(stderr, "ds41_remote_tcp: %lld layer calls: round trip %.0f us avg, %.0f us max, %lld over 5 ms\n", (long long) served,
                                 1000.0 * rtt / 2000.0, 1000.0 * rtt_max, (long long) n_late);
                    rtt = rtt_max = 0;
                    n_late = 0;
                }
            }
            last_io = now_ms();
            if (up) S.beat_ms.store(ds41_mono_ms(), std::memory_order_relaxed);
        }
        sock_close(c);
        std::fprintf(stderr, "ds41_remote_tcp: connection %lld closed after %lld layer calls and %lld prompt chunks - computing alone, listening again\n",
                     (long long) conn, (long long) n_dec, (long long) n_chk);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) {
        std::fprintf(stderr, "usage: ds41_remote_tcp --helper-side (--listen PORT | --connect HOST:PORT) [--name ds41_remote] [--f16]\n"
                             "       ds41_remote_tcp --engine-side (--connect HOST:PORT | --listen PORT) [--name ds41_remote] [--f16]\n");
        return 2;
    }
#ifdef _WIN32
    WSADATA w;
    WSAStartup(MAKEWORD(2, 2), &w);
    timeBeginPeriod(1);   // 1 ms scheduler tick for this process's sleeps
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
    if (const char* sp = std::getenv("DS41_TCP_SPIN_MS")) kSpinMs = std::atof(sp);
    return a.helper_side ? helper_side(a) : a.persist ? engine_side_persist(a) : engine_side(a);
}
