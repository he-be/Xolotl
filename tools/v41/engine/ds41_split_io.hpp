#pragma once
// tools/v41/engine/ds41_split_io.hpp - record / replay of a layer split's handoffs (2026-12-15), and the same stream
// over TCP for a split across two machines (2026-12-16).
//
// STRATA_SPLIT_RECORD=<file>: a split run (--layer-split S) writes, in order, every top-level call of the dense
// passes (feed / step / pass_m / pass_v with their tokens and positions), the VRAM cache's release / open, the end of
// each request, and for every stage 0 -> 1 handoff the bytes stage 1 receives (the state columns, the shadow layers'
// written rows, cand).
// STRATA_SPLIT_REPLAY=<file>: the same build and flags run the LATER part only - stage 0 is built without its layers'
// weights (layer range empty, no Engram), the layer walks start at S, and every handoff is read from the file - and
// re-issue the recorded calls in order, then exit.  Stage 1 then holds the card as it would alone (the VRAM cache gets
// what stage 0's dense used to take), which is what the network split's later machine sees.  Its own KV builds from
// the replayed passes; the tokens are the recorded ones (the replay does not sample), so its routing is the real one.
//
// The network split (the same records on a socket):
//   STRATA_SPLIT_NET_FRONT=<port> (the first machine, a worker): listens; the master's calls come in and run on the
//     first part alone (as STRATA_SPLIT_REPLAY_PART=front), and at each stage 0 -> 1 handoff the blob is SENT back
//     (export_split_handoff).  Exits when the master disconnects.
//   STRATA_SPLIT_NET_BACK=<host:port> (the master: the server, DSpark, the head, the later part): stage 0 is built
//     empty as for STRATA_SPLIT_REPLAY, every top-level call is sent as STRATA_SPLIT_RECORD writes it, and every
//     handoff is read from the socket.  It serves normally (no replay loop).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace strata::v41 {

/// one TCP connection (ds41_split_net.cpp; blocking send / recv in 4 MB pieces - ds41_remote_tcp: 610 MB/s on the
/// 5GbE vs ~300 in one call).  The sockets are intptr_t here so this header pulls in no OS socket headers.
struct Ds41NetConn {
    intptr_t s = -1;
    intptr_t listen_s = -1;
    bool listen_on(int port);
    bool accept_one();
    /// host:port, retried for up to wait_s seconds (the worker may still be loading)
    bool connect_to(const std::string & hp, double wait_s);
    bool send_all(const void * p, size_t n);
    bool recv_all(void * p, size_t n);
};

struct Ds41SplitIO {
    enum Tag : uint32_t {
        kFeed = 0x44454546,   // 'FEED' i32 n, i32 pos0, ids[n]
        kStep = 0x50455453,   // 'STEP' i32 tok, i32 pos
        kPassM = 0x4d535350,  // 'PSSM' i32 m, i32 pos, toks[m]
        kPassV = 0x56535350,  // 'PSSV' i32 m, i32 pos, toks[m]
        kOpen = 0x4e45504f,   // 'OPEN'
        kRelease = 0x534c4552,  // 'RELS'
        kReqEnd = 0x444e5152,   // 'RQND'
        kHandoff = 0x46464f48,  // 'HOFF' Ds41Dense::export_split_handoff's blob
        kHello = 0x4f4c4548,    // 'HELO' (network) i32 version, i32 split, i32 n_layers: the master's first record
        kFull = 0x4c4c5546,     // 'FULL' a request starts: its first handoff copies the shadow layers whole (full_import)
        kBias = 0x53414942,     // 'BIAS' (network) f32 bias_now, route_bias, route_bias_file, route_bias_remote: apply_bias
        kRsel = 0x4c455352,     // 'RSEL' (network) i32 protect, pool: set_route_select
        kOpened = 0x444e504f,   // 'OPND' (network, worker -> master) the worker's open_cache is done
        kPbcap = 0x50434250,    // 'PBCP' (network) i32 the master's prompt batch width for the next FEED (its VRAM decides)
        kPark = 0x4b524150,     // 'PARK' (network) i32 snap_len, i32 positions, ids[snap_len]: park the live conversation
        kRestore = 0x52545352,  // 'RSTR' (network) ids[]: restore the parked conversation of exactly these tokens
        kRestored = 0x44545352, // 'RSTD' (network, worker -> master) i32 1 = restored, 0 = not held
        kSnap = 0x50414e53,     // 'SNAP' (network) i32 pos: every stage takes its snapshot (the prompt's end state)
        kSnapRestore = 0x53524e53,   // 'SNRS' (network) every stage goes back to its snapshot
        kVision = 0x53495656,   // 'VVIS' (network) i32 n, i64 pos[n], f32 rows[n * n_embd]: this request's image rows
        kVisClear = 0x4c435656, // 'VVCL' (network) no image rows
        kKeep = 0x5045454b,     // 'KEEP' (network) i32 new tokens: the next prompt batch keeps the cache - the worker lends
                                // its own cache's tail (its own need) instead of releasing it (kRelease)
        kRegrow = 0x57524752,   // 'RGRW' (network) the kept batch is done: the worker refills its tail (else re-seeds)
    };
    std::FILE * w = nullptr;
    std::FILE * r = nullptr;
    int depth = 0;          // the dense-pass call nesting: only depth 0 calls are recorded
    int skip_below = 0;     // replay: the walks start at this layer (the split)
    int stop_at = 1 << 30;  // replay of the FIRST part: the walks stop at this layer (the split)
    bool front = false;     // STRATA_SPLIT_REPLAY_PART=front: replay the first part alone (the later stage is built empty)
    long n_rec = 0, n_handoff = 0;
    // the network split
    bool net_front = false;   // STRATA_SPLIT_NET_FRONT: the first part's worker (sends each handoff)
    bool net_back = false;    // STRATA_SPLIT_NET_BACK: the master (sends the calls, reads the handoffs, serves)
    std::string net_addr;
    int net_port = 0;
    Ds41NetConn net;
    bool net_up = false, net_dead = false;
    std::vector<uint8_t> wbuf;   // the network side's unsent records (sent before every read and after a handoff)
    double net_wait_ms = 0;      // master: time blocked in reads (the worker's first part + the wire)
    double net_sent_bytes = 0, net_recv_bytes = 0;
    // INSTRUMENT: the handoff's parts (ms summed): worker export (GPU -> bytes) / send; master wait (incl. the worker's
    // first part) / import (bytes -> GPU)
    double t_export = 0, t_send = 0, t_import = 0;
    long n_hand = 0;
    // the verify passes alone (PSSV calls): worker = call received -> handoff sent, master = waiting for it
    uint32_t cur_call = 0;
    double call_t0 = 0;
    double v_total = 0, v_export = 0, v_send = 0, v_wait = 0, v_import = 0, v_bytes = 0;
    double last_sent = 0, v_sent_at = 0, v_post = 0, v_idle = 0, v_bias = 0, v_rx = 0, v_rx2sent = 0;
    long v_nbias = 0;   // worker: handoff sent -> the call returned / reading the next call
    long v_n = 0;
    static double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void hand_report(const char * who) {
        if (n_hand <= 0) return;
        std::fprintf(stderr, "split net %s: %ld handoffs, ms each: export %.2f send %.2f wait %.2f import %.2f; %.2f MB each sent, %.2f MB each received\n",
                     who, n_hand, t_export / n_hand, t_send / n_hand, net_wait_ms / n_hand, t_import / n_hand,
                     net_sent_bytes / n_hand / 1e6, net_recv_bytes / n_hand / 1e6);
        t_export = t_send = t_import = net_wait_ms = net_sent_bytes = net_recv_bytes = 0;
        n_hand = 0;
        if (v_n > 0)
            std::fprintf(stderr, "split net %s: %ld verify handoffs, ms each: call->sent %.2f (export %.2f send %.2f), after %.2f, idle %.2f, bias %.2f (%ld), rx->sent %.2f, wait %.2f, import %.2f; %.3f MB each\n",
                         who, v_n, v_total / v_n, v_export / v_n, v_send / v_n, v_post / v_n, v_idle / v_n, v_bias / v_n, v_nbias, v_rx2sent / v_n, v_wait / v_n, v_import / v_n, v_bytes / v_n / 1e6);
        v_total = v_export = v_send = v_wait = v_import = v_bytes = v_post = v_idle = v_bias = v_rx2sent = 0;
        v_nbias = 0;
        v_n = 0;
    }

    static Ds41SplitIO & get() {
        static Ds41SplitIO io = [] {
            Ds41SplitIO s;
            if (const char * p = std::getenv("STRATA_SPLIT_NET_FRONT"); p && *p) {
                s.net_front = true;
                s.front = true;
                s.net_port = std::atoi(p);
                if (!s.net.listen_on(s.net_port)) {
                    std::fprintf(stderr, "ds41: STRATA_SPLIT_NET_FRONT: cannot listen on port %d\n", s.net_port);
                    std::exit(1);
                }
                std::fprintf(stderr, "ds41: STRATA_SPLIT_NET_FRONT: listening on port %d (the first part's worker)\n", s.net_port);
                return s;
            }
            if (const char * p = std::getenv("STRATA_SPLIT_NET_BACK"); p && *p) {
                s.net_back = true;
                s.net_addr = p;
                return s;
            }
            if (const char * p = std::getenv("STRATA_SPLIT_RECORD"); p && *p) s.w = std::fopen(p, "wb");
            if (const char * p = std::getenv("STRATA_SPLIT_REPLAY"); p && *p) s.r = std::fopen(p, "rb");
            if (const char * p = std::getenv("STRATA_SPLIT_REPLAY_PART"); s.r && p && std::strcmp(p, "front") == 0) s.front = true;
            return s;
        }();
        return io;
    }
    /// calls are written (a record file, or the master's socket)
    bool rec() const { return w != nullptr || net_back; }
    /// handoffs are read and the layers below the split are not run here (a replay, or the master) - or, with front,
    /// the layers from the split on are not run (a front replay, or the worker)
    bool rep() const { return r != nullptr || net_back || net_front; }
    /// the replay loop drives this process (a replay file, or the worker) - the master serves instead
    bool drives() const { return r != nullptr || net_front; }

    /// the network side: connect (master) / accept (worker) on first use
    bool net_open() {
        if (net_up) return true;
        if (net_dead) return false;
        if (net_back) {
            const double wait_s = std::getenv("STRATA_SPLIT_NET_WAIT_S") ? std::atof(std::getenv("STRATA_SPLIT_NET_WAIT_S")) : 900.0;
            std::fprintf(stderr, "ds41: STRATA_SPLIT_NET_BACK: connecting to %s (up to %.0f s)\n", net_addr.c_str(), wait_s);
            if (!net.connect_to(net_addr, wait_s)) {
                std::fprintf(stderr, "ds41: STRATA_SPLIT_NET_BACK: cannot connect to %s\n", net_addr.c_str());
                net_dead = true;
                return false;
            }
            std::fprintf(stderr, "ds41: STRATA_SPLIT_NET_BACK: connected to %s\n", net_addr.c_str());
        } else if (net_front) {
            std::fprintf(stderr, "ds41: STRATA_SPLIT_NET_FRONT: waiting for the master on port %d\n", net_port);
            if (!net.accept_one()) { net_dead = true; return false; }
            std::fprintf(stderr, "ds41: STRATA_SPLIT_NET_FRONT: master connected\n");
        } else {
            return false;
        }
        net_up = true;
        return true;
    }
    bool net_flush() {
        if (wbuf.empty()) return true;
        if (!net_open() || !net.send_all(wbuf.data(), wbuf.size())) {
            net_dead = true;
            wbuf.clear();
            return false;
        }
        net_sent_bytes += (double) wbuf.size();
        wbuf.clear();
        return true;
    }

    void put(uint32_t tag, const void * p, size_t n) {
        const uint64_t len = n;
        if (net_back || net_front) {
            if (net_dead) return;
            const size_t at = wbuf.size();
            wbuf.resize(at + 12 + n);
            std::memcpy(wbuf.data() + at, &tag, 4);
            std::memcpy(wbuf.data() + at + 4, &len, 8);
            if (n) std::memcpy(wbuf.data() + at + 12, p, n);
            ++n_rec;
            if (tag == kHandoff || tag == kReqEnd) net_flush();   // the other side waits for it
            return;
        }
        if (!w) return;
        std::fwrite(&tag, 4, 1, w);
        std::fwrite(&len, 8, 1, w);
        if (n) std::fwrite(p, 1, n, w);
        ++n_rec;
        if (tag == kReqEnd) std::fflush(w);
    }
    void put_call(uint32_t tag, int a, int b, const int * toks, int nt) {
        cur_call = tag;
        call_t0 = now_ms();
        std::vector<int32_t> v;
        v.reserve(2 + (size_t) (nt > 0 ? nt : 0));
        v.push_back(a);
        v.push_back(b);
        for (int i = 0; i < nt; ++i) v.push_back(toks[i]);
        put(tag, v.data(), v.size() * 4);
    }
    bool next(uint32_t & tag, std::vector<uint8_t> & buf) {
        if (net_back || net_front) {
            if (!net_flush() || !net_open()) return false;
            const auto t0 = std::chrono::steady_clock::now();
            uint8_t h[12];
            uint64_t len = 0;
            if (!net.recv_all(h, 12)) { net_dead = true; return false; }
            std::memcpy(&tag, h, 4);
            std::memcpy(&len, h + 4, 8);
            buf.resize((size_t) len);
            if (len && !net.recv_all(buf.data(), (size_t) len)) { net_dead = true; return false; }
            net_recv_bytes += 12.0 + (double) len;
            net_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        }
        if (!r) return false;
        uint64_t len = 0;
        if (std::fread(&tag, 4, 1, r) != 1 || std::fread(&len, 8, 1, r) != 1) return false;
        buf.resize((size_t) len);
        if (len && std::fread(buf.data(), 1, (size_t) len, r) != len) return false;
        return true;
    }
};

// RAII: one dense-pass call; records it when it is the outermost one
struct Ds41SplitCall {
    Ds41SplitIO & io;
    Ds41SplitCall(uint32_t tag, int a, int b, const int * toks, int nt) : io(Ds41SplitIO::get()) {
        if (io.rec() && io.depth == 0) io.put_call(tag, a, b, toks, nt);
        ++io.depth;
    }
    ~Ds41SplitCall() { --io.depth; }
};

}  // namespace strata::v41
