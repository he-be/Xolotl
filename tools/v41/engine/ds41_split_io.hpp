#pragma once
// tools/v41/engine/ds41_split_io.hpp - record / replay of a layer split's handoffs (2026-12-15).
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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::v41 {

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
    };
    std::FILE * w = nullptr;
    std::FILE * r = nullptr;
    int depth = 0;          // the dense-pass call nesting: only depth 0 calls are recorded
    int skip_below = 0;     // replay: the walks start at this layer (the split)
    int stop_at = 1 << 30;  // replay of the FIRST part: the walks stop at this layer (the split)
    bool front = false;     // STRATA_SPLIT_REPLAY_PART=front: replay the first part alone (the later stage is built empty)
    long n_rec = 0, n_handoff = 0;

    static Ds41SplitIO & get() {
        static Ds41SplitIO io = [] {
            Ds41SplitIO s;
            if (const char * p = std::getenv("STRATA_SPLIT_RECORD"); p && *p) s.w = std::fopen(p, "wb");
            if (const char * p = std::getenv("STRATA_SPLIT_REPLAY"); p && *p) s.r = std::fopen(p, "rb");
            if (const char * p = std::getenv("STRATA_SPLIT_REPLAY_PART"); s.r && p && std::strcmp(p, "front") == 0) s.front = true;
            return s;
        }();
        return io;
    }
    bool rec() const { return w != nullptr; }
    bool rep() const { return r != nullptr; }

    void put(uint32_t tag, const void * p, size_t n) {
        if (!w) return;
        const uint64_t len = n;
        std::fwrite(&tag, 4, 1, w);
        std::fwrite(&len, 8, 1, w);
        if (n) std::fwrite(p, 1, n, w);
        ++n_rec;
        if (tag == kReqEnd) std::fflush(w);
    }
    void put_call(uint32_t tag, int a, int b, const int * toks, int nt) {
        std::vector<int32_t> v;
        v.reserve(2 + (size_t) (nt > 0 ? nt : 0));
        v.push_back(a);
        v.push_back(b);
        for (int i = 0; i < nt; ++i) v.push_back(toks[i]);
        put(tag, v.data(), v.size() * 4);
    }
    bool next(uint32_t & tag, std::vector<uint8_t> & buf) {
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
