// src/models/deepseek41/session_net.cpp - the two halves of a session under a net split (net_split.hpp).
//
// The back runs the session as ever and tells the front what it does; the front's own session does the same to its
// layers. A decode window: the back sends the tokens, the front runs its layers and answers with the rows at the cut, the
// back goes on from them. A read: the front sends a chunk's compressed rows and the rows that go on past the cut, which
// the back runs as a chunk of its own. The front holds no state the back cannot ask for again: a new link starts clean.
#include "models/deepseek41/session_internal.hpp"

#include "xolotl/core/progress.hpp"

#include <chrono>

namespace xolotl::models::deepseek41 {
namespace {

constexpr uint32_t kMoreBit = 1, kBetweenBit = 2;

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

net::Header head(net::Op op, int64_t pos = 0, int32_t n = 0) {
    net::Header h;
    h.op = op;
    h.pos = pos;
    h.n = n;
    return h;
}

/// What both machines must agree on beside the cut.
int64_t format_word(const DsModel& m) { return (m.cache_format() == CacheFormat::Fp8 ? 1 : 0) | (m.tiers().prompt_skip ? 2 : 0); }

/// Takes `n` bytes off the link and drops them.
bool skip_bytes(net::Link& l, uint64_t n, std::string& err) {
    std::vector<uint8_t> b((size_t) std::min<uint64_t>(n, 1u << 20));
    for (; n > 0; n -= std::min<uint64_t>(n, b.size()))
        if (!l.recv_bytes(b.data(), (size_t) std::min<uint64_t>(n, b.size()), err)) return false;
    return true;
}

}  // namespace

Session::NetRows Session::net_rows(int n) const {
    const size_t N = (size_t) n;
    const int cut = m_.net_back() ? m_.layer_lo() : m_.layer_hi();
    const size_t x = N * kHcMult * (size_t) g_.n_embd * sizeof(float), c = N * kHcCoef * sizeof(float),
                 d = N * kMaxCandBlocks * sizeof(int32_t), dn = N * sizeof(int32_t),
                 s = index_source(cut) == cut ? 0 : N * kTopK * sizeof(int32_t),
                 l = N * (size_t) ctxp::latent_row_bytes(m_.cache_format()), k = N * (size_t) ctxp::index_row_bytes(m_.cache_format());
    uint8_t* p = h_net_;
    NetRows r{};
    r.bytes = x + c + d + dn + s + l + k;
    if (!p) return r;
    r.x = (float*) p;
    r.coef = (float*) (p += x);
    r.cand = (int32_t*) (p += c);
    r.cand_n = (int32_t*) (p += d);
    r.sel = s ? (int32_t*) (p + dn) : nullptr;
    r.lat = p += dn + s;
    r.key = p += l;
    return r;
}

// The bytes of the front's rings and compressor state (KernelOps::turn_bytes over its layers).
size_t Session::net_state_bytes() const {
    const int cut = m_.net_back() ? m_.layer_lo() : m_.layer_hi();
    size_t n = 0;
    for (int il = 0; il < cut; ++il) {
        n += (size_t) kWindowSlots * (size_t) win_row_bytes(m_.cache_format());
        const int ratio = g_.compress_ratio[(size_t) il];
        if (ctxp::owns_cache(il, ratio)) n += 2 * (size_t) ratio * kLatent * sizeof(float);
    }
    return n;
}

// The caches the front alone keeps, as KernelOps::save_cache lays them out: every kv-source layer's but the last one's,
// which the back has a copy of.
std::vector<core::ConversationKv> Session::net_cells(int64_t positions, bool room) const {
    std::vector<core::ConversationKv> kv;
    const int last = ctxp::kSplitCuts[std::size(ctxp::kSplitCuts) - 1];
    for (int il = 0; il < last; ++il) {
        const int ratio = g_.compress_ratio[(size_t) il];
        if (!ctxp::owns_cache(il, ratio)) continue;
        const uint64_t rows = ctxp::cache_rows(positions, ratio);
        core::ConversationKv k;
        k.format = ctxp::cell_format(m_.cache_format());
        k.page_size = ratio;
        k.cells = (int64_t) rows * ratio;
        if (room) {
            k.k.resize_for_overwrite(rows * ctxp::latent_row_bytes(m_.cache_format()));
            k.v.resize_for_overwrite(rows * ctxp::index_row_bytes(m_.cache_format()));
        }
        kv.push_back(std::move(k));
    }
    return kv;
}

// ---- the back

// Answers nobody took (a call that failed here first) leave the link before the next call.
bool Session::net_begin(std::string& err) {
    net::Link& l = m_.net_link();
    while (net_owed_ > 0) {
        net::Header h;
        if (!l.recv(h, err) || !skip_bytes(l, h.bytes, err)) return false;
        core::progress_beat();
        if (h.op == net::kReply) --net_owed_;
    }
    if (l.open()) return true;
    err = "deepseek41: the front machine of the net split is gone: restart this server";
    return false;
}

void Session::net_post(net::Op op, int64_t pos, const void* data, size_t bytes) {
    std::string e;
    if (!net_begin(e) || !m_.net_link().send(head(op, pos), data, bytes, e))
        xolotl::log::warn("xolotl deepseek41", "%s", e.c_str());   // the next call that has an answer reports it
}

model::Result Session::net_answer(void* out, size_t bytes) {
    net::Link& l = m_.net_link();
    net::Header h;
    std::string e;
    if (!l.recv(h, e)) return {model::Status::Error, e};
    if (h.op == net::kReply) --net_owed_;
    core::progress_beat();
    if (h.op == net::kReply && h.status == 0 && h.bytes == bytes) {
        if (!l.recv_bytes(out, bytes, e)) return {model::Status::Error, e};
        net_front_us_ = h.a;
        return {};
    }
    if (h.op != net::kReply || h.status == 0) {
        l.close();
        return {model::Status::Error, "deepseek41: the front answered out of turn"};
    }
    std::string why((size_t) std::min<uint64_t>(h.bytes, 4096), '\0');
    if (!l.recv_bytes(why.data(), why.size(), e)) return {model::Status::Error, e};
    return {h.status == 2 ? model::Status::Refused : model::Status::Error, "the front: " + why};
}

model::Result Session::net_ask(net::Op op, int64_t pos, const void* data, size_t bytes, void* out, size_t out_bytes) {
    std::string e;
    if (!net_begin(e) || !m_.net_link().send(head(op, pos), data, bytes, e)) return {model::Status::Error, e};
    ++net_owed_;
    return net_answer(out, out_bytes);
}

bool Session::net_step_send(const int32_t* tokens, int T, int64_t pos) {
    std::string e;
    net::Header h = head(net::kStep, pos, T);
    h.a = net_kind_;
    net_t0_ = now_us();
    if (!net_begin(e) || !m_.net_link().send(h, tokens, (size_t) T * sizeof(int32_t), e)) return fail(e);
    ++net_owed_;
    return true;
}

bool Session::net_step_take(int T, int64_t pos) {
    const NetRows r = net_rows(T);
    DS_CUDA(core::window_sync::host_sync(stream_));   // an earlier window's copies have read the staging
    const int64_t t0 = now_us();
    if (const model::Result a = net_answer(h_net_, r.bytes); !a.ok()) return fail(a.message);
    const int64_t t1 = now_us();
    if (net_kind_ == kNetDecode) {
        static int64_t front = 0, wait = 0, trip = 0, last = 0, whole = 0;
        front += net_front_us_;
        wait += t1 - t0;
        trip += t1 - net_t0_;
        if (last && net_t0_ - last < 1000000) whole += net_t0_ - last;
        last = net_t0_;
        if (++net_windows_ % 100 == 0) {
            xolotl::log::info("xolotl deepseek41", "net split: a window %.1f ms, of it to the rows at the cut %.1f (the front's layers %.1f, "
                              "waited %.1f)", whole / 1e5, trip / 1e5, front / 1e5, wait / 1e5);
            front = wait = trip = whole = 0;
        }
    }
    const size_t n = (size_t) g_.n_embd;
    DS_CUDA(cudaMemcpyAsync(x_, r.x, (size_t) T * kHcMult * n * sizeof(float), cudaMemcpyHostToDevice, stream_));
    DS_CUDA(cudaMemcpyAsync(coef_f_[(m_.layer_lo() - 1) & 1], r.coef, (size_t) T * kHcCoef * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (!ops_->cut_cands(false, 0, T, r.cand, r.cand_n, r.sel, false, stream_) || !ops_->cut_rows(pos, T, r.lat, r.key, false, stream_))
        return fail("deepseek41: the front's rows did not reach the card");
    return true;
}

void Session::net_draft(int32_t anchor, int64_t pos) { net_post(net::kDraft, pos, &anchor, sizeof anchor); }

bool Session::net_prefill(const model::PrefillRequest& r, bool& left, model::Status& status, std::string& err) {
    net::Header h = head(net::kPrefill, r.pos, r.n_tokens);
    h.a = r.rows_after;
    h.b = r.total_tokens;
    h.c = (int64_t) r.next_n << 8 | (r.more ? kMoreBit : 0) | (r.between ? kBetweenBit : 0);
    std::vector<int32_t> t(r.tokens, r.tokens + r.n_tokens);
    if (r.next_tokens && r.next_n > 0) t.insert(t.end(), r.next_tokens, r.next_tokens + r.next_n);
    else h.c &= 0xff;
    if (r.pos == 0) {
        op_[0]->reset();
        hist_.clear();
    }
    if (!net_begin(err) || !m_.net_link().send(h, t.data(), t.size() * sizeof(int32_t), err)) return false;
    ++net_owed_;
    const int64_t before = (int64_t) hist_.size();
    if (!net_read(r.tokens, r.pos, r, status, err)) {
        hist_.resize((size_t) std::min(before, (int64_t) hist_.size()));
        return false;
    }
    int yl = -1;   // as the front's own read (PrefillImpl::run)
    if (m_.tiers().prompt_skip) yl = m_.mirror_layer();
    left = yl > 0 && r.rows_after >= 0 && prefillp::far_below(r.pos + r.n_tokens + r.rows_after, g_.n_layers, yl, kWindow) > r.pos;
    return true;
}

bool Session::net_embeddings(const float* rows, int n, int64_t pos, const model::PrefillCallbacks& cb, model::Status& status, std::string& err) {
    if (pos == 0) {
        op_[0]->reset();
        hist_.clear();
    }
    if (!net_begin(err) || !m_.net_link().send(head(net::kEmbed, pos, n), rows, (size_t) n * (size_t) g_.n_embd * sizeof(float), err)) return false;
    ++net_owed_;
    return net_read(nullptr, pos, cb, status, err);
}

// The front's stream of a read, to its answer. `tokens` null: picture rows.
bool Session::net_read(const int32_t* tokens, int64_t pos, const model::PrefillCallbacks& cb, model::Status& status, std::string& err) {
    net::Link& l = m_.net_link();
    const size_t lb = (size_t) ctxp::latent_row_bytes(m_.cache_format()), kb = (size_t) ctxp::index_row_bytes(m_.cache_format());
    const size_t staging = net_rows(kNetPiece).bytes;
    const auto bad = [&](const char* what) {
        err = std::string("deepseek41: net split: ") + what;
        l.close();
        return false;
    };
    const auto landed = [&] {
        if (cudaStreamSynchronize(stream_) == cudaSuccess) return true;
        err = "deepseek41: the front's rows did not reach the card";
        return false;
    };
    bool stopped = false;
    for (;;) {
        net::Header h;
        if (!l.recv(h, err)) return false;
        core::progress_beat();
        if (h.op == net::kReply) {
            --net_owed_;
            if (h.status == 0) return h.bytes == 0 || bad("an answer with rows");
            std::string why((size_t) std::min<uint64_t>(h.bytes, 4096), '\0');
            if (!l.recv_bytes(why.data(), why.size(), err)) return false;
            status = h.status == 2 ? model::Status::Refused : model::Status::Error;
            err = "the front: " + why;
            return false;
        }
        if (h.op == net::kRows) {   // every row's compressed latent and key
            if (h.n < 1 || h.bytes != (uint64_t) h.n * (lb + kb) || h.bytes > staging) return bad("a malformed frame of compressed rows");
            if (!l.recv_bytes(h_net_, (size_t) h.bytes, err)) return false;
            if (!op_[0]->cut_rows(h.pos, h.n, h_net_, h_net_ + (size_t) h.n * lb, false, stream_)) return landed() && bad("the compressed rows have no place");
            if (!landed()) return false;
        } else if (h.op == net::kNear) {   // rows a.. of the b that go on past the cut; the first stands at pos
            const size_t xb = (size_t) kHcMult * (size_t) g_.n_embd, one = net_rows(1).bytes - lb - kb;
            if (h.n < 1 || h.n > kNetPiece || h.bytes != (uint64_t) h.n * one) return bad("a malformed frame of rows");
            if (!l.recv_bytes(h_net_, (size_t) h.bytes, err)) return false;
            const NetRows r = net_rows(h.n);
            const int cap = prefill_->capacity();
            for (int k = 0; k < h.n;) {
                const int at = (int) h.a + k, row0 = at % cap, m = std::min(h.n - k, cap - row0);
                if (!prefill_->take_rows(row0, m, r.x + (size_t) k * xb, r.coef + (size_t) k * kHcCoef, err)) return false;
                if (!op_[0]->cut_cands(true, row0, m, r.cand + (size_t) k * kMaxCandBlocks, r.cand_n + k,
                                       r.sel ? r.sel + (size_t) k * kTopK : nullptr, false, stream_)) return bad("no batch is open");
                if (!landed()) return false;
                k += m;
                if (row0 + m == cap || at + m == (int) h.b)
                    if (!prefill_->run_taken(row0 + m, h.pos + (at - row0), h.c != 0, err)) return false;
            }
        } else if (h.op == net::kChunkEnd) {   // the front's read stands at pos
            const int64_t was = (int64_t) hist_.size();
            if (h.pos < was || h.bytes) return bad("a chunk that goes back");
            if (tokens) hist_.insert(hist_.end(), tokens + (was - pos), tokens + (h.pos - pos));
            else hist_.resize((size_t) h.pos, -1);
            if (cb.progress) cb.progress((int) (h.pos - pos));
            if (!stopped && cb.stop && cb.stop()) {
                stopped = true;
                if (!l.send(head(net::kStop), nullptr, 0, err)) return false;
            }
        } else {
            return bad("an unknown frame");
        }
    }
}

model::Result Session::net_save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    kv = net_cells(positions, true);
    std::string e;
    net::Link& l = m_.net_link();
    if (!net_begin(e) || !l.send(head(net::kCellsSave, positions), nullptr, 0, e)) return {model::Status::Error, e};
    ++net_owed_;
    if (model::Result r = net_answer(nullptr, 0); !r.ok()) return r;
    for (core::ConversationKv& k : kv)
        for (core::ConversationBuffer* b : {&k.k, &k.v})
            if (!b->visit(0, b->size(), [&](uint8_t* p, size_t n, size_t) { core::progress_beat(); return l.recv_bytes(p, n, e); }))
                return {model::Status::Error, e};
    return {};
}

model::Result Session::net_restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    std::string e;
    net::Link& l = m_.net_link();
    const std::vector<core::ConversationKv> shape = net_cells(positions, false);
    if (kv.size() != shape.size() + 1) return {model::Status::Error, "deepseek41: a parked conversation has other caches"};
    // A store cuts the caches at `positions`: where a ratio divides it, the row of the group not begun yet is missing.
    const size_t lat = (size_t) ctxp::latent_row_bytes(m_.cache_format()), idx = (size_t) ctxp::index_row_bytes(m_.cache_format());
    for (size_t i = 0; i < kv.size(); ++i) {
        const core::ConversationKv& k = kv[i];
        const int64_t ratio = k.page_size, rows = ratio > 0 ? k.cells / ratio : 0;
        if (ratio <= 0 || (i < shape.size() && ratio != shape[i].page_size) || k.format != ctxp::cell_format(m_.cache_format()) ||
            rows < (positions + ratio - 1) / ratio || rows > (int64_t) ctxp::cache_rows(positions, (int) ratio) ||
            k.k.size() != (size_t) rows * lat || k.v.size() != (size_t) rows * idx)
            return {model::Status::Error, "deepseek41: a parked conversation has other caches"};
    }
    if (!net_begin(e) || !l.send(head(net::kCellsRestore, positions), nullptr, 0, e)) return {model::Status::Error, e};
    ++net_owed_;
    const std::vector<uint8_t> none(std::max(lat, idx), 0);   // the front reads whole caches: the missing row as zeros
    for (const core::ConversationKv& k : kv) {
        const bool cut = (uint64_t) (k.cells / k.page_size) < ctxp::cache_rows(positions, (int) k.page_size);
        for (const core::ConversationBuffer* b : {&k.k, &k.v})
            if (!b->visit(0, b->size(), [&](const uint8_t* p, size_t n, size_t) { core::progress_beat(); return l.send_bytes(p, n, e); }) ||
                (cut && !l.send_bytes(none.data(), b == &k.k ? lat : idx, e)))
                return {model::Status::Error, e};
    }
    return net_answer(nullptr, 0);
}

// ---- the front

void Session::net_reply(const model::Result& r, const void* data, size_t bytes) {
    net::Header h = head(net::kReply);
    std::string e;
    if (r.ok()) {
        h.a = now_us() - net_t0_;
        m_.net_link().send(h, data, bytes, e);
        return;
    }
    h.status = r.status == model::Status::Refused ? 2 : 1;
    const std::string why = r.message.empty() ? "failed" : r.message.substr(0, 4096);
    m_.net_link().send(h, why.data(), why.size(), e);
}

// The window's rows at the cut, as the answer to its kStep.
bool Session::net_step_give(int T, int64_t pos) {
    const NetRows r = net_rows(T);
    const size_t n = (size_t) g_.n_embd;
    DS_CUDA(cudaMemcpyAsync(r.x, x_, (size_t) T * kHcMult * n * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    DS_CUDA(cudaMemcpyAsync(r.coef, coef_f_[(m_.layer_hi() - 1) & 1], (size_t) T * kHcCoef * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    if (!ops_->cut_cands(false, 0, T, r.cand, r.cand_n, r.sel, true, stream_) || !ops_->cut_rows(pos, T, r.lat, r.key, true, stream_))
        return fail("deepseek41: the rows at the cut did not leave the card");
    DS_CUDA(core::window_sync::host_sync(stream_));
    net_reply({}, h_net_, r.bytes);
    return true;
}

// A read's chunk: its compressed rows, the rows that go on past the cut, its end.
bool Session::net_chunk_give(const Prefill::CutRows& c, std::string& err) {
    net::Link& l = m_.net_link();
    const size_t lb = (size_t) ctxp::latent_row_bytes(m_.cache_format()), kb = (size_t) ctxp::index_row_bytes(m_.cache_format());
    const auto landed = [&] {
        if (cudaStreamSynchronize(stream_) == cudaSuccess) return true;
        err = "deepseek41: the rows at the cut did not leave the card";
        return false;
    };
    const int most = (int) (net_rows(kNetPiece).bytes / (lb + kb));
    for (int k = 0; k < c.T; k += most) {
        net::Header h = head(net::kRows, c.pos0 + k, std::min(most, c.T - k));
        if (!op_[0]->cut_rows(h.pos, h.n, h_net_, h_net_ + (size_t) h.n * lb, true, stream_)) { err = "deepseek41: no compressed rows at the cut"; return false; }
        if (!landed() || !l.send(h, h_net_, (size_t) h.n * (lb + kb), err)) return false;
    }
    const size_t xr = (size_t) kHcMult * (size_t) g_.n_embd;
    for (int k = 0; k < c.near_rows; k += kNetPiece) {
        net::Header h = head(net::kNear, c.pos0 + c.T - c.near_rows, std::min(kNetPiece, c.near_rows - k));
        h.a = k;
        h.b = c.near_rows;
        h.c = c.image ? 1 : 0;
        const NetRows r = net_rows(h.n);
        if (cudaMemcpyAsync(r.x, c.x + (size_t) k * xr, (size_t) h.n * xr * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaMemcpyAsync(r.coef, c.coef + (size_t) k * kHcCoef, (size_t) h.n * kHcCoef * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            !op_[0]->cut_cands(true, k, h.n, r.cand, r.cand_n, r.sel, true, stream_)) {
            err = "deepseek41: the rows at the cut did not leave the card";
            return false;
        }
        if (!landed() || !l.send(h, h_net_, (size_t) (r.lat - h_net_), err)) return false;
    }
    return l.send(head(net::kChunkEnd, c.pos0 + c.T), nullptr, 0, err);
}

void Session::net_handle(const net::Header& h, std::vector<uint8_t>& in, std::string& err) {
    net::Link& l = m_.net_link();
    const auto need = [&](uint64_t bytes) {
        if (h.bytes == bytes) return true;
        l.close();
        err = "net split: a call of another size";
        return false;
    };
    const auto regions = [&](std::vector<uint8_t>& host, bool out) {
        core::RunningState rs;
        op_[0]->turn_regions(rs.regions);
        if (rs.regions_bytes() != host.size() || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        size_t at = 0;
        for (const core::DeviceRegion& r : rs.regions) {
            if ((out ? core::device_copy(host.data() + at, r.dev, r.bytes, cudaMemcpyDeviceToHost)
                     : core::device_copy(r.dev, host.data() + at, r.bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return false;
            at += r.bytes;
        }
        return true;
    };
    model::PrefillCallbacks cb;
    cb.stop = [&l] {   // the back speaks during a read only to end it
        if (!l.readable()) return false;
        net::Header s;
        std::string e;
        if (l.recv(s, e) && s.op != net::kStop) l.close();
        return true;
    };
    const int32_t* ids = (const int32_t*) in.data();
    switch (h.op) {
    case net::kStep: {
        if (h.n < 1 || h.n > kMaxWindow || !need((uint64_t) h.n * sizeof(int32_t))) return;
        if (h.a == kNetPromptStart) {   // what prefill_chunk does before its steps
            if (prefill_ && !short_prompt_) close_prompt_path(false);
            sync_rewind(h.pos);
            settle_tier();
            if (!in_prompt_ || h.pos == 0) forget_tier_use();
            in_prompt_ = true;
        }
        std::string e;
        bool ok;
        if (h.a == kNetDecode) {
            LossyWindow lossy(*this);
            in_prompt_ = false;
            ok = step(ids, h.n, h.pos, false, nullptr, nullptr, e);
        } else {
            ok = step(ids, h.n, h.pos, false, nullptr, nullptr, e);
        }
        if (!ok) net_reply({model::Status::Error, e});
        return;
    }
    case net::kDraft:
        if (!need(sizeof(int32_t))) return;
        op_[0]->commit_window(h.pos, stream_);
        op_[0]->end_window();
        prepare_row0(ids[0], h.pos);
        return;
    case net::kPrefill: {
        const int next = (int) (h.c >> 8);
        if (h.n < 1 || next < 0 || !need(((uint64_t) h.n + (uint64_t) next) * sizeof(int32_t))) return;
        model::PrefillRequest r;
        r.stop = cb.stop;
        r.tokens = ids;
        r.n_tokens = h.n;
        r.pos = h.pos;
        r.rows_after = h.a;
        r.total_tokens = (int) h.b;
        r.more = (h.c & kMoreBit) != 0;
        r.between = (h.c & kBetweenBit) != 0;
        r.next_tokens = next > 0 ? ids + h.n : nullptr;
        r.next_n = next;
        net_reply(prefill_chunk(r));
        return;
    }
    case net::kEmbed:
        if (h.n < 1 || !need((uint64_t) h.n * (uint64_t) g_.n_embd * sizeof(float))) return;
        net_reply(prefill_embeddings((const float*) in.data(), h.n, h.pos, {}, cb));
        return;
    case net::kStop: return;   // the read had ended
    case net::kEndPrompt: end_prompt(); return;
    case net::kHistory:
        if (need((uint64_t) h.pos * sizeof(int32_t))) set_history(ids, h.pos);
        return;
    case net::kTrim: kv_trim(h.pos); return;
    case net::kRoom: kv_room_take(); return;
    case net::kBack: net_reply(kv_back(h.pos)); return;
    case net::kRunSave: {
        core::RunningState rs;
        if (model::Result r = running_state(h.pos, true, rs); !r.ok()) { net_reply(r); return; }
        std::vector<uint8_t> out(net_state_bytes());
        if (regions(out, true)) net_reply({}, out.data(), out.size());
        else net_reply({model::Status::Error, "deepseek41: the running state did not leave the card"});
        return;
    }
    case net::kRunRestore: {
        if (!need(net_state_bytes())) return;
        std::string e;
        if (!ensure_positions(std::max<int64_t>(h.pos, 1), e)) { net_reply({model::Status::Error, e}); return; }
        if (!regions(in, false)) { net_reply({model::Status::Error, "deepseek41: the running state did not reach the card"}); return; }
        net_reply(running_restored(h.pos, nullptr));
        return;
    }
    case net::kCellsSave: {
        std::vector<core::ConversationKv> kv;
        const model::Result r = save_cells(kv, h.pos);
        net_reply(r);
        if (!r.ok()) return;
        kv.pop_back();   // the back has its own copy of the last one
        for (const core::ConversationKv& k : kv)
            for (const core::ConversationBuffer* b : {&k.k, &k.v})
                if (!b->visit(0, b->size(), [&](const uint8_t* p, size_t n, size_t) { return l.send_bytes(p, n, err); })) return;
        return;
    }
    case net::kCellsRestore: {
        std::vector<core::ConversationKv> kv = net_cells(h.pos, true);
        core::ConversationKv last;
        last.format = ctxp::cell_format(m_.cache_format());
        last.page_size = 1;
        last.cells = (int64_t) ctxp::cache_rows(h.pos, 1);
        last.k.resize_for_overwrite((size_t) last.cells * (size_t) ctxp::latent_row_bytes(m_.cache_format()));
        last.v.resize_for_overwrite((size_t) last.cells * (size_t) ctxp::index_row_bytes(m_.cache_format()));
        kv.push_back(std::move(last));
        for (core::ConversationKv& k : kv)
            for (core::ConversationBuffer* b : {&k.k, &k.v})
                if (!b->visit(0, b->size(), [&](uint8_t* p, size_t n, size_t) { return l.recv_bytes(p, n, err); })) return;
        net_reply(restore_cells(kv, h.pos));
        return;
    }
    default:
        l.close();
        err = "net split: an unknown call";
    }
}

bool Session::net_serve(std::string& err) {
    const net::Config& c = net::config();
    net::Link& l = m_.net_link();
    for (;;) {
        xolotl::log::info("xolotl deepseek41", "net split: the front is ready on %s:%d", c.host.c_str(), c.port);
        if (!l.accept(c.host, c.port, err)) return false;
        std::string e;
        std::vector<uint8_t> in;
        net::Header h;
        if (l.recv(h, e)) {
            std::string why;
            if (h.op != net::kHello || h.bytes) why = "the front expected a hello";
            else if (h.n != m_.layer_hi()) why = "the front's cut is " + std::to_string(m_.layer_hi());
            else if (h.a != m_.context()) why = "the front's --max-context is " + std::to_string(m_.context());
            else if (h.b != format_word(m_)) why = "the front has another --kv or prompt skip";
            else if (h.c != (int64_t) m_.pack().experts_range.bytes) why = "the front has another pack";
            net_t0_ = now_us();
            net_reply(why.empty() ? model::Result{} : model::Result{model::Status::Error, why});
            if (!why.empty()) l.close();
            else xolotl::log::info("xolotl deepseek41", "net split: the back is here");
        }
        while (l.open() && l.recv(h, e)) {
            net_t0_ = now_us();
            if (h.bytes > (1ull << 32)) { e = "net split: a call past every size"; break; }
            in.resize((size_t) h.bytes);
            if (!l.recv_bytes(in.data(), in.size(), e)) break;
            net_handle(h, in, e);
        }
        l.close();
        xolotl::log::info("xolotl deepseek41", "net split: %s", e.empty() ? "the link closed" : e.c_str());
        end_prompt();
        drop_row0();
        kv_trim(0);   // the next back starts from nothing
        hist_.clear();
        whole_from_ = 0;
    }
}

bool Session::net_start(std::string& err) {
    if (m_.net_front()) return net_serve(err);
    const net::Config& c = net::config();
    xolotl::log::info("xolotl deepseek41", "net split: waiting for the front at %s:%d", c.host.c_str(), c.port);
    if (!m_.net_link().connect(c.host, c.port, 900, err)) return false;
    net::Header h = head(net::kHello, 0, m_.layer_lo());
    h.a = m_.context();
    h.b = format_word(m_);
    h.c = (int64_t) m_.pack().experts_range.bytes;
    if (!m_.net_link().send(h, nullptr, 0, err)) return false;
    ++net_owed_;
    if (const model::Result r = net_answer(nullptr, 0); !r.ok()) { err = r.message; return false; }
    xolotl::log::info("xolotl deepseek41", "net split: the front runs layers 0..%d", m_.layer_lo() - 1);
    return true;
}

bool net_start(model::ModelSession& session, std::string& err) { return static_cast<Session&>(session).net_start(err); }

}  // namespace xolotl::models::deepseek41
