// src/models/deepseek41/prefill.hpp - batched prompt processing for DeepSeek-V4.1: a chunk of tokens per layer call.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace xolotl::model { struct PrefillCallbacks; }

namespace xolotl::models::deepseek41 {

class DsModel;
class LayerOps;

class Prefill {
public:
    virtual ~Prefill() = default;
    /// Optional: queued at the start of each layer with its streams [T][4][n_embd], on the chunk's stream.
    std::function<void(int layer, const float* x, int T, void* stream)> layer_tap;
    /// Optional: a chunk of T tokens at pos0 has run; false with `err` fails the read.
    std::function<bool(int T, int64_t pos0, std::string& err)> chunk_done;
    /// Runs tokens[0..n) at positions pos0.. through the layers, chunk by chunk, leaving the layer state exactly as
    /// n single-token steps would for what any token from the read's stop on reads. `rows_after`: positions between these
    /// tokens and the stop (-1 unknown): rows further from it than the layers past the first ratio-1 layer can see stop at
    /// that layer's compressor. `hist` is the session's token history (extended here).
    virtual bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
                     std::string& err, const model::PrefillCallbacks& callbacks,
                     const int32_t* next_tokens = nullptr, int next_n = 0) = 0;
    /// The last run left rows short of the last layers.
    virtual bool left_rows() const = 0;
    /// The same for n rows of input embeddings [n][n_embd] (an encoded picture) in place of token embeddings. The
    /// rows take the image router bias and no Engram; they enter `hist` as -1 (a dead id for the n-gram hash).
    virtual bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
                                const model::PrefillCallbacks& callbacks) = 0;
    /// A net split's front (net_split.hpp): called when a chunk of T tokens at pos0 has run this machine's layers. `x` and
    /// `coef`: the streams and the last FFN's pre-mix of its last `near_rows` rows, which go on past the cut.
    struct CutRows {
        int64_t pos0;
        int T, near_rows;
        const float *x, *coef;
        bool image;
    };
    std::function<bool(const CutRows& c, std::string& err)> cut_out;
    /// Its back: takes rows row0.. of a chunk as the front's cut_out gave them (pinned host memory, copied on return), and
    /// runs this machine's layers over the T rows taken, which stand at pos0..
    virtual bool take_rows(int row0, int n, const float* x, const float* coef, std::string& err) = 0;
    virtual bool run_taken(int T, int64_t pos0, bool image, std::string& err) = 0;
    /// The most rows of a chunk.
    virtual int capacity() const = 0;
    /// Drains and discards any prefetched next-chunk Engram reads (e.g. on prompt end, rewind or history restore).
    virtual void cancel_ahead() {}
    /// Opens temporary split-mode PeerShare helpers borrowing the idle partner GPU when free VRAM permits. Safe to
    /// skip or fail softly: the run proceeds on a single card per half when VRAM is tight.
    virtual void open_split_shares(int total_tokens, bool allow_skip = true) {
        (void) total_tokens;
        (void) allow_skip;
    }
    /// Closes any temporary split-mode PeerShare helpers so decode keeps 100% of VRAM.
    virtual void close_split_shares() {}
};

/// `ops` and `stream` (a cudaStream_t) outlive the result.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string& err);

/// With gpu-mode split: the layers below `model.split_at()` run on `ops[0]` and `stream[0]`, the rest on `ops[1]` and
/// `stream[1]` (cudaStream_t); the chunks' state crosses the cut through the object's staging. They outlive the result.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const ops[2], void* const stream[2], int max_chunk,
                                      std::string& err);

}  // namespace xolotl::models::deepseek41
