#pragma once

#include "ds41_pipeline.hpp"

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_memory.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::v41 {

/// DS41 host images for Strata-style --serve conversation caching (RAM budget + optional disk tier).
struct Ds41ConvImage {
    std::vector<int32_t> ids;
    std::vector<strata::core::ConversationImageKey> imgs;   // the pictures among ids (image_keys)
    std::vector<uint8_t> stage0;
    std::vector<std::vector<uint8_t>> later_stages;
    std::vector<strata::core::ConversationCheckpoint> checkpoints;
    int64_t snap_pos = -1;
    std::vector<float> snap_logits;
    size_t bytes() const;
};

/// The pictures of a conversation as the cache compares them: one key per image position (its identity, as the serve's
/// conv_img_ident gives it; 0 = text) below n.  Two conversations with the same tokens and other pictures never match.
std::vector<strata::core::ConversationImageKey> ds41_image_keys(const std::vector<uint64_t> & ident, size_t n);

class Ds41ConversationServe {
public:
    Ds41ConversationServe(int64_t cache_mib, int slots, int64_t min_tokens, int prompt_cache_every,
                          const std::string & disk_root);

    bool enabled() const { return cache_.enabled(); }
    bool wants(int64_t tokens) const { return cache_.wants(tokens); }
    size_t parked() const { return cache_.size(); }

    /// Tokens the best parked conversation would give this prompt (0: none) - read-only.
    int64_t offer(const std::vector<int> & prompt, const std::vector<uint64_t> & ident = {}) const {
        return enabled() ? cache_.best(prompt, ds41_image_keys(ident, prompt.size()), true).tokens : 0;
    }

    /// Park the live session before switching to an unrelated request.
    /// `ident`: the conversation's per-position picture identities (empty / all 0: text only).
    bool park_live(Ds41Pipeline & pipe, const std::vector<int> & live_ids, int snap_len, int64_t positions,
                   const std::vector<float> & snap_logits, std::string & err,
                   const std::vector<strata::core::ConversationImageKey> & imgs = {});

    /// Restore the best matching parked conversation; returns tokens restored (0 = miss).
    int try_restore(Ds41Pipeline & pipe, const std::vector<int> & prompt, const std::vector<uint64_t> & ident,
                    std::vector<int> & live_out, int & snap_len_out, std::vector<float> & snap_logits_out, std::string & err);

    /// The network split's master (STRATA_SPLIT_NET_BACK): try_restore, but the worker restores the same conversation
    /// first - `remote(ids)` asks it for the entry holding exactly these tokens.  A refusal drops the entry here too
    /// (the worker's cache evicted it: its stage sizes differ) and returns 0, a miss.
    int try_restore_net(Ds41Pipeline & pipe, const std::vector<int> & prompt, const std::vector<uint64_t> & ident,
                        std::vector<int> & live_out, int & snap_len_out, std::vector<float> & snap_logits_out, std::string & err,
                        const std::function<bool(const std::vector<int32_t> &,
                                                 const std::vector<strata::core::ConversationImageKey> &)> & remote);
    /// The network split's worker: restore the parked conversation whose tokens are exactly `ids` (false: none).
    bool restore_exact(Ds41Pipeline & pipe, const std::vector<int32_t> & ids,
                       const std::vector<strata::core::ConversationImageKey> & imgs, std::string & err);

    void drop_all(Ds41Pipeline & pipe);

    /// After prefill, optionally append a prompt-cache checkpoint.
    void maybe_checkpoint(Ds41Pipeline & pipe, const std::vector<int> & ids, int64_t token_pos);

private:
    strata::core::ConversationCache cache_;
    int prompt_every_ = 0;
    std::string disk_root_;

    bool capture_image(Ds41Pipeline & pipe, int64_t positions, Ds41ConvImage & out, std::string & err) const;
    bool restore_image(Ds41Pipeline & pipe, const Ds41ConvImage & in, std::string & err) const;
    strata::core::SavedConversation pack(const Ds41ConvImage & img) const;
    bool unpack(const strata::core::SavedConversation & saved, Ds41ConvImage & out) const;
};

}  // namespace strata::v41
