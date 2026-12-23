// src/models/deepseek41/session.hpp - one conversation's state and the single-token decode loop.
#pragma once

#include "xolotl/model/adapter.hpp"

#include <memory>
#include <string>

namespace xolotl::models::deepseek41 {

class DsModel;

/// A session over `model`; null with `err` set when the layer ops cannot be built.
std::unique_ptr<model::ModelSession> make_session_impl(DsModel& model, std::string& err);

/// A net split (net_split.hpp), once the model stands: the back machine connects to the front; the front serves the back's
/// calls and does not return while it can.
bool net_start(model::ModelSession& session, std::string& err);

/// Per-session VRAM bytes for Q6_K verify-head scratch (`head_q8_`), and attachment helper after `DsModel::attach()`.
size_t session_vhead_bytes(int n_embd);
void attach_session_vhead(model::ModelSession& session);

}  // namespace xolotl::models::deepseek41
