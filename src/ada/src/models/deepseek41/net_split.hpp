// src/models/deepseek41/net_split.hpp - the layers of one model divided between two machines over TCP.
//
// The front machine runs layers 0..cut-1 (with the Engram), the back machine layers cut.. with the head, the drafter and
// the server. Both load the same pack. The back drives: every call that moves the conversation's state is sent to the
// front, which waits for them inside DsModel::attach (session_net.cpp). What crosses the cut: a row's four streams and the
// last FFN's pre-mix, layer 20's candidate blocks (the later index sources read them) and its compressed rows, and, when
// the cut does not fall on an index source, the rows the last one selected (the layers up to the next one read them).
//
//   XOLOTL_NET_ROLE=front|back   XOLOTL_NET_PEER=HOST:PORT (front: the address it listens on)   XOLOTL_NET_CUT=21..39
#pragma once

#include <cstdint>
#include <string>

namespace xolotl::models::deepseek41::net {

enum class Role { None, Front, Back };

struct Config {
    Role role = Role::None;
    std::string host;
    int port = 0;
    int cut = 0;
    std::string error;   ///< set when the variables do not make a configuration
};
/// The environment's configuration, read once.
const Config& config();

enum Op : uint32_t {
    kHello = 1, kStep, kDraft, kPrefill, kEmbed, kStop, kEndPrompt, kHistory, kTrim, kRoom, kBack, kRunSave, kRunRestore,
    kCellsSave, kCellsRestore,
    kReply = 100,      ///< the answer of a call: `status` 0, or the payload is the message
    kRows, kNear, kChunkEnd,   ///< a read's stream: compressed rows, rows that go on past the cut, a chunk of the front is done
};

/// The version of what crosses the link: raise it with any change to Op, Header, a payload or the order of the calls. The
/// two machines may run different engines, whose copies of these files must match.
constexpr uint32_t kWireVersion = 1;
constexpr uint32_t kWireTag = 0x4E530000;   ///< the magic's upper half; the lower one is the version

struct Header {
    uint32_t magic = kWireTag | kWireVersion;
    uint32_t op = 0;
    int32_t status = 0, n = 0;
    int64_t pos = 0, a = 0, b = 0, c = 0;
    uint64_t bytes = 0;   ///< of payload behind the header
};

class Link {
public:
    ~Link();
    /// Front: listens on host:port (once), then takes one connection.
    bool accept(const std::string& host, int port, std::string& err);
    /// Back: connects, trying for `seconds`.
    bool connect(const std::string& host, int port, int seconds, std::string& err);
    void close();
    bool open() const { return fd_ != kNone; }
    bool send(Header h, const void* data, size_t bytes, std::string& err);
    /// More of a message whose length both ends know.
    bool send_bytes(const void* p, size_t n, std::string& err);
    bool recv(Header& h, std::string& err);
    bool recv_bytes(void* p, size_t n, std::string& err);
    /// Bytes wait to be read (or the peer is gone).
    bool readable() const;

private:
    static constexpr intptr_t kNone = -1;
    void tune();
    intptr_t fd_ = kNone, listen_ = kNone;
};

}  // namespace xolotl::models::deepseek41::net
