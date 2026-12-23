// src/models/deepseek41/net_split.cpp - see net_split.hpp.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "models/deepseek41/net_split.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <thread>

namespace xolotl::models::deepseek41::net {
namespace {

#ifdef _WIN32
using Sock = SOCKET;
void start() {
    static const int once = [] { WSADATA d; return WSAStartup(MAKEWORD(2, 2), &d); }();
    (void) once;
}
void shut(Sock s) { closesocket(s); }
std::string why() { return "socket error " + std::to_string(WSAGetLastError()); }
bool interrupted() { return false; }
int poll_in(Sock s) { WSAPOLLFD p{s, POLLRDNORM, 0}; return WSAPoll(&p, 1, 0); }
#else
using Sock = int;
void start() {}
void shut(Sock s) { ::close(s); }
std::string why() { return std::strerror(errno); }
bool interrupted() { return errno == EINTR; }
int poll_in(Sock s) { pollfd p{s, POLLIN, 0}; return ::poll(&p, 1, 0); }
#endif

Config read_config() {
    Config c;
    const char* role = std::getenv("XOLOTL_NET_ROLE");
    if (!role || !*role) return c;
    const std::string r = role;
    const char *peer = std::getenv("XOLOTL_NET_PEER"), *cut = std::getenv("XOLOTL_NET_CUT");
    c.role = r == "front" ? Role::Front : r == "back" ? Role::Back : Role::None;
    if (c.role == Role::None) { c.error = "XOLOTL_NET_ROLE is " + r + ": front or back"; return c; }
    const std::string p = peer ? peer : "";
    const size_t colon = p.rfind(':');
    if (colon == std::string::npos || colon == 0) { c.error = "XOLOTL_NET_PEER: HOST:PORT"; return c; }
    c.host = p.substr(0, colon);
    c.port = std::atoi(p.c_str() + colon + 1);
    c.cut = cut ? std::atoi(cut) : 0;
    if (c.port <= 0 || c.port > 65535) c.error = "XOLOTL_NET_PEER: HOST:PORT";
    // past the last kv-source layer: the back mirrors that one's cache alone
    if (c.cut < 21 || c.cut > 39) c.error = "XOLOTL_NET_CUT: 21 to 39";
    return c;
}

bool resolve(const std::string& host, int port, sockaddr_in& a, std::string& err) {
    a = {};
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t) port);
    if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) == 1) return true;
    err = "XOLOTL_NET_PEER: " + host + " is no IPv4 address";
    return false;
}

}  // namespace

const Config& config() {
    static const Config c = read_config();
    return c;
}

Link::~Link() {
    close();
    if (listen_ != kNone) shut((Sock) listen_);
}

void Link::close() {
    if (fd_ != kNone) shut((Sock) fd_);
    fd_ = kNone;
}

void Link::tune() {
    int on = 1, buf = 8 << 20;
    setsockopt((Sock) fd_, IPPROTO_TCP, TCP_NODELAY, (const char*) &on, sizeof on);
    setsockopt((Sock) fd_, SOL_SOCKET, SO_KEEPALIVE, (const char*) &on, sizeof on);
    setsockopt((Sock) fd_, SOL_SOCKET, SO_SNDBUF, (const char*) &buf, sizeof buf);
    setsockopt((Sock) fd_, SOL_SOCKET, SO_RCVBUF, (const char*) &buf, sizeof buf);
}

bool Link::accept(const std::string& host, int port, std::string& err) {
    start();
    close();
    if (listen_ == kNone) {
        sockaddr_in a;
        if (!resolve(host, port, a, err)) return false;
        const Sock s = socket(AF_INET, SOCK_STREAM, 0);
        if ((intptr_t) s == kNone) { err = why(); return false; }
        int on = 1;
#ifndef _WIN32
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char*) &on, sizeof on);
#else
        setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*) &on, sizeof on);
#endif
        if (bind(s, (const sockaddr*) &a, sizeof a) != 0 || listen(s, 1) != 0) {
            err = "cannot listen on " + host + ":" + std::to_string(port) + ": " + why();
            shut(s);
            return false;
        }
        listen_ = (intptr_t) s;
    }
    for (;;) {
        const Sock s = ::accept((Sock) listen_, nullptr, nullptr);
        if ((intptr_t) s != kNone) { fd_ = (intptr_t) s; break; }
        if (!interrupted()) { err = "accept: " + why(); return false; }
    }
    tune();
    return true;
}

bool Link::connect(const std::string& host, int port, int seconds, std::string& err) {
    start();
    close();
    sockaddr_in a;
    if (!resolve(host, port, a, err)) return false;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    for (;;) {
        const Sock s = socket(AF_INET, SOCK_STREAM, 0);
        if ((intptr_t) s == kNone) { err = why(); return false; }
        if (::connect(s, (const sockaddr*) &a, sizeof a) == 0) {
            fd_ = (intptr_t) s;
            tune();
            return true;
        }
        err = "cannot reach the front at " + host + ":" + std::to_string(port) + ": " + why();
        shut(s);
        if (std::chrono::steady_clock::now() >= until) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}

bool Link::send_bytes(const void* p, size_t n, std::string& err) {
    if (!open()) { err = "net split: no link"; return false; }
    const char* at = (const char*) p;
    while (n > 0) {
#ifdef _WIN32
        const auto k = ::send((Sock) fd_, at, (int) std::min<size_t>(n, 1u << 30), 0);
#else
        const auto k = ::send((Sock) fd_, at, n, MSG_NOSIGNAL);
#endif
        if (k <= 0) {
            if (k < 0 && interrupted()) continue;
            err = "net split: the link broke while sending: " + why();
            close();
            return false;
        }
        at += k;
        n -= (size_t) k;
    }
    return true;
}

bool Link::send(Header h, const void* data, size_t bytes, std::string& err) {
    if (!open()) { err = "net split: no link"; return false; }
    h.bytes = bytes;
    return send_bytes(&h, sizeof h, err) && (bytes == 0 || send_bytes(data, bytes, err));
}

bool Link::recv_bytes(void* p, size_t n, std::string& err) {
    if (!open()) { err = "net split: no link"; return false; }
    char* at = (char*) p;
    while (n > 0) {
        const auto k = ::recv((Sock) fd_, at, (int) std::min<size_t>(n, 1u << 30), 0);
        if (k <= 0) {
            if (k < 0 && interrupted()) continue;
            err = k == 0 ? "net split: the peer closed the link" : "net split: the link broke while receiving: " + why();
            close();
            return false;
        }
        at += k;
        n -= (size_t) k;
    }
    return true;
}

bool Link::recv(Header& h, std::string& err) {
    if (!recv_bytes(&h, sizeof h, err)) return false;
    if (h.magic != Header{}.magic) {
        if ((h.magic & 0xffff0000u) == kWireTag) {
            err = "net split: the other machine's engine speaks version " + std::to_string(h.magic & 0xffff) +
                  " of the link, this one version " + std::to_string(kWireVersion) + ": build both from matching sources";
            std::string e;
            const Header mine;
            send_bytes(&mine, sizeof mine, e);   // the other end reads this version from it
        } else {
            err = "net split: the peer speaks another protocol";
        }
        close();
        return false;
    }
    return true;
}

bool Link::readable() const { return fd_ == kNone || poll_in((Sock) fd_) != 0; }

}  // namespace xolotl::models::deepseek41::net
