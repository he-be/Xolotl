// tools/v41/engine/ds41_split_net.cpp - the TCP connection of the network layer split (ds41_split_io.hpp).
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "ds41_split_io.hpp"

namespace strata::v41 {

namespace {
#ifdef _WIN32
using sock_t = SOCKET;
const sock_t kBad = INVALID_SOCKET;
void close_sock(sock_t s) { closesocket(s); }
#else
using sock_t = int;
const sock_t kBad = -1;
void close_sock(sock_t s) { ::close(s); }
#endif
constexpr size_t kPiece = (size_t) 4 << 20;

bool wsa() {
#ifdef _WIN32
    static const bool ok = [] { WSADATA w; return WSAStartup(MAKEWORD(2, 2), &w) == 0; }();
    return ok;
#else
    return true;
#endif
}
void tune(sock_t c) {
    int one = 1;
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char *) &one, sizeof(one));
    int buf = 8 << 20;
    setsockopt(c, SOL_SOCKET, SO_SNDBUF, (const char *) &buf, sizeof(buf));
    setsockopt(c, SOL_SOCKET, SO_RCVBUF, (const char *) &buf, sizeof(buf));
}
sock_t S(intptr_t v) { return (sock_t) v; }
}  // namespace

bool Ds41NetConn::listen_on(int port) {
    if (!wsa()) return false;
    sock_t l = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (l == kBad) return false;
    int one = 1;
    setsockopt(l, SOL_SOCKET, SO_REUSEADDR, (const char *) &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    a.sin_port = htons((uint16_t) port);
    if (bind(l, (sockaddr *) &a, sizeof(a)) != 0 || listen(l, 1) != 0) { close_sock(l); return false; }
    listen_s = (intptr_t) l;
    return true;
}

bool Ds41NetConn::accept_one() {
    if (listen_s == -1) return false;
    sock_t c = accept(S(listen_s), nullptr, nullptr);
    if (c == kBad) return false;
    tune(c);
    s = (intptr_t) c;
    return true;
}

bool Ds41NetConn::connect_to(const std::string & hp, double wait_s) {
    if (!wsa()) return false;
    const size_t c = hp.rfind(':');
    if (c == std::string::npos) return false;
    const std::string host = hp.substr(0, c), port = hp.substr(c + 1);
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        addrinfo hints{}, * res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) == 0 && res) {
            sock_t k = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
            if (k != kBad && ::connect(k, res->ai_addr, (int) res->ai_addrlen) == 0) {
                freeaddrinfo(res);
                tune(k);
                s = (intptr_t) k;
                return true;
            }
            if (k != kBad) close_sock(k);
            freeaddrinfo(res);
        }
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > wait_s) return false;
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
}

bool Ds41NetConn::send_all(const void * p, size_t n) {
    const char * c = (const char *) p;
    while (n > 0) {
#ifdef _WIN32
        const int k = send(S(s), c, (int) std::min(n, kPiece), 0);
#else
        const ssize_t k = send(S(s), c, std::min(n, kPiece), MSG_NOSIGNAL);
#endif
        if (k <= 0) return false;
        c += k;
        n -= (size_t) k;
    }
    return true;
}

bool Ds41NetConn::recv_all(void * p, size_t n) {
    char * c = (char *) p;
    while (n > 0) {
#ifdef _WIN32
        const int k = recv(S(s), c, (int) std::min(n, kPiece), 0);
#else
        const ssize_t k = recv(S(s), c, std::min(n, kPiece), MSG_WAITALL);
#endif
        if (k <= 0) return false;
        c += k;
        n -= (size_t) k;
    }
    return true;
}

}  // namespace strata::v41
