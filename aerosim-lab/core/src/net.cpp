#include "aerosim/net.hpp"

#include <cerrno>
#include <cstring>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using socklen_t = int;
#define AEROSIM_CLOSE closesocket
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#define AEROSIM_CLOSE ::close
#endif

namespace aerosim::net {

namespace {
using sock_t =
#if defined(_WIN32)
    SOCKET;
#else
    int;
#endif

void set_nonblocking(sock_t s) {
#if defined(_WIN32)
  u_long one = 1;
  ioctlsocket(s, FIONBIO, &one);
#else
  fcntl(s, F_SETFL, fcntl(s, F_GETFL, 0) | O_NONBLOCK);
#endif
}

bool wait_readable(sock_t s, int timeout_ms) {
#if defined(_WIN32)
  fd_set set;
  FD_ZERO(&set);
  FD_SET(s, &set);
  timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
  return select(0, &set, nullptr, nullptr, &tv) > 0;
#else
  pollfd p{s, POLLIN, 0};
  return ::poll(&p, 1, timeout_ms) > 0;
#endif
}

bool resolve(const std::string& host, uint16_t port, sockaddr_in& out) {
  std::memset(&out, 0, sizeof out);
  out.sin_family = AF_INET;
  out.sin_port = htons(port);
  if (inet_pton(AF_INET, host.c_str(), &out.sin_addr) == 1) return true;
  addrinfo hints{};
  hints.ai_family = AF_INET;
  addrinfo* res = nullptr;
  if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) return false;
  out.sin_addr = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
  freeaddrinfo(res);
  return true;
}
}  // namespace

bool init() {
#if defined(_WIN32)
  static bool done = false;
  if (!done) {
    WSADATA d;
    done = WSAStartup(MAKEWORD(2, 2), &d) == 0;
  }
  return done;
#else
  return true;
#endif
}

// ============================================================================ TCP
TcpServer::~TcpServer() { close(); }

bool TcpServer::listen(uint16_t port, const std::string& bind_address) {
  init();
  close();
  const sock_t s = ::socket(AF_INET, SOCK_STREAM, 0);
  if (s == static_cast<sock_t>(-1)) return false;
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof one);
  sockaddr_in a;
  if (!resolve(bind_address, port, a) || ::bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || ::listen(s, 1) != 0) {
    AEROSIM_CLOSE(s);
    return false;
  }
  socklen_t len = sizeof a;
  getsockname(s, reinterpret_cast<sockaddr*>(&a), &len);
  port_ = ntohs(a.sin_port);
  set_nonblocking(s);
  listener_ = static_cast<long long>(s);
  return true;
}

bool TcpServer::accept(int timeout_ms) {
  if (listener_ < 0) return false;
  if (client_ >= 0) return true;
  const sock_t l = static_cast<sock_t>(listener_);
  if (!wait_readable(l, timeout_ms)) return false;
  const sock_t c = ::accept(l, nullptr, nullptr);
  if (c == static_cast<sock_t>(-1)) return false;
  int one = 1;
  setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof one);
  set_nonblocking(c);
  client_ = static_cast<long long>(c);
  return true;
}

bool TcpServer::send(const std::vector<uint8_t>& data) {
  if (client_ < 0) return false;
  const sock_t c = static_cast<sock_t>(client_);
  size_t off = 0;
  while (off < data.size()) {
#if defined(_WIN32)
    const int n = ::send(c, reinterpret_cast<const char*>(data.data() + off), static_cast<int>(data.size() - off), 0);
#else
    const ssize_t n = ::send(c, data.data() + off, data.size() - off, MSG_NOSIGNAL);
#endif
    if (n <= 0) {
#if defined(_WIN32)
      if (WSAGetLastError() == WSAEWOULDBLOCK) continue;
#else
      if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
#endif
      close_client();
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

int TcpServer::receive(std::vector<uint8_t>& out, int timeout_ms) {
  if (client_ < 0) return -1;
  const sock_t c = static_cast<sock_t>(client_);
  if (!wait_readable(c, timeout_ms)) return 0;
  uint8_t buf[4096];
  int total = 0;
  for (;;) {
#if defined(_WIN32)
    const int n = ::recv(c, reinterpret_cast<char*>(buf), sizeof buf, 0);
#else
    const ssize_t n = ::recv(c, buf, sizeof buf, 0);
#endif
    if (n == 0) { close_client(); return total > 0 ? total : -1; }
    if (n < 0) break;
    out.insert(out.end(), buf, buf + n);
    total += static_cast<int>(n);
    if (static_cast<size_t>(n) < sizeof buf) break;
  }
  return total;
}

void TcpServer::close_client() {
  if (client_ >= 0) AEROSIM_CLOSE(static_cast<sock_t>(client_));
  client_ = -1;
}

void TcpServer::close() {
  close_client();
  if (listener_ >= 0) AEROSIM_CLOSE(static_cast<sock_t>(listener_));
  listener_ = -1;
}

// ============================================================================ UDP
UdpEndpoint::~UdpEndpoint() { close(); }

bool UdpEndpoint::open(uint16_t local_port, const std::string& remote_host, uint16_t remote_port) {
  init();
  close();
  const sock_t s = ::socket(AF_INET, SOCK_DGRAM, 0);
  if (s == static_cast<sock_t>(-1)) return false;
  sockaddr_in a;
  resolve("0.0.0.0", local_port, a);
  if (::bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
    AEROSIM_CLOSE(s);
    return false;
  }
  socklen_t len = sizeof a;
  getsockname(s, reinterpret_cast<sockaddr*>(&a), &len);
  local_port_ = ntohs(a.sin_port);
  set_nonblocking(s);
  sockaddr_in r;
  if (!resolve(remote_host, remote_port, r)) {
    AEROSIM_CLOSE(s);
    return false;
  }
  remote_.assign(reinterpret_cast<uint8_t*>(&r), reinterpret_cast<uint8_t*>(&r) + sizeof r);
  sock_ = static_cast<long long>(s);
  return true;
}

bool UdpEndpoint::set_remote(const std::string& host, uint16_t port) {
  sockaddr_in r;
  if (!resolve(host, port, r)) return false;
  remote_.assign(reinterpret_cast<uint8_t*>(&r), reinterpret_cast<uint8_t*>(&r) + sizeof r);
  return true;
}

bool UdpEndpoint::send(const std::vector<uint8_t>& data) {
  if (sock_ < 0) return false;
  const int n = static_cast<int>(::sendto(static_cast<sock_t>(sock_), reinterpret_cast<const char*>(data.data()),
                                          static_cast<int>(data.size()), 0,
                                          reinterpret_cast<const sockaddr*>(remote_.data()),
                                          static_cast<socklen_t>(remote_.size())));
  return n == static_cast<int>(data.size());
}

int UdpEndpoint::receive(std::vector<uint8_t>& out, int timeout_ms) {
  if (sock_ < 0) return -1;
  const sock_t s = static_cast<sock_t>(sock_);
  if (timeout_ms > 0 && !wait_readable(s, timeout_ms)) return 0;
  int total = 0;
  uint8_t buf[2048];
  for (;;) {
    sockaddr_in from{};
    socklen_t fl = sizeof from;
    const int n = static_cast<int>(::recvfrom(s, reinterpret_cast<char*>(buf), sizeof buf, 0,
                                              reinterpret_cast<sockaddr*>(&from), &fl));
    if (n <= 0) break;
    out.insert(out.end(), buf, buf + n);
    total += n;
    remote_.assign(reinterpret_cast<uint8_t*>(&from), reinterpret_cast<uint8_t*>(&from) + sizeof from);   // reply to sender
  }
  return total;
}

void UdpEndpoint::close() {
  if (sock_ >= 0) AEROSIM_CLOSE(static_cast<sock_t>(sock_));
  sock_ = -1;
}

}  // namespace aerosim::net
