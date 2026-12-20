#pragma once
// Small cross-platform socket layer (POSIX sockets / Winsock) used by the
// MAVLink bridges.  Non-blocking by default; the PX4 lockstep link waits with
// a timeout.
#include <cstdint>
#include <string>
#include <vector>

namespace aerosim::net {

bool init();   // WSAStartup on Windows; no-op elsewhere

/// TCP server that serves one client at a time (PX4 SITL connects here).
class TcpServer {
 public:
  ~TcpServer();
  bool listen(uint16_t port, const std::string& bind_address = "0.0.0.0");
  /// Accept a pending client; waits up to timeout_ms (0 = just poll).
  bool accept(int timeout_ms);
  bool connected() const { return client_ >= 0; }
  bool send(const std::vector<uint8_t>& data);
  /// Read whatever is available, waiting up to timeout_ms for the first byte.  -1 = connection closed.
  int receive(std::vector<uint8_t>& out, int timeout_ms);
  void close_client();
  void close();
  uint16_t port() const { return port_; }

 private:
  long long listener_ = -1, client_ = -1;
  uint16_t port_ = 0;
};

/// UDP endpoint.  Sends to a fixed remote, or to whoever spoke to us last
/// (QGroundControl replies from the port it listens on).
class UdpEndpoint {
 public:
  ~UdpEndpoint();
  bool open(uint16_t local_port, const std::string& remote_host, uint16_t remote_port);
  bool send(const std::vector<uint8_t>& data);
  /// Change where send() goes (receive() also switches it to whoever spoke last).
  bool set_remote(const std::string& host, uint16_t port);
  int receive(std::vector<uint8_t>& out, int timeout_ms);
  void close();
  uint16_t local_port() const { return local_port_; }

 private:
  long long sock_ = -1;
  uint16_t local_port_ = 0;
  std::vector<uint8_t> remote_;   // sockaddr storage
};

}  // namespace aerosim::net
