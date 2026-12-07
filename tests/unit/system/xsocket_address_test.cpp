/**
 * Byte order of the socket address structures.
 *
 * XSocket::Bind(), Connect() and SendTo() hand an N_XSOCKADDR_IN straight to
 * the host socket call as a sockaddr. That works because the struct's sin_port
 * and sin_addr are rex::be members, so the bytes it holds are already in the
 * network order the socket call wants -- and it stops working the moment
 * something converts those members instead of copying them, because reading a
 * be<> member gives a host-order value. SendTo() used to do exactly that, and
 * sent every datagram to a byte-reversed address: a title asking for
 * 127.0.0.1:1001 reached 1.0.0.127:59651.
 *
 * These tests look at the raw bytes, so they need no sockets and no winsock.
 */
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>

#include <rex/system/xsocket.h>

using rex::system::N_XSOCKADDR_IN;
using rex::system::XSOCKADDR_IN;

namespace {

// 127.0.0.1:1001, the port Fable II's co-op socket binds.
constexpr uint8_t kLoopbackPortBytes[2] = {0x03, 0xE9};
constexpr uint8_t kLoopbackAddrBytes[4] = {0x7F, 0x00, 0x00, 0x01};

const uint8_t* BytesOf(const void* p) {
  return static_cast<const uint8_t*>(p);
}

}  // namespace

TEST_CASE("N_XSOCKADDR_IN has a sockaddr_in's layout", "[xsocket]") {
  // Hardcoded rather than compared against the real sockaddr_in so the test
  // stays free of platform socket headers; xsocket.cpp static_asserts the
  // comparison itself.
  CHECK(sizeof(N_XSOCKADDR_IN) == 16);
  CHECK(offsetof(N_XSOCKADDR_IN, sin_family) == 0);
  CHECK(offsetof(N_XSOCKADDR_IN, sin_port) == 2);
  CHECK(offsetof(N_XSOCKADDR_IN, sin_addr) == 4);
  CHECK(offsetof(N_XSOCKADDR_IN, x_sin_zero) == 8);
}

TEST_CASE("N_XSOCKADDR_IN holds the port and address in network order", "[xsocket]") {
  N_XSOCKADDR_IN addr{};
  addr.sin_family = 2;  // AF_INET, host order, like a native sockaddr_in
  addr.sin_port = 1001;
  addr.sin_addr = 0x7F000001;

  const uint8_t* bytes = BytesOf(&addr);
  CHECK(std::memcmp(bytes + 2, kLoopbackPortBytes, sizeof(kLoopbackPortBytes)) == 0);
  CHECK(std::memcmp(bytes + 4, kLoopbackAddrBytes, sizeof(kLoopbackAddrBytes)) == 0);

  // The family is the one member a native sockaddr_in keeps in host order.
  CHECK(bytes[0] == 2);
  CHECK(bytes[1] == 0);
}

TEST_CASE("A guest XSOCKADDR_IN converts without changing those bytes", "[xsocket]") {
  // What a title leaves in guest memory: every field big-endian.
  XSOCKADDR_IN guest{};
  guest.sin_family = 2;
  guest.sin_port = 1001;
  guest.sin_addr = 0x7F000001;

  N_XSOCKADDR_IN native(&guest);
  const uint8_t* bytes = BytesOf(&native);
  CHECK(native.sin_family == 2);
  CHECK(std::memcmp(bytes + 2, kLoopbackPortBytes, sizeof(kLoopbackPortBytes)) == 0);
  CHECK(std::memcmp(bytes + 4, kLoopbackAddrBytes, sizeof(kLoopbackAddrBytes)) == 0);

  // Reading the members back gives host-order values -- the step that has to
  // be undone by anything copying them into a native sockaddr_in field by
  // field, and the reason SendTo() casts the struct instead.
  CHECK(static_cast<uint16_t>(native.sin_port) == 1001);
  CHECK(static_cast<uint32_t>(native.sin_addr) == 0x7F000001u);
}
