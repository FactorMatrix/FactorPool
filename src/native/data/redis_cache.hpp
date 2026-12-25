#pragma once
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace factorpool::native_data {

// Zero-dependency C++20 POSIX socket RESP2 client for Redis FPCL columnar caching
// with bounded timeouts and automatic graceful fallback when Redis is unavailable.
class NativeRedisClient {
public:
  NativeRedisClient(std::string host, int port, int timeout_ms = 200);

  // Returns raw bytes on hit, std::nullopt on miss or network/timeout fallback.
  std::optional<std::string> get_bytes(const std::string& key);
  // Writes raw bytes with TTL (EX seconds). Returns true on OK, false on fallback.
  bool set_bytes(const std::string& key, const void* data, std::size_t len, int ttl_seconds = 3600);
  // Deletes a key. Returns number deleted or 0 on fallback.
  std::int64_t del_key(const std::string& key);

private:
  int connect_socket() const;
  bool send_all(int fd, const char* data, std::size_t len) const;
  bool recv_exact(int fd, char* buf, std::size_t len) const;
  bool recv_line(int fd, std::string& out) const;

  std::string host_;
  int port_;
  int timeout_ms_;
};

// Python C API entry points
PyObject* native_redis_get_bytes(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_redis_set_bytes(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* native_redis_del_key(PyObject* self, PyObject* args, PyObject* kwargs);

}  // namespace factorpool::native_data
