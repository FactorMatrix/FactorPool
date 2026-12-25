#include "redis_cache.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <stdexcept>
#include <string>

namespace factorpool::native_data {

NativeRedisClient::NativeRedisClient(std::string host, int port, int timeout_ms)
    : host_(std::move(host)), port_(port), timeout_ms_(timeout_ms > 0 ? timeout_ms : 200) {}

int NativeRedisClient::connect_socket() const {
  struct addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;

  const std::string port_str = std::to_string(port_);
  struct addrinfo* res = nullptr;
  if (::getaddrinfo(host_.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
    return -1;
  }

  int fd = -1;
  for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
    fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (fd < 0) continue;

    // Non-blocking connect with poll() bounded by timeout_ms_
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);

    int rc = ::connect(fd, rp->ai_addr, rp->ai_addrlen);
    if (rc < 0 && errno == EINPROGRESS) {
      struct pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLOUT;
      rc = ::poll(&pfd, 1, timeout_ms_);
      if (rc > 0) {
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
          rc = 0;
        } else {
          rc = -1;
        }
      } else {
        rc = -1;
      }
    }

    if (rc == 0) {
      if (flags >= 0) ::fcntl(fd, F_SETFL, flags);
      struct timeval tv{};
      tv.tv_sec = timeout_ms_ / 1000;
      tv.tv_usec = (timeout_ms_ % 1000) * 1000;
      ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
      break;
    }
    ::close(fd);
    fd = -1;
  }
  ::freeaddrinfo(res);
  return fd;
}

bool NativeRedisClient::send_all(int fd, const char* data, std::size_t len) const {
  std::size_t sent = 0;
  while (sent < len) {
    const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
    if (n <= 0) return false;
    sent += static_cast<std::size_t>(n);
  }
  return true;
}

bool NativeRedisClient::recv_exact(int fd, char* buf, std::size_t len) const {
  std::size_t got = 0;
  while (got < len) {
    const ssize_t n = ::recv(fd, buf + got, len - got, 0);
    if (n <= 0) return false;
    got += static_cast<std::size_t>(n);
  }
  return true;
}

bool NativeRedisClient::recv_line(int fd, std::string& out) const {
  out.clear();
  char ch = 0;
  while (out.size() < 65536) {
    const ssize_t n = ::recv(fd, &ch, 1, 0);
    if (n <= 0) return false;
    out.push_back(ch);
    if (out.size() >= 2 && out[out.size() - 2] == '\r' && out.back() == '\n') {
      out.resize(out.size() - 2);
      return true;
    }
  }
  return false;
}

std::optional<std::string> NativeRedisClient::get_bytes(const std::string& key) {
  const int fd = connect_socket();
  if (fd < 0) return std::nullopt;
  struct FdGuard {
    int f;
    ~FdGuard() { if (f >= 0) ::close(f); }
  } guard{fd};

  std::string cmd = "*2\r\n$3\r\nGET\r\n$" + std::to_string(key.size()) + "\r\n" + key + "\r\n";
  if (!send_all(fd, cmd.data(), cmd.size())) return std::nullopt;

  std::string hdr;
  if (!recv_line(fd, hdr) || hdr.empty() || hdr[0] != '$') return std::nullopt;
  const long long len = std::stoll(hdr.substr(1));
  if (len < 0) return std::nullopt;  // $-1 nil cache miss

  std::string payload(static_cast<std::size_t>(len), '\0');
  if (len > 0 && !recv_exact(fd, payload.data(), static_cast<std::size_t>(len))) {
    return std::nullopt;
  }
  char crlf[2];
  if (!recv_exact(fd, crlf, 2)) return std::nullopt;
  return payload;
}

bool NativeRedisClient::set_bytes(const std::string& key, const void* data, std::size_t len, int ttl_seconds) {
  const int fd = connect_socket();
  if (fd < 0) return false;
  struct FdGuard {
    int f;
    ~FdGuard() { if (f >= 0) ::close(f); }
  } guard{fd};

  const std::string ttl_str = std::to_string(ttl_seconds > 0 ? ttl_seconds : 3600);
  std::string hdr = "*5\r\n$3\r\nSET\r\n$" + std::to_string(key.size()) + "\r\n" + key +
                    "\r\n$" + std::to_string(len) + "\r\n";
  std::string tail = "\r\n$2\r\nEX\r\n$" + std::to_string(ttl_str.size()) + "\r\n" + ttl_str + "\r\n";

  if (!send_all(fd, hdr.data(), hdr.size())) return false;
  if (len > 0 && !send_all(fd, static_cast<const char*>(data), len)) return false;
  if (!send_all(fd, tail.data(), tail.size())) return false;

  std::string reply;
  if (!recv_line(fd, reply)) return false;
  return !reply.empty() && reply[0] == '+';
}

std::int64_t NativeRedisClient::del_key(const std::string& key) {
  const int fd = connect_socket();
  if (fd < 0) return 0;
  struct FdGuard {
    int f;
    ~FdGuard() { if (f >= 0) ::close(f); }
  } guard{fd};

  std::string cmd = "*2\r\n$3\r\nDEL\r\n$" + std::to_string(key.size()) + "\r\n" + key + "\r\n";
  if (!send_all(fd, cmd.data(), cmd.size())) return 0;

  std::string reply;
  if (!recv_line(fd, reply) || reply.empty() || reply[0] != ':') return 0;
  return std::stoll(reply.substr(1));
}

// ---------------------------------------------------------------------------
// Python C API Entry Points
// ---------------------------------------------------------------------------

PyObject* native_redis_get_bytes(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"host", "port", "key", "timeout_ms", nullptr};
    const char *host = nullptr, *key = nullptr;
    int port = 6379, timeout_ms = 200;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "sis|i:native_redis_get_bytes",
            const_cast<char**>(kwlist), &host, &port, &key, &timeout_ms)) {
      return nullptr;
    }
    std::optional<std::string> res;
    PyThreadState* thread = PyEval_SaveThread();
    NativeRedisClient client(host, port, timeout_ms);
    res = client.get_bytes(key);
    PyEval_RestoreThread(thread);

    if (!res.has_value()) Py_RETURN_NONE;
    return PyBytes_FromStringAndSize(res->data(), static_cast<Py_ssize_t>(res->size()));
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_redis_set_bytes(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"host", "port", "key", "payload", "ttl_seconds", "timeout_ms", nullptr};
    const char *host = nullptr, *key = nullptr;
    PyObject* payload_obj = nullptr;
    int port = 6379, ttl_seconds = 3600, timeout_ms = 200;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "sisO|ii:native_redis_set_bytes",
            const_cast<char**>(kwlist), &host, &port, &key, &payload_obj, &ttl_seconds, &timeout_ms)) {
      return nullptr;
    }
    Py_buffer view{};
    if (PyObject_GetBuffer(payload_obj, &view, PyBUF_SIMPLE) != 0) return nullptr;

    bool ok = false;
    PyThreadState* thread = PyEval_SaveThread();
    NativeRedisClient client(host, port, timeout_ms);
    ok = client.set_bytes(key, view.buf, static_cast<std::size_t>(view.len), ttl_seconds);
    PyEval_RestoreThread(thread);
    PyBuffer_Release(&view);

    if (ok) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyObject* native_redis_del_key(PyObject*, PyObject* args, PyObject* kwargs) {
  try {
    static const char* kwlist[] = {"host", "port", "key", "timeout_ms", nullptr};
    const char *host = nullptr, *key = nullptr;
    int port = 6379, timeout_ms = 200;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "sis|i:native_redis_del_key",
            const_cast<char**>(kwlist), &host, &port, &key, &timeout_ms)) {
      return nullptr;
    }
    std::int64_t deleted = 0;
    PyThreadState* thread = PyEval_SaveThread();
    NativeRedisClient client(host, port, timeout_ms);
    deleted = client.del_key(key);
    PyEval_RestoreThread(thread);

    return PyLong_FromLongLong(deleted);
  } catch (const std::exception& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

}  // namespace factorpool::native_data
