#ifndef TSPC_SUPPORT_TOOL_HYGIENE_H
#define TSPC_SUPPORT_TOOL_HYGIENE_H

#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__clang__) || defined(__GNUC__)
#define TSPC_NO_SANITIZE_ATTR __attribute__((no_sanitize("address", "undefined")))
#else
#define TSPC_NO_SANITIZE_ATTR
#endif

namespace tspc {
namespace detail {

TSPC_NO_SANITIZE_ATTR inline void writeAllFd(int fd, const char *data, size_t len) {
  while (len > 0) {
    ssize_t n = ::write(fd, data, len);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return;
    }
    data += n;
    len -= size_t(n);
  }
}

TSPC_NO_SANITIZE_ATTR inline size_t validUtf8Len(const unsigned char *s, size_t avail) {
  if (avail == 0)
    return 0;
  unsigned char b0 = s[0];
  if (b0 >= 0x01 && b0 <= 0x7f)
    return 1;
  if (b0 == 0x00)
    return 0;
  if (b0 >= 0xc2 && b0 <= 0xdf) {
    if (avail >= 2 && (s[1] & 0xc0) == 0x80)
      return 2;
    return 0;
  }
  if (b0 >= 0xe0 && b0 <= 0xef) {
    if (avail >= 3 && (s[1] & 0xc0) == 0x80 && (s[2] & 0xc0) == 0x80) {
      if (b0 == 0xe0 && s[1] < 0xa0)
        return 0;
      if (b0 == 0xed && s[1] >= 0xa0)
        return 0;
      return 3;
    }
    return 0;
  }
  if (b0 >= 0xf0 && b0 <= 0xf4) {
    if (avail >= 4 && (s[1] & 0xc0) == 0x80 && (s[2] & 0xc0) == 0x80 && (s[3] & 0xc0) == 0x80) {
      if (b0 == 0xf0 && s[1] < 0x90)
        return 0;
      if (b0 == 0xf4 && s[1] >= 0x90)
        return 0;
      return 4;
    }
    return 0;
  }
  return 0;
}

TSPC_NO_SANITIZE_ATTR inline size_t utf8SeqLen(unsigned char lead) {
  if (lead >= 0xc2 && lead <= 0xdf)
    return 2;
  if (lead >= 0xe0 && lead <= 0xef)
    return 3;
  if (lead >= 0xf0 && lead <= 0xf4)
    return 4;
  return 1;
}

TSPC_NO_SANITIZE_ATTR inline void sanitizeStreamToFd(int inFd, int outFd) {
  unsigned char inBuf[4096];
  char outBuf[4096];
  size_t carry = 0;
  size_t outLen = 0;
  auto flushOut = [&]() {
    if (outLen > 0) {
      writeAllFd(outFd, outBuf, outLen);
      outLen = 0;
    }
  };
  auto emitBytes = [&](const char *p, size_t n) {
    if (outLen + n > sizeof(outBuf))
      flushOut();
    std::memcpy(outBuf + outLen, p, n);
    outLen += n;
  };
  for (;;) {
    ssize_t got = ::read(inFd, inBuf + carry, sizeof(inBuf) - carry);
    if (got < 0) {
      if (errno == EINTR)
        continue;
      break;
    }
    size_t total = carry + size_t(got);
    bool eof = (got == 0);
    size_t pos = 0;
    while (pos < total) {
      size_t avail = total - pos;
      unsigned char c = inBuf[pos];
      if (c == 0x00) {
        emitBytes("\\00", 3);
        ++pos;
        continue;
      }
      if (c < 0x80) {
        emitBytes(reinterpret_cast<const char *>(inBuf + pos), 1);
        ++pos;
        continue;
      }
      size_t want = utf8SeqLen(c);
      // Keep trailing incomplete UTF-8 lead sequences until the next chunk unless at EOF.
      if (!eof && want > 1 && avail < want)
        break;
      size_t ulen = validUtf8Len(inBuf + pos, avail);
      if (ulen > 0) {
        emitBytes(reinterpret_cast<const char *>(inBuf + pos), ulen);
        pos += ulen;
      } else {
        emitBytes("?", 1);
        ++pos;
      }
    }
    carry = total - pos;
    if (carry > 0)
      std::memmove(inBuf, inBuf + pos, carry);
    flushOut();
    if (eof)
      break;
  }
  flushOut();
}

inline int &origStderrFd() {
  static int fd = -1;
  return fd;
}

inline pid_t &sinkPid() {
  static pid_t pid = -1;
  return pid;
}

inline void flushSanitizedStderr() {
  pid_t pid = sinkPid();
  int orig = origStderrFd();
  if (pid <= 0 || orig < 0)
    return;
  sinkPid() = -1;
  origStderrFd() = -1;

  llvm::errs().flush();
  std::fflush(stderr);
  // Restore orig to STDERR_FILENO so parent releases the pipe write end (EOF to sink)
  // while post-atexit runtime/sanitizer diagnostics still reach the original stderr.
  ::dup2(orig, STDERR_FILENO);
  ::close(orig);

  int st = 0;
  while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {
  }
}

} // namespace detail

inline void installSanitizedStderr() {
  if (detail::sinkPid() > 0)
    return;
  int orig = ::fcntl(STDERR_FILENO, F_DUPFD_CLOEXEC, 3);
  if (orig < 0)
    return;
  int pfd[2] = {-1, -1};
#if defined(__linux__) && defined(O_CLOEXEC)
  if (::pipe2(pfd, O_CLOEXEC) < 0) {
    ::close(orig);
    return;
  }
#else
  if (::pipe(pfd) < 0) {
    ::close(orig);
    return;
  }
  ::fcntl(pfd[0], F_SETFD, FD_CLOEXEC);
  ::fcntl(pfd[1], F_SETFD, FD_CLOEXEC);
#endif
  pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pfd[0]);
    ::close(pfd[1]);
    ::close(orig);
    return;
  }
  if (pid == 0) {
    ::signal(SIGINT, SIG_IGN);
    ::signal(SIGTERM, SIG_IGN);
    ::signal(SIGQUIT, SIG_IGN);
    ::signal(SIGABRT, SIG_IGN);
    ::signal(SIGPIPE, SIG_IGN);
    ::close(pfd[1]);
    ::close(STDIN_FILENO);
    ::close(STDOUT_FILENO);
    detail::sanitizeStreamToFd(pfd[0], orig);
    ::close(pfd[0]);
    ::close(orig);
    ::_exit(0);
  }
  ::close(pfd[0]);
  if (::dup2(pfd[1], STDERR_FILENO) < 0) {
    ::close(pfd[1]);
    ::close(orig);
    int st = 0;
    while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    return;
  }
  ::close(pfd[1]);
  detail::origStderrFd() = orig;
  detail::sinkPid() = pid;
  std::atexit(detail::flushSanitizedStderr);
}

// A program too large for the host's memory is refused, not reported as a defect of the tool: LLVM's handler for a
// failed allocation would abort. The message needs no allocation.
inline void installHostMemoryRefusal() {
  llvm::install_bad_alloc_error_handler(
      [](void *, const char *, bool) {
        static const char message[] =
            "error: out of host memory: this program is too large to compile here, because tspc gives every vector "
            "operation its own instructions; compile it with more memory or split it into smaller programs\n";
        (void)!::write(STDERR_FILENO, message, sizeof message - 1);
        detail::flushSanitizedStderr();
        ::_exit(1);
      },
      nullptr);
}

} // namespace tspc

#undef TSPC_NO_SANITIZE_ATTR

#endif
