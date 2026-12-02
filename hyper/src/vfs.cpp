#include "gt/hyper.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>

namespace gt::hyper {

Vfs::Vfs() {
  Entry root;
  root.is_dir = true;
  root.ino = next_ino_++;
  files_["/"] = root;
}

std::string Vfs::normalize(const std::string& path) {
  std::vector<std::string> parts;
  std::string cur;
  const auto flush = [&]() {
    if (cur.empty()) return;
    if (cur == "..") {
      if (!parts.empty()) parts.pop_back();
    } else if (cur != ".") {
      parts.push_back(cur);
    }
    cur.clear();
  };
  for (char c : path) {
    if (c == '/' || c == '\\')
      flush();
    else
      cur.push_back(c);
  }
  flush();
  std::string out;
  for (const std::string& p : parts) {
    out += '/';
    out += p;
  }
  return out.empty() ? "/" : out;
}

std::string Vfs::parent_of(const std::string& path) {
  const std::string p = normalize(path);
  if (p == "/") return "/";
  const std::size_t slash = p.find_last_of('/');
  if (slash == 0 || slash == std::string::npos) return "/";
  return p.substr(0, slash);
}

std::string Vfs::base_of(const std::string& path) {
  const std::string p = normalize(path);
  if (p == "/") return "/";
  const std::size_t slash = p.find_last_of('/');
  return slash == std::string::npos ? p : p.substr(slash + 1);
}

Vfs::Entry* Vfs::find(const std::string& path) {
  auto it = files_.find(normalize(path));
  return it == files_.end() ? nullptr : &it->second;
}

const Vfs::Entry* Vfs::find(const std::string& path) const {
  auto it = files_.find(normalize(path));
  return it == files_.end() ? nullptr : &it->second;
}

bool Vfs::parent_is_dir(const std::string& path) const {
  const Entry* p = find(parent_of(path));
  return p && p->is_dir;
}

bool Vfs::exists(const std::string& path) const { return find(path) != nullptr; }

bool Vfs::mkdir(const std::string& path) {
  const std::string p = normalize(path);
  if (p == "/" || find(p)) return false;
  if (!parent_is_dir(p)) return false;
  Entry e;
  e.is_dir = true;
  e.ino = next_ino_++;
  files_[p] = e;
  return true;
}

bool Vfs::create(const std::string& path) {
  const std::string p = normalize(path);
  if (find(p)) return false;
  if (!parent_is_dir(p)) return false;
  Entry e;
  e.is_dir = false;
  e.ino = next_ino_++;
  files_[p] = e;
  return true;
}

bool Vfs::write_file(const std::string& path, const std::string& data) {
  const std::string p = normalize(path);
  Entry* e = find(p);
  if (!e) {
    if (!create(p)) return false;
    e = find(p);
  }
  if (!e || e->is_dir) return false;
  e->data = data;
  return true;
}

bool Vfs::read_file(const std::string& path, std::string& out) const {
  const Entry* e = find(path);
  if (!e || e->is_dir) return false;
  out = e->data;
  return true;
}

bool Vfs::stat(const std::string& path, FileStat& out) const {
  const Entry* e = find(path);
  if (!e) return false;
  out.ino = e->ino;
  out.is_dir = e->is_dir;
  out.size = e->is_dir ? 0 : e->data.size();
  return true;
}

bool Vfs::unlink(const std::string& path) {
  const std::string p = normalize(path);
  if (p == "/") return false;
  auto it = files_.find(p);
  if (it == files_.end() || it->second.is_dir) return false;
  files_.erase(it);
  return true;
}

int Vfs::open(const std::string& path, int flags) {
  const std::string p = normalize(path);
  Entry* e = find(p);
  if (!e && host_enabled()) {
    // Try host filesystem passthrough (read-only overlay).
    std::ifstream f(host_root_ + p, std::ios::binary);
    if (f) {
      std::string data((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
      Entry ne;
      ne.is_dir = false;
      ne.ino = next_ino_++;
      ne.data = data;
      files_[p] = ne;
      e = find(p);
    }
  }
  if (!e) {
    if (!(flags & kO_Creat)) return -1;
    if (!create(p)) return -1;
    e = find(p);
  }
  if (!e || e->is_dir) return -1;
  if (flags & kO_Trunc) e->data.clear();

  for (int fd = 3; fd < kMaxFds; ++fd) {
    if (!fds_[(std::size_t)fd].used) {
      OpenFile& f = fds_[(std::size_t)fd];
      f.used = true;
      f.path = p;
      f.flags = flags;
      f.pos = (flags & kO_Append) ? e->data.size() : 0;
      return fd;
    }
  }
  return -1;
}

i64 Vfs::read(int fd, void* dst, std::size_t n) {
  if (fd == 0) return 0;  // stdin: EOF
  if (fd < 3 || fd >= kMaxFds) return -1;
  OpenFile& f = fds_[(std::size_t)fd];
  if (!f.used) return -1;
  Entry* e = find(f.path);
  if (!e || e->is_dir) return -1;
  if ((f.flags & 3) == kO_WrOnly) return -1;
  const std::size_t avail = f.pos < e->data.size() ? e->data.size() - f.pos : 0;
  const std::size_t take = std::min(n, avail);
  if (take) std::memcpy(dst, e->data.data() + f.pos, take);
  f.pos += take;
  return (i64)take;
}

i64 Vfs::write(int fd, const void* src, std::size_t n) {
  if (fd == 1 || fd == 2) {
    console_.append(static_cast<const char*>(src), n);
    return (i64)n;
  }
  if (fd < 3 || fd >= kMaxFds) return -1;
  OpenFile& f = fds_[(std::size_t)fd];
  if (!f.used) return -1;
  Entry* e = find(f.path);
  if (!e || e->is_dir) return -1;
  if ((f.flags & 3) == kO_RdOnly) return -1;
  if (f.flags & kO_Append) f.pos = e->data.size();
  if (f.pos + n > e->data.size()) e->data.resize(f.pos + n);
  std::memcpy(e->data.data() + f.pos, src, n);
  f.pos += n;
  return (i64)n;
}

i64 Vfs::seek(int fd, i64 offset, int whence) {
  if (fd < 3 || fd >= kMaxFds) return -1;
  OpenFile& f = fds_[(std::size_t)fd];
  if (!f.used) return -1;
  const Entry* e = find(f.path);
  if (!e) return -1;
  i64 base = 0;
  if (whence == 1) base = (i64)f.pos;
  else if (whence == 2) base = (i64)e->data.size();
  else if (whence != 0) return -1;
  const i64 next = base + offset;
  if (next < 0) return -1;
  f.pos = (std::size_t)next;
  return next;
}

bool Vfs::close(int fd) {
  if (fd < 3 || fd >= kMaxFds) return false;
  OpenFile& f = fds_[(std::size_t)fd];
  if (!f.used) return false;
  f.used = false;
  f.path.clear();
  f.pos = 0;
  f.flags = 0;
  return true;
}

}  // namespace gt::hyper
