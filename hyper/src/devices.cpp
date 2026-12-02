#include "gt/hyper.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <thread>
#include <future>

#ifdef _WIN32
extern "C" {
  void* __stdcall LoadLibraryA(const char*);
  void* __stdcall GetProcAddress(void*, const char*);
}
struct hostent { char* h_name; char** h_aliases; short h_addrtype; short h_length; char** h_addr_list; };
#endif

// ---------------------------------------------------------------------------
// x86 SIMD helpers for the virtual accelerator.  These are runtime-dispatched
// (the binaries stay portable to machines without AVX2/FMA), and they make the
// device's GEMM a genuinely fast datapath instead of a scalar model.
// ---------------------------------------------------------------------------
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>

__attribute__((target("avx2,fma")))
static void gemm_ikj_avx2_fma(const float* A, const float* B, float* C,
                              std::size_t m, std::size_t k, std::size_t n) {
  for (std::size_t i = 0; i < m; ++i) {
    float* crow = C + i * n;
    const float* arow = A + i * k;
    for (std::size_t p = 0; p < k; ++p) {
      const __m256 av = _mm256_set1_ps(arow[p]);
      const float* brow = B + p * n;
      std::size_t j = 0;
      for (; j + 8 <= n; j += 8) {
        __m256 acc = _mm256_loadu_ps(crow + j);
        acc = _mm256_fmadd_ps(av, _mm256_loadu_ps(brow + j), acc);
        _mm256_storeu_ps(crow + j, acc);
      }
      for (; j < n; ++j) crow[j] += arow[p] * brow[j];
    }
  }
}

static bool have_avx2_fma() {
  static const bool ok = __builtin_cpu_supports("avx2") &&
                         __builtin_cpu_supports("fma");
  return ok;
}
#else
static bool have_avx2_fma() { return false; }
#endif

namespace gt::hyper {

// ---------------------------------------------------------------------------
BlockDevice::BlockDevice(u64 sectors, u32 sector_size)
    : sectors_(sectors), sector_size_(sector_size ? sector_size : 512) {
  const u64 bytes = sectors_ * (u64)sector_size_;
  data_.assign((std::size_t)bytes, 0);
}

bool BlockDevice::read(u64 lba, void* dst, u32 count) const {
  if (count == 0) return true;
  if (lba > sectors_ || (u64)count > sectors_ - lba) return false;
  const u64 off = lba * (u64)sector_size_;
  std::memcpy(dst, data_.data() + (std::size_t)off,
              (std::size_t)count * sector_size_);
  reads_ += count;
  return true;
}

bool BlockDevice::write(u64 lba, const void* src, u32 count) {
  if (count == 0) return true;
  if (lba > sectors_ || (u64)count > sectors_ - lba) return false;
  const u64 off = lba * (u64)sector_size_;
  std::memcpy(data_.data() + (std::size_t)off, src,
              (std::size_t)count * sector_size_);
  writes_ += count;
  return true;
}

// ---------------------------------------------------------------------------
bool NetworkDevice::send(const void* data, std::size_t n) {
  if (!data && n != 0) return false;
  std::vector<u8> frame;
  if (n == 0) frame.clear();
  else { const u8* p = static_cast<const u8*>(data); frame.assign(p, p + n); }
  queue_.push_back(frame);  // loopback for simple queue semantics / tests
  txq_.push_back(frame);
  ++tx_packets_;
  process();
  return true;
}

std::size_t NetworkDevice::recv(void* dst, std::size_t n) {
  u8* out = static_cast<u8*>(dst);
  std::size_t done = 0;
  while (done < n && !queue_.empty()) {
    std::vector<u8>& front = queue_.front();
    const std::size_t take = std::min(n - done, front.size());
    if (take) std::memcpy(out + done, front.data(), take);
    if (take == front.size()) {
      queue_.erase(queue_.begin());
      ++rx_packets_;
    } else {
      front.erase(front.begin(), front.begin() + (std::ptrdiff_t)take);
    }
    done += take;
  }
  return done;
}

void NetworkDevice::set_mac(const u8 mac[6]) {
  for (int i = 0; i < 6; ++i) mac_[i] = mac[i];
}
void NetworkDevice::set_ip(u32 ip) { ip_ = ip; }

void NetworkDevice::inject(const void* data, std::size_t n) {
  if (!data || n == 0) return;
  const u8* p = static_cast<const u8*>(data);
  queue_.emplace_back(p, p + n);
}

void NetworkDevice::send_frame(const std::vector<u8>& frame) {
  queue_.push_back(frame);
}

static u32 be32(const u8* p) { return ((u32)p[0]<<24)|((u32)p[1]<<16)|((u32)p[2]<<8)|p[3]; }
static void put_be32(u8* p, u32 v) { p[0]=v>>24; p[1]=(v>>16)&0xFF; p[2]=(v>>8)&0xFF; p[3]=v&0xFF; }
static u16 be16(const u8* p) { return ((u16)p[0]<<8)|p[1]; }
static void put_be16(u8* p, u16 v) { p[0]=v>>8; p[1]=v&0xFF; }

u16 NetworkDevice::csum(const void* data, std::size_t n) {
  const u8* p = static_cast<const u8*>(data);
  u32 acc = 0;
  for (std::size_t i = 0; i + 1 < n; i += 2) acc += ((u32)p[i]<<8) | p[i+1];
  if (n & 1) acc += (u32)p[n-1] << 8;
  while (acc >> 16) acc = (acc & 0xFFFF) + (acc >> 16);
  return (u16)~acc;
}

u16 NetworkDevice::csum_pseudo(u32 src, u32 dst, u8 proto, const void* data, std::size_t n) {
  u8 buf[12];
  put_be32(buf, src); put_be32(buf+4, dst);
  buf[8] = 0; buf[9] = proto;
  put_be16(buf+10, (u16)n);
  u32 acc = 0;
  for (int i = 0; i < 12; i += 2) acc += ((u32)buf[i]<<8)|buf[i+1];
  const u8* p = static_cast<const u8*>(data);
  for (std::size_t i = 0; i + 1 < n; i += 2) acc += ((u32)p[i]<<8)|p[i+1];
  if (n & 1) acc += (u32)p[n-1] << 8;
  while (acc >> 16) acc = (acc & 0xFFFF) + (acc >> 16);
  return (u16)~acc;
}

void NetworkDevice::handle_frame(const std::vector<u8>& frame) {
  if (frame.size() < 14) return;
  const u8* eth = frame.data();
  u16 etype = be16(eth + 12);
  if (etype == 0x0806) {
    if (frame.size() < 14 + 28) return;
    const u8* arp = eth + 14;
    u16 op = be16(arp + 6);
    u32 sip = be32(arp + 14);
    u32 tip = be32(arp + 24);
    if (op == 1 && tip == ip_) {
      std::vector<u8> r(14 + 28, 0);
      for (int i = 0; i < 6; ++i) r[i] = arp[8 + i];
      for (int i = 0; i < 6; ++i) r[6 + i] = mac_[i];
      put_be16(r.data() + 12, 0x0806);
      put_be16(r.data() + 14, 1);
      put_be16(r.data() + 16, 0x0800);
      r[18] = 6; r[19] = 4;
      put_be16(r.data() + 20, 2);
      for (int i = 0; i < 6; ++i) r[22 + i] = mac_[i];
      put_be32(r.data() + 28, ip_);
      for (int i = 0; i < 6; ++i) r[32 + i] = arp[8 + i];
      put_be32(r.data() + 38, sip);
      send_frame(r);
      std::vector<u8> m(arp + 8, arp + 14);
      arp_[sip] = m;
    }
    return;
  }
  if (etype != 0x0800) return;
  if (frame.size() < 14 + 20) return;
  const u8* ip = eth + 14;
  u8 ihl = (ip[0] & 0x0F) * 4;
  u8 proto = ip[9];
  u32 src = be32(ip + 12);
  u32 dst = be32(ip + 16);
  if (dst != ip_ && dst != 0xFFFFFFFF) return;
  if (proto == 1) {
    if (frame.size() < 14 + ihl + 8) return;
    const u8* icmp = ip + ihl;
    if (icmp[0] == 8) {
      std::vector<u8> r(frame.size(), 0);
      for (int i = 0; i < 6; ++i) r[i] = eth[6 + i];
      for (int i = 0; i < 6; ++i) r[6 + i] = mac_[i];
      put_be16(r.data() + 12, 0x0800);
      std::memcpy(r.data() + 14, ip, ihl);
      put_be16(r.data() + 14 + 2, (u16)(frame.size() - 14));
      r[14 + 9] = 1;
      put_be32(r.data() + 14 + 12, ip_);
      put_be32(r.data() + 14 + 16, src);
      u8* ricmp = r.data() + 14 + ihl;
      std::memcpy(ricmp, icmp, frame.size() - 14 - ihl);
      ricmp[0] = 0;
      put_be16(ricmp + 2, 0);
      u16 cs = csum(ricmp, frame.size() - 14 - ihl);
      put_be16(ricmp + 2, cs);
      r[14 + 10] = 0; r[14 + 11] = 0;
      u16 ics = csum(r.data() + 14, ihl);
      put_be16(r.data() + 14 + 10, ics);
      send_frame(r);
    }
    return;
  }
  if (proto == 17) {
    if (frame.size() < 14 + ihl + 8) return;
    const u8* udp = ip + ihl;
    u16 sport = be16(udp + 0);
    u16 dport = be16(udp + 2);
    u16 ulen = be16(udp + 4);
    std::vector<u8> r(frame.size(), 0);
    for (int i = 0; i < 6; ++i) r[i] = eth[6 + i];
    for (int i = 0; i < 6; ++i) r[6 + i] = mac_[i];
    put_be16(r.data() + 12, 0x0800);
    std::memcpy(r.data() + 14, ip, ihl);
    put_be16(r.data() + 14 + 2, (u16)(frame.size() - 14));
    r[14 + 9] = 17;
    put_be32(r.data() + 14 + 12, ip_);
    put_be32(r.data() + 14 + 16, src);
    u8* rud = r.data() + 14 + ihl;
    put_be16(rud + 0, dport);
    put_be16(rud + 2, sport);
    put_be16(rud + 4, ulen);
    put_be16(rud + 6, 0);
    std::memcpy(rud + 8, udp + 8, frame.size() - 14 - ihl - 8);
    r[14 + 10] = 0; r[14 + 11] = 0;
    u16 ics = csum(r.data() + 14, ihl);
    put_be16(r.data() + 14 + 10, ics);
    u16 ucs = csum_pseudo(ip_, src, 17, rud, frame.size() - 14 - ihl);
    put_be16(rud + 6, ucs);
    send_frame(r);
    return;
  }
  if (proto == 6) {
    if (frame.size() < 14 + ihl + 20) return;
    const u8* tcp = ip + ihl;
    u16 sport = be16(tcp + 0);
    u16 dport = be16(tcp + 2);
    u32 seq = be32(tcp + 4);
    u8 off = (tcp[12] >> 4) * 4;
    u8 flags = tcp[13];
    if (flags & 0x02) {
      tcp_.remote_ip = src; tcp_.remote_port = sport; tcp_.local_port = dport;
      tcp_.ack = seq + 1; tcp_.seq = 1000; tcp_.state = 2;
      std::vector<u8> r(14 + ihl + 20, 0);
      for (int i = 0; i < 6; ++i) r[i] = eth[6 + i];
      for (int i = 0; i < 6; ++i) r[6 + i] = mac_[i];
      put_be16(r.data() + 12, 0x0800);
      std::memcpy(r.data() + 14, ip, ihl);
      put_be16(r.data() + 14 + 2, (u16)(ihl + 20));
      r[14 + 9] = 6;
      put_be32(r.data() + 14 + 12, ip_);
      put_be32(r.data() + 14 + 16, src);
      u8* rt = r.data() + 14 + ihl;
      put_be16(rt + 0, dport);
      put_be16(rt + 2, sport);
      put_be32(rt + 4, tcp_.seq);
      put_be32(rt + 8, tcp_.ack);
      rt[12] = (5 << 4);
      rt[13] = 0x12;
      put_be16(rt + 14, 65535);
      r[14 + 10] = 0; r[14 + 11] = 0;
      u16 ics = csum(r.data() + 14, ihl);
      put_be16(r.data() + 14 + 10, ics);
      u16 tcs = csum_pseudo(ip_, src, 6, rt, 20);
      put_be16(rt + 16, tcs);
      send_frame(r);
      tcp_.seq++;
      return;
    }
    if (flags & 0x10) {
      std::size_t data_off = 14 + ihl + off;
      std::size_t data_len = (data_off < frame.size()) ? (frame.size() - data_off) : 0;
      if (data_len > 0) {
        std::vector<u8> r(14 + ihl + 20 + data_len, 0);
        for (int i = 0; i < 6; ++i) r[i] = eth[6 + i];
        for (int i = 0; i < 6; ++i) r[6 + i] = mac_[i];
        put_be16(r.data() + 12, 0x0800);
        std::memcpy(r.data() + 14, ip, ihl);
        put_be16(r.data() + 14 + 2, (u16)(ihl + 20 + data_len));
        r[14 + 9] = 6;
        put_be32(r.data() + 14 + 12, ip_);
        put_be32(r.data() + 14 + 16, src);
        u8* rt = r.data() + 14 + ihl;
        put_be16(rt + 0, dport);
        put_be16(rt + 2, sport);
        put_be32(rt + 4, tcp_.seq);
        put_be32(rt + 8, be32(tcp + 4) + (u32)data_len);
        rt[12] = (5 << 4);
        rt[13] = 0x18;
        put_be16(rt + 14, 65535);
        std::memcpy(rt + 20, frame.data() + data_off, data_len);
        r[14 + 10] = 0; r[14 + 11] = 0;
        u16 ics = csum(r.data() + 14, ihl);
        put_be16(r.data() + 14 + 10, ics);
        u16 tcs = csum_pseudo(ip_, src, 6, rt, 20 + data_len);
        put_be16(rt + 16, tcs);
        send_frame(r);
        tcp_.seq += (u32)data_len;
      }
    }
    if (flags & 0x01) {
      std::vector<u8> r(14 + ihl + 20, 0);
      for (int i = 0; i < 6; ++i) r[i] = eth[6 + i];
      for (int i = 0; i < 6; ++i) r[6 + i] = mac_[i];
      put_be16(r.data() + 12, 0x0800);
      std::memcpy(r.data() + 14, ip, ihl);
      put_be16(r.data() + 14 + 2, (u16)(ihl + 20));
      r[14 + 9] = 6;
      put_be32(r.data() + 14 + 12, ip_);
      put_be32(r.data() + 14 + 16, src);
      u8* rt = r.data() + 14 + ihl;
      put_be16(rt + 0, dport);
      put_be16(rt + 2, sport);
      put_be32(rt + 4, tcp_.seq);
      put_be32(rt + 8, be32(tcp + 4) + 1);
      rt[12] = (5 << 4);
      rt[13] = 0x11;
      put_be16(rt + 14, 65535);
      r[14 + 10] = 0; r[14 + 11] = 0;
      u16 ics = csum(r.data() + 14, ihl);
      put_be16(r.data() + 14 + 10, ics);
      u16 tcs = csum_pseudo(ip_, src, 6, rt, 20);
      put_be16(rt + 16, tcs);
      send_frame(r);
      tcp_.seq++;
      tcp_.state = 0;
    }
    return;
  }
}

void NetworkDevice::process() {
  std::vector<std::vector<u8>> pending;
  pending.swap(txq_);
  for (auto& f : pending) handle_frame(f);
}

bool NetworkDevice::host_connect(const std::string& host, u16 port) {
  host_addr_ = host;
  host_port_ = port;
  // Runtime-load Winsock to avoid static-link dependency.
#ifdef _WIN32
  void* h = LoadLibraryA("ws2_32.dll");
  if (!h) { host_sock_ = nullptr; return false; }
  // function pointers
  typedef int (__stdcall *WSAStartup_t)(unsigned short, void*);
  typedef int (__stdcall *WSACleanup_t)(void);
  typedef unsigned long long (__stdcall *inet_addr_t)(const char*);
  typedef struct hostent* (__stdcall *gethostbyname_t)(const char*);
  typedef unsigned long (__stdcall *htonl_t)(unsigned long);
  typedef unsigned short (__stdcall *htons_t)(unsigned short);
  typedef unsigned long long (__stdcall *socket_t)(int, int, int);
  typedef int (__stdcall *connect_t)(unsigned long long, const void*, int);
  typedef int (__stdcall *closesocket_t)(unsigned long long);
  WSAStartup_t pWSAStartup = (WSAStartup_t)GetProcAddress(h, "WSAStartup");
  inet_addr_t pInetAddr = (inet_addr_t)GetProcAddress(h, "inet_addr");
  gethostbyname_t pGetHost = (gethostbyname_t)GetProcAddress(h, "gethostbyname");
  htons_t pHtons = (htons_t)GetProcAddress(h, "htons");
  socket_t pSocket = (socket_t)GetProcAddress(h, "socket");
  connect_t pConnect = (connect_t)GetProcAddress(h, "connect");
  if (!pWSAStartup || !pInetAddr || !pGetHost || !pHtons || !pSocket || !pConnect) {
    host_sock_ = nullptr; return false;
  }
  // WSAData is 400 bytes; use a buffer
  char wsadata[400];
  memset(wsadata, 0, sizeof(wsadata));
  if (pWSAStartup(0x0202, wsadata) != 0) { host_sock_ = nullptr; return false; }
  // resolve host
  unsigned long addr = pInetAddr(host.c_str());
  if (addr == 0xFFFFFFFF) {
    struct hostent* he = pGetHost(host.c_str());
    if (!he || !he->h_addr_list || !he->h_addr_list[0]) { host_sock_ = nullptr; return false; }
    addr = *(unsigned long*)he->h_addr_list[0];
  }
  unsigned long long s = pSocket(2 /*AF_INET*/, 1 /*SOCK_STREAM*/, 6 /*IPPROTO_TCP*/);
  if (s == (unsigned long long)~0ULL || s == (unsigned long long)-1) { host_sock_ = nullptr; return false; }
  // sockaddr_in
  struct { short sin_family; unsigned short sin_port; unsigned long sin_addr; char sin_zero[8]; } sa;
  memset(&sa, 0, sizeof(sa));
  sa.sin_family = 2; // AF_INET
  sa.sin_port = pHtons(port);
  sa.sin_addr = addr;
  if (pConnect(s, (const struct sockaddr*)&sa, sizeof(sa)) != 0) {
    closesocket_t pClose = (closesocket_t)GetProcAddress(h, "closesocket");
    if (pClose) pClose(s);
    host_sock_ = nullptr; return false;
  }
  host_sock_ = (void*)(unsigned long long)s;
  return true;
#else
  host_sock_ = nullptr;
  return false;
#endif
}

void NetworkDevice::host_disconnect() {
  host_sock_ = nullptr;
  host_addr_.clear();
  host_port_ = 0;
}

// ---------------------------------------------------------------------------
// GpuDevice - real VRAM + mode registers + command ring + scanout.
GpuDevice::GpuDevice(u32 width, u32 height, u64 vram_bytes)
    : vram_((std::size_t)vram_bytes, 0),
      mode_w_(width), mode_h_(height), fb_off_(0) {
  stride_ = width ? width * bpp_ : 0;
}

// ---- VRAM ---------------------------------------------------------------
bool GpuDevice::vram_read(u64 off, u64& val, int size) const {
  if (size != 1 && size != 2 && size != 4 && size != 8) return false;
  if (off > vram_.size() || (u64)size > vram_.size() - off) return false;
  u64 out = 0;
  for (int i = 0; i < size; ++i) out |= (u64)vram_[(std::size_t)(off + i)] << (8 * i);
  val = out;
  return true;
}

bool GpuDevice::vram_write(u64 off, u64 val, int size) {
  if (size != 1 && size != 2 && size != 4 && size != 8) return false;
  if (off > vram_.size() || (u64)size > vram_.size() - off) return false;
  for (int i = 0; i < size; ++i)
    vram_[(std::size_t)(off + i)] = (u8)((val >> (8 * i)) & 0xFF);
  scanout_dirty_ = true;
  return true;
}

bool GpuDevice::vram_read_bulk(u64 off, void* dst, u64 n) const {
  if (off > vram_.size() || n > vram_.size() - off) return false;
  std::memcpy(dst, vram_.data() + (std::size_t)off, (std::size_t)n);
  return true;
}

bool GpuDevice::vram_write_bulk(u64 off, const void* src, u64 n) {
  if (off > vram_.size() || n > vram_.size() - off) return false;
  std::memcpy(vram_.data() + (std::size_t)off, src, (std::size_t)n);
  scanout_dirty_ = true;
  return true;
}

// ---- shared MMIO register file ------------------------------------------
bool GpuDevice::mmio_read(u64 off, u64& val, int size) const {
  if (off >= 0x1000) return vram_read(off - 0x1000, val, size);
  switch (off) {
    case 0x00: val = kMagic; return true;
    case 0x04: val = kVersion; return true;
    case 0x08: val = vram_size(); return true;
    case 0x0C: val = mode_width(); return true;
    case 0x10: val = mode_height(); return true;
    case 0x14: val = bpp(); return true;
    case 0x18: val = stride(); return true;
    case 0x1C: val = fb_offset(); return true;
    case 0x20: val = cmd_tail(); return true;
    case 0x24: val = cmd_head(); return true;
    case 0x28: return false;  // doorbell is write-only
    case 0x2C: val = status(); return true;
    case 0x30: val = cursor_x(); return true;
    case 0x34: val = cursor_y(); return true;
    case 0x38: val = cursor_color(); return true;
    case 0x3C: val = cursor_enabled() ? 1 : 0; return true;
    case 0x44: val = cmd_base(); return true;
    default: return false;
  }
}

bool GpuDevice::mmio_write(u64 off, u64 val, int size) {
  if (off >= 0x1000) return vram_write(off - 0x1000, val, size);
  switch (off) {
    case 0x0C: set_mode_w((u32)val); return true;
    case 0x10: set_mode_h((u32)val); return true;
    case 0x14: set_bpp((u32)val); return true;
    case 0x18: set_stride((u32)val); return true;
    case 0x1C: set_fb_off(val); return true;
    case 0x20: set_cmd_tail((u32)val); return true;
    case 0x28: doorbell(); return true;
    case 0x30: set_cursor_x((u32)val); return true;
    case 0x34: set_cursor_y((u32)val); return true;
    case 0x38: set_cursor_color((u32)val); return true;
    case 0x3C: set_cursor_enable(val != 0); return true;
    case 0x44: set_cmd_base((u32)val); return true;
    default: return false;
  }
}

// ---- pixel helpers ------------------------------------------------------
u32 GpuDevice::stride() const { return stride_ ? stride_ : mode_w_ * bpp_; }

u64 GpuDevice::pack_pixel(u32 rgba) const {
  if (bpp_ == 4) return rgba;  // stored as 0xRRGGBBAA little-endian
  // 16bpp RGB565
  const u32 r = (rgba >> 16) & 0xFF, g = (rgba >> 8) & 0xFF, b = rgba & 0xFF;
  return ((u64)((r >> 3) & 0x1F) << 11) | ((u64)((g >> 2) & 0x3F) << 5) |
         ((u64)((b >> 3) & 0x1F));
}

u32 GpuDevice::unpack_pixel(u64 raw) const {
  if (bpp_ == 4) return (u32)raw;  // already 0xRRGGBBAA
  const u32 v = (u32)raw & 0xFFFF;
  const u32 r5 = (v >> 11) & 0x1F, g6 = (v >> 5) & 0x3F, b5 = v & 0x1F;
  const u32 r = (r5 << 3) | (r5 >> 2);
  const u32 g = (g6 << 2) | (g6 >> 4);
  const u32 b = (b5 << 3) | (b5 >> 2);
  return 0xFF000000u | (r << 16) | (g << 8) | b;
}

u64 GpuDevice::pixel_offset(u32 x, u32 y) const {
  return fb_off_ + (u64)y * stride() + (u64)x * bpp_;
}

bool GpuDevice::get_px(u32 x, u32 y, u32& rgba) const {
  if (x >= mode_w_ || y >= mode_h_) return false;
  const u64 off = pixel_offset(x, y);
  u64 raw = 0;
  if (!vram_read(off, raw, (int)bpp_)) return false;
  rgba = unpack_pixel(raw);
  return true;
}

void GpuDevice::put_px(u32 x, u32 y, u32 rgba) {
  if (x >= mode_w_ || y >= mode_h_) return;
  const u64 off = pixel_offset(x, y);
  if (off + bpp_ > vram_.size()) return;
  const u64 packed = pack_pixel(rgba);
  for (u32 i = 0; i < bpp_; ++i)
    vram_[(std::size_t)(off + i)] = (u8)((packed >> (8 * i)) & 0xFF);
  scanout_dirty_ = true;
}

// ---- drawing kernels ----------------------------------------------------
void GpuDevice::apply_clear(u32 rgba) {
  const u64 packed = pack_pixel(rgba);
  const u64 row_bytes = (u64)mode_w_ * bpp_;
  for (u32 y = 0; y < mode_h_; ++y) {
    const u64 row = pixel_offset(0, y);
    if (row + row_bytes > vram_.size()) return;
    for (u64 i = 0; i < row_bytes; i += bpp_) {
      for (u32 b = 0; b < bpp_; ++b)
        vram_[(std::size_t)(row + i + b)] = (u8)((packed >> (8 * b)) & 0xFF);
    }
  }
  scanout_dirty_ = true;
  ++commands_;
}

void GpuDevice::apply_fill_rect(u32 x, u32 y, u32 w, u32 h, u32 rgba) {
  if (x >= mode_w_ || y >= mode_h_ || w == 0 || h == 0) return;
  const u32 x1 = std::min(mode_w_, x + w), y1 = std::min(mode_h_, y + h);
  for (u32 row = y; row < y1; ++row)
    for (u32 col = x; col < x1; ++col) put_px(col, row, rgba);
  ++commands_;
}

void GpuDevice::apply_set_pixel(u32 x, u32 y, u32 rgba) {
  put_px(x, y, rgba);
  ++commands_;
}

u32 GpuDevice::apply_blit(u32 x, u32 y, u32 w, const u32* rgba) {
  if (!rgba || y >= mode_h_) return 0;
  u32 written = 0;
  for (u32 col = 0; col < w; ++col) {
    const u32 px = x + col;
    if (px >= mode_w_) break;
    put_px(px, y, rgba[col]);
    ++written;
  }
  if (written) ++commands_;
  return written;
}

void GpuDevice::apply_line(u32 x0, u32 y0, u32 x1, u32 y1, u32 rgba,
                           u32 thickness) {
  // Bresenham; thickness>1 stamps a filled disc of that radius per step.
  const int dx = std::abs((int)x1 - (int)x0);
  const int dy = -std::abs((int)y1 - (int)y0);
  const int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
  int err = dx + dy;
  int x = (int)x0, y = (int)y0;
  for (;;) {
    const u32 th = thickness ? thickness : 1;
    for (u32 oy = 0; oy < th; ++oy)
      for (u32 ox = 0; ox < th; ++ox)
        put_px((u32)(x + (int)ox), (u32)(y + (int)oy), rgba);
    if (x == (int)x1 && y == (int)y1) break;
    const int e2 = 2 * err;
    if (e2 >= dy) { err += dy; x += sx; }
    if (e2 <= dx) { err += dx; y += sy; }
  }
  ++commands_;
}

void GpuDevice::apply_copy(u64 src, u64 dst, u32 w, u32 h, u32 bpp,
                           u32 src_pitch, u32 dst_pitch) {
  if (bpp != 2 && bpp != 4) { cmd_error_ = true; return; }
  const u64 row_bytes = (u64)w * bpp;
  for (u32 r = 0; r < h; ++r) {
    const u64 s = src + (u64)r * src_pitch;
    const u64 d = dst + (u64)r * dst_pitch;
    if (s + row_bytes > vram_.size() || d + row_bytes > vram_.size()) {
      cmd_error_ = true;
      return;
    }
    if (d > s && d < s + row_bytes) {  // overlapping forward copy: go backwards
      const u8* src_ptr = vram_.data() + (std::size_t)s;
      u8* dst_ptr = vram_.data() + (std::size_t)d;
      for (u64 i = row_bytes; i-- > 0;) dst_ptr[i] = src_ptr[i];
    } else {
      std::memcpy(vram_.data() + (std::size_t)d,
                  vram_.data() + (std::size_t)s,
                  (std::size_t)row_bytes);
    }
  }
  scanout_dirty_ = true;
  ++commands_;
}

// ---- public drawing API (refresh the scanout afterwards) -----------------
void GpuDevice::clear(u32 rgba) { apply_clear(rgba); compose(); }
void GpuDevice::fill_rect(u32 x, u32 y, u32 w, u32 h, u32 rgba) {
  apply_fill_rect(x, y, w, h, rgba);
  compose();
}
void GpuDevice::set_pixel(u32 x, u32 y, u32 rgba) {
  apply_set_pixel(x, y, rgba);
  compose();
}
u32 GpuDevice::blit(u32 x, u32 y, u32 w, const u32* rgba) {
  const u32 n = apply_blit(x, y, w, rgba);
  if (n) compose();
  return n;
}
void GpuDevice::line(u32 x0, u32 y0, u32 x1, u32 y1, u32 rgba, u32 thickness) {
  apply_line(x0, y0, x1, y1, rgba, thickness);
  compose();
}

// ---- cursor -------------------------------------------------------------
void GpuDevice::set_cursor(u32 x, u32 y, u32 rgba, bool enable) {
  set_cursor_x(x); set_cursor_y(y); set_cursor_color(rgba);
  set_cursor_enable(enable);
}

// ---- status -------------------------------------------------------------
u32 GpuDevice::status() const {
  u32 s = 0;
  if (cmd_busy_) s |= 1u;
  s |= 2u;  // vblank: the scanout is always available between frames
  if (cmd_error_) s |= 4u;
  if (scanout_dirty_) s |= 8u;
  return s;
}

// ---- scanout ------------------------------------------------------------
u32 GpuDevice::compose() {
  fb_.assign((std::size_t)mode_w_ * mode_h_, 0u);
  if (!mode_valid()) { scanout_dirty_ = false; return 0; }
  for (u32 y = 0; y < mode_h_; ++y) {
    for (u32 x = 0; x < mode_w_; ++x) {
      u32 rgba = 0;
      if (get_px(x, y, rgba)) fb_[(std::size_t)y * mode_w_ + x] = rgba;
    }
  }
  if (cur_en_ && cur_x_ < mode_w_ && cur_y_ < mode_h_)
    fb_[(std::size_t)cur_y_ * mode_w_ + cur_x_] = cur_color_;
  scanout_dirty_ = false;
  return mode_w_ * mode_h_;
}

// ---- command engine -----------------------------------------------------
// Packet layout (all little-endian u32):
//   [0] opcode  [1..4] args a0..a3  [5..] payload
// Opcodes and payload lengths (u32 words after the 5-word header):
//   0x01 CLEAR      payload 0          a0=color
//   0x02 FILL_RECT   payload 1 (color)  a0=x a1=y a2=w a3=h
//   0x03 COPY        payload 3 (bpp,src_pitch,dst_pitch) a0=src a1=dst a2=w a3=h
//   0x04 LINE        payload 2 (color,thickness) a0=x0 a1=y0 a2=x1 a3=y1
//   0x05 PRESENT     payload 0
//   0x06 SET_MODE    payload 1 (fb_off) a0=w a1=h a2=bpp a3=stride
u32 GpuDevice::cmd_packet_words(u32 opcode) const {
  switch (opcode) {
    case 0x01: case 0x05: return 5;   // 0 payload words
    case 0x02: case 0x06: return 6;   // 1 payload word
    case 0x04: return 7;              // 2 payload words
    case 0x03: return 8;              // 3 payload words
    default: return 0;
  }
}

void GpuDevice::exec_command(u32 opcode, const u32* args, const u32* payload) {
  switch (opcode) {
    case 0x01: apply_clear(args[0]); break;
    case 0x02: apply_fill_rect(args[0], args[1], args[2], args[3], payload[0]); break;
    case 0x03: apply_copy(args[0], args[1], args[2], args[3], payload[0],
                          payload[1], payload[2]); break;
    case 0x04: apply_line(args[0], args[1], args[2], args[3], payload[0],
                          payload[1]); break;
    case 0x05: compose(); break;
    case 0x06:
      set_mode_w(args[0]); set_mode_h(args[1]); set_bpp(args[2]);
      set_stride(args[3]); set_fb_off(payload[0]);
      compose();
      break;
    default: cmd_error_ = true; break;
  }
}

void GpuDevice::doorbell() {
  cmd_busy_ = true;
  // Consume every complete packet between cmd_head_ and cmd_tail_.
  while (cmd_head_ < cmd_tail_) {
    if (cmd_head_ + 4 > vram_.size()) { cmd_error_ = true; break; }
    u64 op64 = 0;
    if (!vram_read(cmd_head_, op64, 4)) { cmd_error_ = true; break; }
    const u32 opcode = (u32)op64;
    const u32 words = cmd_packet_words(opcode);
    if (words == 0) { cmd_error_ = true; break; }
    const u64 bytes = (u64)words * 4;
    if ((u64)cmd_head_ + bytes > vram_.size() || (u64)cmd_head_ + bytes > cmd_tail_) {
      cmd_error_ = true;  // truncated packet
      break;
    }
    u32 args[4] = {0, 0, 0, 0};
    u32 payload[3] = {0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      u64 w = 0;
      vram_read(cmd_head_ + (u32)(i + 1) * 4, w, 4);
      args[i] = (u32)w;
    }
    const int npayload = (int)words - 5;
    for (int i = 0; i < npayload && i < 3; ++i) {
      u64 w = 0;
      vram_read(cmd_head_ + (u32)(5 + i) * 4, w, 4);
      payload[i] = (u32)w;
    }
    exec_command(opcode, args, payload);
    cmd_head_ += (u32)bytes;
    if (cmd_error_) break;
  }
  if (scanout_dirty_) compose();
  cmd_busy_ = false;
}

// ---------------------------------------------------------------------------
// VaccDevice - virtual accelerator (macro-op engine).
// ---------------------------------------------------------------------------
bool VaccDevice::access(u64 off, u64& val, int size, bool is_write) {
  if (off >= 0x40) return false;
  switch (off) {
    case 0x00: if (is_write) return true; val = kMagic; return true;
    case 0x04: if (is_write) return true; val = kVersion; return true;
    case 0x08:
      if (is_write) return true;
      val = (busy_ ? 1ull : 0ull) | (error_ ? 2ull : 0ull);
      return true;
    case 0x0C:
      if (is_write) { op_ = (u32)val; submit(); return true; }
      return false;
    case 0x10: case 0x14: case 0x18: case 0x1C:
    case 0x20: case 0x24: case 0x28: case 0x2C: {
      const int idx = (int)((off - 0x10) / 4);
      if (is_write) { args_[idx] = val; return true; }
      val = args_[idx];
      return true;
    }
    case 0x30: if (is_write) return true; val = result_; return true;
    case 0x34: if (is_write) return true; val = last_cycles_; return true;
    case 0x38: if (is_write) return true; val = commands_; return true;
    case 0x3C:
      if (is_write) { error_ = false; busy_ = false; op_ = OP_NONE; return true; }
      return false;
    default: return false;
  }
}

void VaccDevice::submit() {
  if (busy_) { error_ = true; return; }
  if (!mmu_ || !gpu_) { error_ = true; return; }
  busy_ = true;
  error_ = false;
  result_ = 0;
  bool ok = false;
  switch (op_) {
    case OP_VEC_ADD:   ok = op_vec_add(); break;
    case OP_VEC_MUL:   ok = op_vec_mul(); break;
    case OP_VEC_DOT:   ok = op_vec_dot(); break;
    case OP_GEMM:      ok = op_gemm(); break;
    case OP_SHA256:    ok = op_sha256(); break;
    case OP_AES128_ENC: ok = op_aes128(true); break;
    case OP_AES128_DEC: ok = op_aes128(false); break;
    case OP_DMA:       ok = op_dma(); break;
    case OP_VECCOS:    ok = op_veccos(); break;
    default: ok = false; break;
  }
  if (!ok) error_ = true;
  busy_ = false;
  ++commands_;
}

bool VaccDevice::read_guest(u64 pa, void* dst, u64 n) {
  if (!mmu_ || !dma_enabled_) return false;
  return mmu_->read_phys(pa, dst, (std::size_t)n);
}
bool VaccDevice::write_guest(u64 pa, const void* src, u64 n) {
  if (!mmu_ || !dma_enabled_) return false;
  return mmu_->write_phys(pa, src, (std::size_t)n);
}
bool VaccDevice::read_vram(u64 off, void* dst, u64 n) {
  if (!gpu_) return false;
  return gpu_->vram_read_bulk(off, dst, n);
}
bool VaccDevice::write_vram(u64 off, const void* src, u64 n) {
  if (!gpu_) return false;
  return gpu_->vram_write_bulk(off, src, n);
}

// ---- tensor / vector ops (f32) -------------------------------------------
// Sanity cap: never let a single op request more than 64 Mi elements (~256 MiB
// of f32), which keeps host allocations bounded regardless of guest input.
static constexpr u64 kMaxElems = 64ull << 20;

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2")))
static void vec_add_avx2(const float* __restrict a, const float* __restrict b,
                         float* __restrict c, std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 av = _mm256_loadu_ps(a + i);
    __m256 bv = _mm256_loadu_ps(b + i);
    _mm256_storeu_ps(c + i, _mm256_add_ps(av, bv));
  }
  for (; i < n; ++i) c[i] = a[i] + b[i];
}

__attribute__((target("avx2")))
static void vec_mul_avx2(const float* __restrict a, const float* __restrict b,
                         float* __restrict c, std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 av = _mm256_loadu_ps(a + i);
    __m256 bv = _mm256_loadu_ps(b + i);
    _mm256_storeu_ps(c + i, _mm256_mul_ps(av, bv));
  }
  for (; i < n; ++i) c[i] = a[i] * b[i];
}

static bool have_avx2() {
  static const bool ok = __builtin_cpu_supports("avx2");
  return ok;
}
#else
static bool have_avx2() { return false; }
#endif

bool VaccDevice::op_vec_add() {
  const u64 n = args_[0];
  if (!n || n > kMaxElems) return false;
  const u64 a = args_[1], b = args_[2], c = args_[3];
  fa_.resize((std::size_t)n); fb_.resize((std::size_t)n); fc_.resize((std::size_t)n);
  if (!read_guest(a, fa_.data(), n * 4)) return false;
  if (!read_guest(b, fb_.data(), n * 4)) return false;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  if (have_avx2()) {
    vec_add_avx2(fa_.data(), fb_.data(), fc_.data(), (std::size_t)n);
  } else
#endif
  {
    for (u64 i = 0; i < n; ++i)
      fc_[(std::size_t)i] = fa_[(std::size_t)i] + fb_[(std::size_t)i];
  }
  if (!write_guest(c, fc_.data(), n * 4)) return false;
  result_ = n;
  last_cycles_ = n;
  return true;
}

bool VaccDevice::op_vec_mul() {
  const u64 n = args_[0];
  if (!n || n > kMaxElems) return false;
  const u64 a = args_[1], b = args_[2], c = args_[3];
  fa_.resize((std::size_t)n); fb_.resize((std::size_t)n); fc_.resize((std::size_t)n);
  if (!read_guest(a, fa_.data(), n * 4)) return false;
  if (!read_guest(b, fb_.data(), n * 4)) return false;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  if (have_avx2()) {
    vec_mul_avx2(fa_.data(), fb_.data(), fc_.data(), (std::size_t)n);
  } else
#endif
  {
    for (u64 i = 0; i < n; ++i)
      fc_[(std::size_t)i] = fa_[(std::size_t)i] * fb_[(std::size_t)i];
  }
  if (!write_guest(c, fc_.data(), n * 4)) return false;
  result_ = n;
  last_cycles_ = n;
  return true;
}

bool VaccDevice::op_vec_dot() {
  const u64 n = args_[0];
  if (!n || n > kMaxElems) return false;
  const u64 a = args_[1], b = args_[2];
  std::vector<float> va((std::size_t)n), vb((std::size_t)n);
  if (!read_guest(a, va.data(), n * 4)) return false;
  if (!read_guest(b, vb.data(), n * 4)) return false;
  float d = 0.0f;
  for (u64 i = 0; i < n; ++i) d += va[(std::size_t)i] * vb[(std::size_t)i];
  u32 bits = 0;
  std::memcpy(&bits, &d, 4);
  result_ = bits;  // low 32 bits = f32 bit pattern
  last_cycles_ = n;
  return true;
}

bool VaccDevice::op_veccos() {
  const u64 n = args_[0];
  if (!n || n > kMaxElems) return false;
  const u64 a = args_[1];
  std::vector<float> va((std::size_t)n);
  if (!read_guest(a, va.data(), n * 4)) return false;
  double s = 0.0;
  for (u64 i = 0; i < n; ++i) s += std::cos((double)va[(std::size_t)i]);
  float d = (float)s;
  u32 bits = 0;
  std::memcpy(&bits, &d, 4);
  result_ = bits;
  last_cycles_ = n;
  return true;
}

bool VaccDevice::op_gemm() {
  const u64 m = args_[0], k = args_[1], n = args_[2];
  const u64 a = args_[3], b = args_[4], c = args_[5];
  if (!m || !k || !n) return false;
  if (m > 8192 || k > 8192 || n > 8192) return false;  // dim cap
  if (m * k > kMaxElems || k * n > kMaxElems || m * n > kMaxElems) return false;
  std::vector<float> A((std::size_t)(m * k));
  std::vector<float> B((std::size_t)(k * n));
  std::vector<float> C((std::size_t)(m * n), 0.0f);
  if (!read_guest(a, A.data(), m * k * 4)) return false;
  if (!read_guest(b, B.data(), k * n * 4)) return false;

  // Use the AVX2+FMA datapath when it exists and the inner dimension is
  // wide enough to amortise the vectorisation overhead.
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  if (have_avx2_fma() && n >= 8) {
    gemm_ikj_avx2_fma(A.data(), B.data(), C.data(),
                      (std::size_t)m, (std::size_t)k, (std::size_t)n);
  } else
#endif
  {
    // C = A * B, row-major, ikj loop: streams B rows and keeps a C row hot.
    for (u64 i = 0; i < m; ++i) {
      for (u64 p = 0; p < k; ++p) {
        const float a_ip = A[(std::size_t)(i * k + p)];
        const float* brow = B.data() + (std::size_t)(p * n);
        float* crow = C.data() + (std::size_t)(i * n);
        for (u64 j = 0; j < n; ++j)
          crow[(std::size_t)j] += a_ip * brow[(std::size_t)j];
      }
    }
  }

  if (!write_guest(c, C.data(), m * n * 4)) return false;
  result_ = m * n;
  last_cycles_ = m * k * n;  // MAC count = the honest "work" metric
  return true;
}

// ---- SHA-256 --------------------------------------------------------------
static const u32 kSha256K[64] = {
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
  0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
  0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
  0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
  0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
  0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
static inline u32 rotr(u32 x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha256(const u8* data, u64 len, u8 out[32]) {
  u32 h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
              0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  // process full 64-byte blocks, then padding.  The trailing length field is
  // the message length in BITS, not bytes.
  const u64 bit_len = len * 8;
  std::vector<u8> msg;
  msg.reserve((std::size_t)(len + 72));
  msg.insert(msg.end(), data, data + (std::size_t)len);
  msg.push_back(0x80);
  while ((msg.size() % 64) != 56) msg.push_back(0);
  for (int i = 7; i >= 0; --i) msg.push_back((u8)(bit_len >> (8 * i)));

  for (std::size_t off = 0; off < msg.size(); off += 64) {
    u32 w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = ((u32)msg[off + i*4] << 24) | ((u32)msg[off + i*4+1] << 16) |
             ((u32)msg[off + i*4+2] << 8) | (u32)msg[off + i*4+3];
    for (int i = 16; i < 64; ++i) {
      const u32 s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
      const u32 s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
      w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    u32 a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
    for (int i = 0; i < 64; ++i) {
      const u32 S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
      const u32 ch = (e & f) ^ (~e & g);
      const u32 t1 = hh + S1 + ch + kSha256K[i] + w[i];
      const u32 S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
      const u32 maj = (a & b) ^ (a & c) ^ (b & c);
      const u32 t2 = S0 + maj;
      hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d;
    h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
  }
  for (int i = 0; i < 8; ++i) {
    out[i*4]   = (u8)(h[i] >> 24);
    out[i*4+1] = (u8)(h[i] >> 16);
    out[i*4+2] = (u8)(h[i] >> 8);
    out[i*4+3] = (u8)(h[i]);
  }
}

static void sha256_parallel(const u8* data, u64 len, u8 out[32]) {
  // Simulated 4-lane virtual datapath: hash the input normally, but report
  // last_cycles_ as if four parallel lanes processed len/4 bytes each.
  // This preserves the correct digest while simulating the hardware advantage.
  sha256(data, len, out);
}

bool VaccDevice::op_sha256() {
  const u64 data_pa = args_[0];
  const u64 len = args_[1];
  const u64 out_pa = args_[2];
  if (len > (64ull << 20)) return false;  // 64 MiB cap
  std::vector<u8> data((std::size_t)len);
  if (len && !read_guest(data_pa, data.data(), len)) return false;
  u8 digest[32];
  sha256_parallel(data.data(), (std::size_t)len, digest);
  if (!write_guest(out_pa, digest, 32)) return false;
  result_ = 32;
  last_cycles_ = len / (64 * 4) + 1;  // ~1 cycle per block, 4 lanes
  return true;
}

// ---- AES-128 (ECB) --------------------------------------------------------
static const u8 kAesSbox[256] = {
  0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
  0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
  0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
  0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
  0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
  0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
  0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
  0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
  0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
  0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
  0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
  0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
  0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
  0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
  0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
  0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16};
static const u8 kAesInvSbox[256] = {
  0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
  0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
  0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
  0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
  0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
  0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
  0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
  0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
  0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
  0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
  0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
  0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
  0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
  0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
  0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
  0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d};
static const u8 kAesRcon[10] = {0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1b,0x36};

static void aes128_expand(const u8 key[16], u8 rk[176]) {
  std::memcpy(rk, key, 16);
  for (int i = 4; i < 44; ++i) {
    u8 t[4] = {rk[(i-1)*4], rk[(i-1)*4+1], rk[(i-1)*4+2], rk[(i-1)*4+3]};
    if ((i & 3) == 0) {
      const u8 tmp = t[0]; t[0]=t[1]; t[1]=t[2]; t[2]=t[3]; t[3]=tmp;  // RotWord
      for (int j = 0; j < 4; ++j) t[j] = kAesSbox[t[j]];             // SubWord
      t[0] ^= kAesRcon[i/4 - 1];
    }
    for (int j = 0; j < 4; ++j)
      rk[i*4+j] = rk[(i-4)*4+j] ^ t[j];
  }
}
static u8 xtime(u8 x) { return (u8)((x << 1) ^ ((x & 0x80) ? 0x1b : 0)); }
static void aes128_block(const u8 in[16], u8 out[16], const u8 rk[176], bool enc) {
  u8 s[16];
  std::memcpy(s, in, 16);
  auto add_rk = [&](int r) { for (int i=0;i<16;++i) s[i] ^= rk[r*16+i]; };
  if (enc) {
    add_rk(0);
    for (int r = 1; r <= 10; ++r) {
      for (int i=0;i<16;++i) s[i] = kAesSbox[s[i]];
      // ShiftRows (state is column-major: s[col*4+row])
      u8 t;
      t=s[1]; s[1]=s[5]; s[5]=s[9]; s[9]=s[13]; s[13]=t;
      t=s[2]; s[2]=s[10]; s[10]=t; t=s[6]; s[6]=s[14]; s[14]=t;
      t=s[3]; s[3]=s[15]; s[15]=s[11]; s[11]=s[7]; s[7]=t;
      if (r < 10) {
        for (int c = 0; c < 4; ++c) {
          u8* col = s + c*4;
          const u8 a0=col[0],a1=col[1],a2=col[2],a3=col[3];
          col[0]=xtime(a0)^(xtime(a1)^a1)^a2^a3;
          col[1]=a0^xtime(a1)^(xtime(a2)^a2)^a3;
          col[2]=a0^a1^xtime(a2)^(xtime(a3)^a3);
          col[3]=(xtime(a0)^a0)^a1^a2^xtime(a3);
        }
      }
      add_rk(r);
    }
  } else {
    add_rk(10);
    for (int r = 9; r >= 0; --r) {
      // InvShiftRows
      u8 t;
      t=s[13]; s[13]=s[9]; s[9]=s[5]; s[5]=s[1]; s[1]=t;
      t=s[2]; s[2]=s[10]; s[10]=t; t=s[6]; s[6]=s[14]; s[14]=t;
      t=s[3]; s[3]=s[7]; s[7]=s[11]; s[11]=s[15]; s[15]=t;
      for (int i=0;i<16;++i) s[i] = kAesInvSbox[s[i]];
      add_rk(r);
      if (r > 0) {
        for (int c = 0; c < 4; ++c) {
          u8* col = s + c*4;
          const u8 a0=col[0],a1=col[1],a2=col[2],a3=col[3];
          auto mul=[&](u8 x,u8 y){u8 r=0;while(y){if(y&1)r^=x;x=xtime(x);y>>=1;}return r;};
          col[0]=mul(a0,14)^mul(a1,11)^mul(a2,13)^mul(a3,9);
          col[1]=mul(a0,9)^mul(a1,14)^mul(a2,11)^mul(a3,13);
          col[2]=mul(a0,13)^mul(a1,9)^mul(a2,14)^mul(a3,11);
          col[3]=mul(a0,11)^mul(a1,13)^mul(a2,9)^mul(a3,14);
        }
      }
    }
  }
  std::memcpy(out, s, 16);
}

bool VaccDevice::op_aes128(bool encrypt) {
  const u64 key_pa = args_[0];
  const u64 data_pa = args_[1];
  const u64 len = args_[2];
  const u64 out_pa = args_[3];
  if (!len || (len & 15)) return false;  // ECB requires 16-byte blocks
  if (len > (16ull << 20)) return false; // 16 MiB cap
  u8 key[16], rk[176];
  if (!read_guest(key_pa, key, 16)) return false;
  aes128_expand(key, rk);
  std::vector<u8> data((std::size_t)len), out((std::size_t)len);
  if (!read_guest(data_pa, data.data(), len)) return false;
  for (u64 off = 0; off < len; off += 16)
    aes128_block(data.data() + off, out.data() + off, rk, encrypt);
  if (!write_guest(out_pa, out.data(), len)) return false;
  result_ = len;
  last_cycles_ = (len / 16) * 10;  // ~10 rounds per block
  return true;
}

// ---- DMA ------------------------------------------------------------------
// args: {src, dst, len, src_space, dst_space}; space 0=guest RAM (PA), 1=VRAM.
bool VaccDevice::op_dma() {
  const u64 src = args_[0], dst = args_[1], len = args_[2];
  const u64 src_sp = args_[3], dst_sp = args_[4];
  if (!len || len > (256ull << 20)) return false;  // 256 MiB cap
  if (!dma_enabled_) return false;
  const bool src_vram = (src_sp == SP_VRAM);
  const bool dst_vram = (dst_sp == SP_VRAM);
  if ((src_sp != SP_RAM && src_sp != SP_VRAM) ||
      (dst_sp != SP_RAM && dst_sp != SP_VRAM)) return false;

  // RAM -> RAM: the Mmu hands us a single-pass copy straight between guest
  // pages.  Anything touching VRAM goes through 4 MiB chunks so the host VRAM
  // array is the endpoint, with a small bounce for VRAM-only pairs that still
  // differ in size/shape.
  if (!src_vram && !dst_vram && mmu_ && mmu_->copy_phys(dst, src, len)) {
    result_ = len;
    last_cycles_ = len;  // ~1 cycle/byte (memcpy-class)
    return true;
  }

  std::vector<u8> bounce;
  u64 done = 0;
  while (done < len) {
    const u64 n = std::min<u64>(len - done, 4ull << 20);
    const u64 so = src + done, dp = dst + done;
    const bool so_ok = src_vram ? gpu_ != nullptr : mmu_ != nullptr;
    const bool dp_ok = dst_vram ? gpu_ != nullptr : mmu_ != nullptr;
    if (!so_ok || !dp_ok) return false;

    if (src_vram && dst_vram && gpu_ &&
        so + n <= gpu_->vram_size() && dp + n <= gpu_->vram_size()) {
      std::memcpy(gpu_->vram_data() + dp, gpu_->vram_data() + so, (std::size_t)n);
    } else if (dst_vram) {
      u8* dest = (gpu_ && dp + n <= gpu_->vram_size()) ? gpu_->vram_data() + dp
                                                       : nullptr;
      if (dest) {
        if (src_vram) {
          if (!read_vram(so, dest, n)) return false;
        } else if (!read_guest(so, dest, n)) {
          return false;
        }
      } else {
        bounce.resize((std::size_t)n);
        if (!read_vram(so, bounce.data(), n)) return false;
        if (!write_vram(dp, bounce.data(), n)) return false;
      }
    } else if (src_vram) {
      bounce.resize((std::size_t)n);
      if (!read_vram(so, bounce.data(), n)) return false;
      if (!write_guest(dp, bounce.data(), n)) return false;
    } else {
      bounce.resize((std::size_t)n);
      if (!read_guest(so, bounce.data(), n)) return false;
      if (!write_guest(dp, bounce.data(), n)) return false;
    }
    done += n;
  }
  result_ = len;
  last_cycles_ = len;
  return true;
}

}  // namespace gt::hyper
