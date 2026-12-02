#include "gt/hyper.hpp"

#include <algorithm>
#include <cstring>

namespace gt::hyper {

const char* isa_name(Isa isa) {
  switch (isa) {
    case Isa::X86_64:
      return "x86_64";
    case Isa::Arm64:
      return "aarch64";
    case Isa::RiscV64:
      return "riscv64";
  }
  return "unknown";
}

const char* abi_name(SyscallAbi abi) {
  switch (abi) {
    case SyscallAbi::Linux:
      return "linux";
    case SyscallAbi::WindowsNt:
      return "windows-nt";
  }
  return "unknown";
}

const char* trap_name(Trap t) {
  switch (t) {
    case Trap::None:
      return "none";
    case Trap::PageFault:
      return "page-fault";
    case Trap::ProtectionFault:
      return "protection-fault";
    case Trap::IllegalInstruction:
      return "illegal-instruction";
    case Trap::Syscall:
      return "syscall";
    case Trap::Breakpoint:
      return "breakpoint";
    case Trap::Halt:
      return "halt";
    case Trap::Interrupt:
      return "interrupt";
    case Trap::Firmware:
      return "firmware-call";
  }
  return "unknown";
}

std::string hex64(u64 value) {
  static const char* digits = "0123456789abcdef";
  std::string out(16, '0');
  for (int i = 15; i >= 0; --i) {
    out[(std::size_t)i] = digits[value & 0xF];
    value >>= 4;
  }
  return out;
}

// ---------------------------------------------------------------------------
Mmu::Mmu(u64 ram_bytes, u64 phys_base) : base_(phys_base) {
  const u64 page = 4096;
  const u64 bytes = std::max<u64>(page * 4, (ram_bytes + page - 1) / page * page);
  ram_bytes_ = bytes;
  // Sparse backing: one RamPage per 4 KiB, all starting as implicit zeros.
  // No host memory is committed until a guest actually writes to a page, so a
  // large guest address space costs almost nothing until it is touched.
  ram_pages_.assign((std::size_t)(bytes / page), RamPage{});
  decompress_scratch_.assign((std::size_t)page, 0);
  next_page_ = page;  // page zero of the RAM window is reserved
  cr3_ = base_;       // identity page table root defaults to start of RAM
}

// ---- page helpers ---------------------------------------------------------
void Mmu::ensure_raw(RamPage& pg) {
  if (pg.state == 1) return;
  if (pg.state == 0) {
    pg.data.assign(4096, 0);
    pg.state = 1;
    return;
  }
  if (pg.state == 2) {
    std::vector<u8> raw(4096, 0);
    if (!decompress_page(pg.data, raw.data(), raw.size())) {
      // Corrupt blob should never happen; fall back to zeros rather than crash.
      std::fill(raw.begin(), raw.end(), 0);
    }
    pg.data = std::move(raw);
    pg.state = 1;
    return;
  }
  if (pg.state == 3) {
    // Copy-on-write: a write to a shared page materialises a private copy.
    if (pg.shared) pg.data = *pg.shared;
    else pg.data.assign(4096, 0);
    pg.shared.reset();
    pg.state = 1;
  }
}

void Mmu::read_page(const RamPage& pg, u32 page_off, u8* dst,
                    std::size_t n) const {
  if (pg.state == 0) {
    std::memset(dst, 0, n);
    return;
  }
  if (pg.state == 1) {
    std::memcpy(dst, pg.data.data() + page_off, n);
    return;
  }
  if (pg.state == 3) {
    // Shared page: read from the canonical store, no copy, no decompress.
    if (pg.shared && page_off + n <= pg.shared->size())
      std::memcpy(dst, pg.shared->data() + page_off, n);
    else
      std::memset(dst, 0, n);
    return;
  }
  // state == 2 (compressed): decompress into scratch, then copy out.  The page
  // stays compressed so the host footprint does not grow on a read.
  decompress_scratch_.assign(4096, 0);
  if (!decompress_page(pg.data, decompress_scratch_.data(),
                       decompress_scratch_.size())) {
    std::fill(decompress_scratch_.begin(), decompress_scratch_.end(), 0);
  }
  std::memcpy(dst, decompress_scratch_.data() + page_off, n);
}

// ---- lossless LZSS over a single page -------------------------------------
// Token stream: tag < 128 => literal run of tag+1 bytes; tag >= 128 => match of
// (tag&0x7F)+3 bytes at the 2-byte big-endian distance that follows.  Only used
// when it shrinks the page; otherwise the page stays Raw.
std::vector<u8> Mmu::compress_page(const u8* src, std::size_t n) {
  if (n == 0) return {};
  std::vector<u8> out;
  out.reserve(n + 64);
  const int HBITS = 12;
  const int HSIZE = 1 << HBITS;
  std::vector<int> head(HSIZE, -1);

  std::size_t i = 0;
  std::size_t lit_start = 0;
  auto flush_literals = [&](std::size_t upto) {
    std::size_t len = upto - lit_start;
    while (len) {
      const std::size_t take = std::min<std::size_t>(len, 128);
      out.push_back((u8)(take - 1));
      out.insert(out.end(), src + lit_start, src + lit_start + take);
      lit_start += take;
      len -= take;
    }
  };

  while (i + 4 <= n) {
    const u32 h = (((u32)src[i] | ((u32)src[i + 1] << 8) |
                    ((u32)src[i + 2] << 16)) *
                   2654435761u) >>
                  (32 - HBITS);
    const int cand = head[h];
    head[h] = (int)i;
    if (cand >= 0) {
      const std::size_t dist = i - (std::size_t)cand;
      if (dist <= 65535) {
        const std::size_t maxlen = std::min<std::size_t>(n - i, 130);
        std::size_t ml = 0;
        while (ml < maxlen && src[(std::size_t)cand + ml] == src[i + ml]) ++ml;
        if (ml >= 3) {
          flush_literals(i);
          out.push_back((u8)(128 | (ml - 3)));
          out.push_back((u8)(dist >> 8));
          out.push_back((u8)(dist & 0xFF));
          i += ml;
          lit_start = i;
          continue;
        }
      }
    }
    ++i;
  }
  flush_literals(n);
  if (out.size() >= n) return {};  // incompressible: keep Raw
  return out;
}

bool Mmu::decompress_page(const std::vector<u8>& blob, u8* dst,
                          std::size_t n) {
  std::size_t op = 0, ip = 0;
  while (ip < blob.size() && op < n) {
    const u8 tag = blob[ip++];
    if (tag < 128) {
      const std::size_t len = (std::size_t)tag + 1;
      if (ip + len > blob.size() || op + len > n) return false;
      std::memcpy(dst + op, blob.data() + ip, len);
      ip += len;
      op += len;
    } else {
      const std::size_t len = (std::size_t)(tag & 0x7F) + 3;
      if (ip + 2 > blob.size() || op + len > n) return false;
      const std::size_t dist = ((std::size_t)blob[ip] << 8) | blob[ip + 1];
      ip += 2;
      if (dist == 0 || dist > op) return false;
      for (std::size_t k = 0; k < len; ++k) {
        dst[op] = dst[op - dist];
        ++op;
      }
    }
  }
  return op == n;
}

void Mmu::timing_model_access(u64 pa) const {
  if (!timing_enabled_) return;
  // 64-byte lines, 64 sets, direct-mapped.  Store tag+1 so 0 means "empty".
  const u64 tag = (pa >> 6) + 1;
  const u32 set = (u32)((pa >> 6) & 63);
  constexpr u64 kHit = 4, kMiss = 90;  // simulated cycles (L1 vs DRAM)
  if (l1_tags_[set] == tag) {
    ++l1_hits_;
    sim_cycles_ += kHit;
  } else {
    l1_tags_[set] = tag;
    ++l1_misses_;
    sim_cycles_ += kMiss;
  }
}

bool Mmu::ram_read(u64 pa, void* dst, std::size_t n) const {
  if (pa < base_) return false;
  const u64 off = pa - base_;
  if (off > ram_bytes_ || n > ram_bytes_ - (std::size_t)off) return false;
  u8* out = static_cast<u8*>(dst);
  std::size_t done = 0;
  while (done < n) {
    const u64 cur = off + done;
    const u64 page_idx = cur >> 12;
    const u32 page_off = (u32)(cur & 0xFFF);
    const std::size_t chunk = std::min<std::size_t>(n - done, 4096 - page_off);
    read_page(ram_pages_[(std::size_t)page_idx], page_off, out + done, chunk);
    done += chunk;
  }
  mem_read_bytes_ += (u64)n;
  return true;
}

bool Mmu::ram_write(u64 pa, const void* src, std::size_t n) {
  if (pa < base_) return false;
  const u64 off = pa - base_;
  if (off > ram_bytes_ || n > ram_bytes_ - (std::size_t)off) return false;
  const u8* in = static_cast<const u8*>(src);
  std::size_t done = 0;
  while (done < n) {
    const u64 cur = off + done;
    const u64 page_idx = cur >> 12;
    const u32 page_off = (u32)(cur & 0xFFF);
    const std::size_t chunk = std::min<std::size_t>(n - done, 4096 - page_off);
    RamPage& pg = ram_pages_[(std::size_t)page_idx];
    ensure_raw(pg);  // materialise (decompress if needed), then write
    std::memcpy(pg.data.data() + page_off, in + done, chunk);
    done += chunk;
  }
  mem_write_bytes_ += (u64)n;
  return true;
}

bool Mmu::read_phys(u64 pa, void* dst, std::size_t n) const {
  timing_model_access(pa);
  // Fast path: when the range cannot overlap any MMIO window, go straight to
  // RAM and skip the handler scan entirely (the common case).
  if (!mmio_overlaps(pa, n)) return ram_read(pa, dst, n);
  // MMIO takes precedence over RAM for overlapping ranges.
  for (const MmioHandler& h : mmio_) {
    if (pa >= h.start && pa < h.end) {
      u64 value = 0;
      if (!h.fn(pa - h.start, value, (int)n, false)) return false;
      if (n == 1) { static_cast<u8*>(dst)[0] = (u8)value; }
      else if (n == 2) { *static_cast<u16*>(dst) = (u16)value; }
      else if (n == 4) { *static_cast<u32*>(dst) = (u32)value; }
      else if (n == 8) { *static_cast<u64*>(dst) = (u64)value; }
      return true;
    }
  }
  return ram_read(pa, dst, n);
}

bool Mmu::write_phys(u64 pa, const void* src, std::size_t n) {
  timing_model_access(pa);
  if (!mmio_overlaps(pa, n)) return ram_write(pa, src, n);
  for (const MmioHandler& h : mmio_) {
    if (pa >= h.start && pa < h.end) {
      u64 value = 0;
      if (n == 1) value = static_cast<const u8*>(src)[0];
      else if (n == 2) value = *static_cast<const u16*>(src);
      else if (n == 4) value = *static_cast<const u32*>(src);
      else if (n == 8) value = *static_cast<const u64*>(src);
      if (!h.fn(pa - h.start, value, (int)n, true)) return false;
      return true;
    }
  }
  return ram_write(pa, src, n);
}

bool Mmu::copy_phys(u64 dst, u64 src, u64 n) {
  if (n == 0) return true;
  if (dst < base_ || src < base_) return false;
  const u64 doff = dst - base_;
  const u64 soff = src - base_;
  if (doff > ram_bytes_ || n > ram_bytes_ - doff) return false;
  if (soff > ram_bytes_ || n > ram_bytes_ - soff) return false;
  // Device memory must go through its handler, never through this shortcut.
  if (mmio_overlaps(dst, (std::size_t)n) || mmio_overlaps(src, (std::size_t)n))
    return false;
  // Overlapping ranges need memmove semantics; the bounce path handles that.
  if (dst > src && dst - src < n) return false;
  if (src > dst && src - dst < n) return false;

  u64 done = 0;
  while (done < n) {
    const u64 dcur = doff + done;
    const u64 scur = soff + done;
    const std::size_t dp = (std::size_t)(dcur >> 12);
    const std::size_t sp = (std::size_t)(scur >> 12);
    const u32 dpo = (u32)(dcur & 0xFFF);
    const u32 spo = (u32)(scur & 0xFFF);
    const std::size_t chunk = (std::size_t)std::min<u64>(
        n - done, std::min<u64>(4096 - dpo, 4096 - spo));

    const RamPage& s = ram_pages_[sp];
    if (s.state == 1 || s.state == 3) {
      // Raw/shared source: copy straight from the backing bytes.
      const u8* sp_ptr = (s.state == 1) ? s.data.data() + spo : s.shared->data() + spo;
      RamPage& d = ram_pages_[dp];
      ensure_raw(d);
      std::memcpy(d.data.data() + dpo, sp_ptr, chunk);
    } else {
      // Implicit zero or compressed source: materialise through read_page.
      std::vector<u8> tmp(chunk);
      read_page(s, spo, tmp.data(), chunk);
      RamPage& d = ram_pages_[dp];
      ensure_raw(d);
      std::memcpy(d.data.data() + dpo, tmp.data(), chunk);
    }
    done += chunk;
  }
  mem_read_bytes_ += n;
  mem_write_bytes_ += n;
  return true;
}

bool Mmu::read_phys_u8(u64 pa, u8& v) const { return read_phys(pa, &v, 1); }
bool Mmu::read_phys_u16(u64 pa, u16& v) const { return read_phys(pa, &v, 2); }
bool Mmu::read_phys_u32(u64 pa, u32& v) const { return read_phys(pa, &v, 4); }
bool Mmu::read_phys_u64(u64 pa, u64& v) const { return read_phys(pa, &v, 8); }
bool Mmu::write_phys_u8(u64 pa, u8 v) { return write_phys(pa, &v, 1); }
bool Mmu::write_phys_u16(u64 pa, u16 v) { return write_phys(pa, &v, 2); }
bool Mmu::write_phys_u32(u64 pa, u32 v) { return write_phys(pa, &v, 4); }
bool Mmu::write_phys_u64(u64 pa, u64 v) { return write_phys(pa, &v, 8); }

bool Mmu::check_perm(u64 pte, Access access) {
  if (has_access(access, Access::Read) && !(pte & (1ull << 1))) return false;
  if (has_access(access, Access::Write) && !(pte & (1ull << 2))) return false;
  if (has_access(access, Access::Execute) && !(pte & (1ull << 3))) return false;
  return true;
}

void Mmu::flush_tlb() {
  for (TlbEntry& e : tlb_) {
    e.tag = ~0ull;
    e.pte = 0;
    e.mask = 0;
  }
  flush_x86_tlb();
}

void Mmu::flush_x86_tlb() {
  for (X86TlbEntry& e : x86_tlb_) {
    e.tag = ~0ull;
    e.pte = 0;
    e.mask = 0;
  }
}

bool Mmu::translate(u64 va, Access access, u64& pa) const {
  last_fault_code_ = 0;
  if (x86_paging_) {
    return translate_x86(va, access, pa, last_fault_code_);
  }
  const u64 mode = satp_ >> 60;
  if (mode == 0) {  // bare mode: identity within the physical RAM window
    if (va < base_ || va - base_ >= ram_bytes_) return false;
    pa = va;
    return true;
  }
  if (mode != 8) return false;  // only Sv39

  // Sv39 requires bits 63:39 to equal bit 38.
  const u64 upper = va >> 39;
  if (upper != 0 && upper != ((1ull << 25) - 1)) return false;

  const auto tlb_index = [](u64 tag) {
    return (std::size_t)(((tag >> 12) ^ (tag >> 21) ^ (tag >> 30)) & 255);
  };

  // Largest pages first: 1 GiB, 2 MiB, 4 KiB.
  const u64 masks[3] = {0x3FFFFFFFull, 0x1FFFFFull, 0xFFFull};
  for (u64 mask : masks) {
    const u64 tag = va & ~mask;
    const TlbEntry& e = tlb_[tlb_index(tag)];
    if (e.tag == tag && e.mask == mask) {
      if (!check_perm(e.pte, access)) return false;
      pa = ((e.pte >> 10) << 12) | (va & mask);
      return true;
    }
  }

  const auto cache = [&](u64 pte, u64 mask) {
    const u64 tag = va & ~mask;
    TlbEntry& e = tlb_[tlb_index(tag)];
    e.tag = tag;
    e.pte = pte;
    e.mask = mask;
  };

  const u64 vpn2 = (va >> 30) & 0x1FF;
  const u64 vpn1 = (va >> 21) & 0x1FF;
  const u64 vpn0 = (va >> 12) & 0x1FF;
  const u64 root = (satp_ & ((1ull << 44) - 1)) << 12;

  u64 pte = 0;
  if (!read_phys_u64(root + vpn2 * 8, pte)) return false;
  if (!(pte & 1)) return false;

  if (pte & 0xE) {  // 1 GiB leaf
    if (!check_perm(pte, access)) return false;
    pa = ((pte >> 10) << 12) | (va & ((1ull << 30) - 1));
    cache(pte, 0x3FFFFFFFull);
    return true;
  }

  const u64 l1 = ((pte >> 10) << 12) + vpn1 * 8;
  if (!read_phys_u64(l1, pte)) return false;
  if (!(pte & 1)) return false;

  if (pte & 0xE) {  // 2 MiB leaf
    if (!check_perm(pte, access)) return false;
    pa = ((pte >> 10) << 12) | (va & ((1ull << 21) - 1));
    cache(pte, 0x1FFFFFull);
    return true;
  }

  const u64 l0 = ((pte >> 10) << 12) + vpn0 * 8;
  if (!read_phys_u64(l0, pte)) return false;
  if (!(pte & 1) || !(pte & 0xE)) return false;
  if (!check_perm(pte, access)) return false;
  pa = ((pte >> 10) << 12) | (va & 0xFFF);
  cache(pte, 0xFFFull);
  return true;
}

bool Mmu::copy_identity(u64 va, void* dst, std::size_t n) const {
  if (x86_paging_ || (satp_ >> 60) != 0 || n == 0) return false;
  if (va < base_) return false;
  const u64 off = va - base_;
  if (off > ram_bytes_ || n > ram_bytes_ - (std::size_t)off) return false;
  const u64 end = va + (u64)n;
  for (const MmioHandler& h : mmio_) {
    if (va < h.end && end > h.start) return false;
  }
  u8* out = static_cast<u8*>(dst);
  std::size_t done = 0;
  while (done < n) {
    const u64 cur = off + done;
    const u64 page_idx = cur >> 12;
    const u32 page_off = (u32)(cur & 0xFFF);
    const std::size_t chunk = std::min<std::size_t>(n - done, 4096 - page_off);
    read_page(ram_pages_[(std::size_t)page_idx], page_off, out + done, chunk);
    done += chunk;
  }
  return true;
}

bool Mmu::read(u64 va, void* dst, std::size_t n) {
  u8* out = static_cast<u8*>(dst);
  std::size_t done = 0;
  while (done < n) {
    u64 pa = 0;
    if (!translate(va + done, Access::Read, pa)) return false;
    const std::size_t chunk =
        std::min<std::size_t>(n - done, 4096 - (std::size_t)((va + done) & 0xFFF));
    if (!read_phys(pa, out + done, chunk)) return false;
    done += chunk;
  }
  return true;
}

bool Mmu::write(u64 va, const void* src, std::size_t n) {
  const u8* in = static_cast<const u8*>(src);
  std::size_t done = 0;
  while (done < n) {
    u64 pa = 0;
    if (!translate(va + done, Access::Write, pa)) return false;
    const std::size_t chunk =
        std::min<std::size_t>(n - done, 4096 - (std::size_t)((va + done) & 0xFFF));
    if (watch_write_va_ != ~0ull && !watch_write_hit_ &&
        watch_write_va_ >= va + done && watch_write_va_ < va + done + chunk) {
      if (watch_skip_) {
        --watch_skip_;
        ++watch_hits_;
      } else {
        watch_write_hit_ = true;
        ++watch_hits_;
      }
    }
    if (!write_phys(pa, in + done, chunk)) return false;
    done += chunk;
  }
  return true;
}

bool Mmu::read_u8(u64 va, u8& v) { return read(va, &v, 1); }
bool Mmu::read_u16(u64 va, u16& v) { return read(va, &v, 2); }
bool Mmu::read_u32(u64 va, u32& v) { return read(va, &v, 4); }
bool Mmu::read_u64(u64 va, u64& v) { return read(va, &v, 8); }
bool Mmu::write_u8(u64 va, u8 v) { return write(va, &v, 1); }
bool Mmu::write_u16(u64 va, u16 v) { return write(va, &v, 2); }
bool Mmu::write_u32(u64 va, u32 v) { return write(va, &v, 4); }
bool Mmu::write_u64(u64 va, u64 v) { return write(va, &v, 8); }

u64 Mmu::alloc_page() {
  const u64 page = 4096;
  if (next_page_ + page > ram_bytes_) return 0;
  const u64 off = next_page_;
  next_page_ += page;
  // The page is already implicit-zero; ensure it stays in the Zero state.
  RamPage& pg = ram_pages_[(std::size_t)(off >> 12)];
  pg.state = 0;
  pg.data.clear();
  return base_ + off;
}

void Mmu::identity_map_sv39(u64 bytes) {
  const u64 root = alloc_page();
  if (!root) return;

  const u64 limit = std::min<u64>({bytes, ram_bytes_, 1ull << 30});
  const u64 flags = 0xCF;  // V | R | W | X | A | D
  for (u64 off = 0; off < limit; off += (2ull << 20)) {
    const u64 va = base_ + off;
    if (va >= (1ull << 39)) break;  // Sv39 positive canonical range
    const u64 vpn2 = (va >> 30) & 0x1FF;
    const u64 vpn1 = (va >> 21) & 0x1FF;

    u64 l1_pte = 0;
    if (!read_phys_u64(root + vpn2 * 8, l1_pte)) return;
    u64 l1 = 0;
    if (!(l1_pte & 1)) {
      l1 = alloc_page();
      if (!l1) return;
      if (!write_phys_u64(root + vpn2 * 8, ((l1 >> 12) << 10) | 1)) return;
    } else {
      l1 = (l1_pte >> 10) << 12;
    }
    const u64 pte = (((base_ + off) >> 12) << 10) | flags;
    if (!write_phys_u64(l1 + vpn1 * 8, pte)) return;
  }

  satp_ = (8ull << 60) | (root >> 12);
  flush_tlb();
}

bool Mmu::map_page_sv39(u64 va, u64 pa, u64 flags) {
  if ((va & 0xFFF) || (pa & 0xFFF)) return false;

  u64 root = 0;
  if ((satp_ >> 60) != 8) {
    // No address space yet: create one on demand.
    root = alloc_page();
    if (!root) return false;
    satp_ = (8ull << 60) | (root >> 12);
    flush_tlb();
  } else {
    root = (satp_ & ((1ull << 44) - 1)) << 12;
  }

  const u64 vpn2 = (va >> 30) & 0x1FF;
  const u64 vpn1 = (va >> 21) & 0x1FF;
  const u64 vpn0 = (va >> 12) & 0x1FF;

  u64 pte = 0;
  if (!read_phys_u64(root + vpn2 * 8, pte)) return false;
  u64 l1 = 0;
  if (!(pte & 1)) {
    l1 = alloc_page();
    if (!l1) return false;
    if (!write_phys_u64(root + vpn2 * 8, ((l1 >> 12) << 10) | 1)) return false;
  } else {
    if (pte & 0xE) return false;  // cannot split a 1 GiB leaf here
    l1 = (pte >> 10) << 12;
  }

  if (!read_phys_u64(l1 + vpn1 * 8, pte)) return false;
  u64 l0 = 0;
  if (!(pte & 1)) {
    l0 = alloc_page();
    if (!l0) return false;
    if (!write_phys_u64(l1 + vpn1 * 8, ((l0 >> 12) << 10) | 1)) return false;
  } else {
    if (pte & 0xE) return false;  // cannot split a 2 MiB leaf here
    l0 = (pte >> 10) << 12;
  }

  const u64 leaf = ((pa >> 12) << 10) | (flags & 0xFF) | 1;
  if (!write_phys_u64(l0 + vpn0 * 8, leaf)) return false;
  flush_tlb();
  return true;
}

// ---------------------------------------------------------------------------
// x86-64 4-level paging: PML4 -> PDPTE -> PDE -> PTE.
// Used when CR0.PG=1, EFER.LME=1, CR4.PAE=1.
// ---------------------------------------------------------------------------
bool Mmu::translate_x86(u64 va, Access access, u64& pa, u64& error_code) const {
  error_code = 0;
  const u64 root = cr3_;
  if (!root) {
    error_code = kPfPresent;
    return false;
  }

  // Canonical check: bits 63:47 must be sign extension of bit 47.
  const u64 sign = va >> 47;
  if (sign != 0 && sign != 0x1FFFF) {
    error_code = kPfPresent;
    return false;
  }

  const auto check_perm_x86 = [&](u64 pte, Access requested, bool usr) -> bool {
    const bool present = (pte & 1ull) != 0;
    const bool writable = (pte & 2ull) != 0;
    const bool user = (pte & 4ull) != 0;
    if (!present) { error_code |= kPfPresent; return false; }
    if (has_access(requested, Access::Write) && !writable) return false;
    // Keep the current simplified CPL policy: a page marked user is rejected
    // for the firmware's supervisor accesses, since the emulator has no CPL.
    if (usr && !user) return false;
    if (!usr && user) return false;
    return true;
  };

  const auto tlb_index = [](u64 tag) {
    return (std::size_t)(((tag >> 12) ^ (tag >> 21) ^ (tag >> 30)) & 255);
  };
  X86TlbEntry& cached = x86_tlb_[tlb_index(va)];
  if (cached.tag != ~0ull && cached.mask &&
      cached.tag == (va & ~cached.mask)) {
    if (!check_perm_x86(cached.pte, access, (cached.pte & 4ull) != 0))
      return false;
    pa = (cached.pte & ~cached.mask) | (va & cached.mask);
    return true;
  }

  const auto cache_translation = [&](u64 pte, u64 mask) {
    X86TlbEntry& e = x86_tlb_[tlb_index(va)];
    e.tag = va & ~mask;
    e.pte = pte;
    e.mask = mask;
  };

  const u64 pml4e = (va >> 39) & 0x1FF;
  const u64 pdpte = (va >> 30) & 0x1FF;
  const u64 pde   = (va >> 21) & 0x1FF;
  const u64 pte   = (va >> 12) & 0x1FF;

  u64 val = 0;
  if (!read_phys_u64(root + pml4e * 8, val)) {
    error_code = kPfPresent;
    return false;
  }
  if (!(val & 1)) { error_code = kPfPresent; return false; }
  if (val & 0x8000000000000000ull) {  // NXE bit (simplified)
    error_code = kPfPresent;
    return false;
  }
  u64 pdp = (val & ~0xFFFull) & 0x000FFFFFFFFFF000ull;

  if (!read_phys_u64(pdp + pdpte * 8, val)) {
    error_code = kPfPresent;
    return false;
  }
  if (!(val & 1)) { error_code = kPfPresent; return false; }
  if (val & 0x80) {  // 1 GiB huge page
    if (!check_perm_x86(val, access, (val >> 2) & 1)) return false;
    pa = (val & ~0x3FFFFFFFull) | (va & 0x3FFFFFFFull);
    cache_translation(val, 0x3FFFFFFFull);
    return true;
  }
  u64 pd = (val & ~0xFFFull) & 0x000FFFFFFFFFF000ull;

  if (!read_phys_u64(pd + pde * 8, val)) {
    error_code = kPfPresent;
    return false;
  }
  if (!(val & 1)) { error_code = kPfPresent; return false; }
  if (val & 0x80) {  // 2 MiB huge page
    if (!check_perm_x86(val, access, (val >> 2) & 1)) return false;
    pa = (val & ~0x1FFFFFull) | (va & 0x1FFFFFull);
    cache_translation(val, 0x1FFFFFull);
    return true;
  }
  u64 pt = (val & ~0xFFFull) & 0x000FFFFFFFFFF000ull;

  if (!read_phys_u64(pt + pte * 8, val)) {
    error_code = kPfPresent;
    return false;
  }
  if (!(val & 1)) { error_code = kPfPresent; return false; }
  if (!check_perm_x86(val, access, (val >> 2) & 1)) return false;
  pa = (val & ~0xFFFull) | (va & 0xFFF);
  cache_translation(val, 0xFFFull);
  return true;
}

void Mmu::mmio_register(u64 start, u64 end,
                        std::function<bool(u64 offset, u64& value, int size,
                                           bool is_write)> fn) {
  mmio_.push_back({start, end, std::move(fn)});
  if (start < mmio_lo_) mmio_lo_ = start;
  if (end > mmio_hi_) mmio_hi_ = end;
}

bool Mmu::mmio_overlaps(u64 pa, u64 n) const {
  if (mmio_.empty() || n == 0) return false;
  const u64 end = pa + n;
  if (end < pa) return true;  // overflow: treat as overlapping (safe)
  // Fast reject: the whole range sits below or above every MMIO window, so no
  // handler can match without scanning the list.
  if (end <= mmio_lo_ || pa >= mmio_hi_) return false;
  for (const MmioHandler& h : mmio_) {
    if (pa < h.end && end > h.start) return true;
  }
  return false;
}

bool Mmu::mmio_read(u64 pa, u64& value, int size) const {
  for (const MmioHandler& h : mmio_) {
    if (pa >= h.start && pa < h.end) {
      return h.fn(pa - h.start, value, size, false);
    }
  }
  return false;
}

bool Mmu::mmio_write(u64 pa, u64 value, int size) {
  for (const MmioHandler& h : mmio_) {
    if (pa >= h.start && pa < h.end) {
      return h.fn(pa - h.start, value, size, true);
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Memory overcommit statistics + compression.
u64 Mmu::committed_bytes() const {
  u64 total = 0;
  for (const RamPage& pg : ram_pages_) {
    if (pg.state == 1) total += pg.data.size();
    else if (pg.state == 2) total += pg.data.size();  // compressed blob size
  }
  return total;
}

u64 Mmu::resident_pages() const {
  u64 n = 0;
  for (const RamPage& pg : ram_pages_)
    if (pg.state != 0) ++n;
  return n;
}

u64 Mmu::compressed_pages() const {
  u64 n = 0;
  for (const RamPage& pg : ram_pages_)
    if (pg.state == 2) ++n;
  return n;
}

void Mmu::compress_idle_pages() {
  if (!compression_enabled_) return;
  for (RamPage& pg : ram_pages_) {
    if (pg.state != 1) continue;
    // All-zero raw pages become implicit zeros (free).
    bool all_zero = true;
    for (u8 b : pg.data) {
      if (b != 0) { all_zero = false; break; }
    }
    if (all_zero) {
      pg.state = 0;
      pg.data.clear();
      pg.data.shrink_to_fit();
      continue;
    }
    std::vector<u8> blob = compress_page(pg.data.data(), pg.data.size());
    if (!blob.empty()) {
      pg.data = std::move(blob);
      pg.state = 2;
    }
  }
}

void Mmu::decompress_all() {
  for (RamPage& pg : ram_pages_)
    if (pg.state == 2 || pg.state == 3) ensure_raw(pg);
}

// ---- cross-VM page dedup --------------------------------------------------
SharedPageStore& Mmu::page_store() {
  static SharedPageStore store;
  return store;
}

u64 Mmu::shared_pages() const {
  u64 n = 0;
  for (const RamPage& pg : ram_pages_)
    if (pg.state == 3) ++n;
  return n;
}

bool Mmu::dedup_idle_pages() {
  if (!dedup_enabled_) return false;
  bool changed = false;
  SharedPageStore& store = page_store();
  for (RamPage& pg : ram_pages_) {
    if (pg.state != 1) continue;  // only fold private Raw pages
    // Intern the page content; identical pages across VMs share one backing.
    pg.shared = store.intern(pg.data);
    pg.data.clear();
    pg.data.shrink_to_fit();
    pg.state = 3;
    changed = true;
  }
  return changed;
}

// ---- process-wide shared page store --------------------------------------
std::shared_ptr<const std::vector<u8>> SharedPageStore::intern(
    const std::vector<u8>& page) {
  if (page.size() != 4096) {
    // Only full pages are deduplicated; store a private copy for anything else.
    return std::make_shared<const std::vector<u8>>(page);
  }
  // FNV-1a 64 over the page as the bucket hash.
  u64 h = 1469598103934665603ull;
  for (u8 b : page) { h ^= b; h *= 1099511628211ull; }
  std::lock_guard<std::mutex> lock(mutex_);
  auto& bucket = by_hash_[h];
  for (const auto& cand : bucket) {
    if (*cand == page) return cand;  // identical content: share it
  }
  auto fresh = std::make_shared<const std::vector<u8>>(page);
  bucket.push_back(fresh);
  return fresh;
}

u64 SharedPageStore::total_bytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  u64 n = 0;
  for (const auto& kv : by_hash_)
    for (const auto& p : kv.second) n += p->size();
  return n;
}

u64 SharedPageStore::unique_pages() const {
  std::lock_guard<std::mutex> lock(mutex_);
  u64 n = 0;
  for (const auto& kv : by_hash_)
    for (const auto& p : kv.second) (void)p, ++n;
  return n;
}

}  // namespace gt::hyper
