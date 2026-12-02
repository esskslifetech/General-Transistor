// General-Transistor - workload engines
//
// Every workload is a real computation (fixed-point MLP inference, a closed
// loop robot controller with a Kalman filter, a 2D diffusion stencil). The
// engine charges each executed MAC against the transistor fabric, so the
// reported energy/power/throughput come from device physics rather than from
// a lookup table.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gt/core.hpp"

namespace gt {
namespace {

constexpr f64 kPi = 3.14159265358979323846;

inline f64 clampd(f64 v, f64 lo, f64 hi) { return v < lo ? lo : (v > hi ? hi : v); }

struct Rng {
  u64 s;
  explicit Rng(u64 seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  u64 next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  f64 unit() { return (f64)(next() >> 11) * (1.0 / 9007199254740992.0); }
  f64 range(f64 a, f64 b) { return a + (b - a) * unit(); }
};

// ---------------------------------------------------------------------------
// stroke based digit synthesis
// ---------------------------------------------------------------------------
struct P {
  f64 x, y;
};
using Poly = std::vector<P>;
using GlyphSet = std::array<std::vector<Poly>, 10>;

void add_ellipse(Poly& out, f64 cx, f64 cy, f64 rx, f64 ry, int n) {
  for (int i = 0; i <= n; ++i) {
    const f64 a = 2.0 * kPi * (f64)i / (f64)n;
    out.push_back({cx + rx * std::cos(a), cy + ry * std::sin(a)});
  }
}

GlyphSet build_glyphs() {
  GlyphSet g;
  add_ellipse(g[0].emplace_back(), 0.50, 0.52, 0.245, 0.375, 20);

  g[1].push_back({{0.40, 0.24}, {0.51, 0.12}, {0.51, 0.87}});
  g[1].push_back({{0.33, 0.87}, {0.67, 0.87}});

  g[2].push_back({{0.25, 0.30}, {0.31, 0.17}, {0.50, 0.12}, {0.69, 0.19}, {0.70, 0.36},
                  {0.58, 0.51}, {0.26, 0.87}, {0.75, 0.87}});
  g[3].push_back({{0.27, 0.18}, {0.60, 0.14}, {0.70, 0.28}, {0.56, 0.45}, {0.70, 0.56},
                  {0.72, 0.74}, {0.56, 0.87}, {0.25, 0.83}});
  g[4].push_back({{0.63, 0.13}, {0.25, 0.63}, {0.77, 0.63}});
  g[4].push_back({{0.66, 0.13}, {0.66, 0.88}});
  g[5].push_back({{0.72, 0.14}, {0.33, 0.14}, {0.30, 0.44}, {0.52, 0.38}, {0.72, 0.52},
                  {0.72, 0.74}, {0.54, 0.87}, {0.25, 0.81}});
  g[6].push_back({{0.66, 0.16}, {0.44, 0.24}, {0.30, 0.46}, {0.30, 0.72}, {0.46, 0.87},
                  {0.66, 0.80}, {0.70, 0.62}, {0.54, 0.52}, {0.36, 0.59}, {0.30, 0.72}});
  g[7].push_back({{0.25, 0.13}, {0.75, 0.13}, {0.44, 0.88}});
  add_ellipse(g[8].emplace_back(), 0.50, 0.32, 0.205, 0.185, 16);
  add_ellipse(g[8].emplace_back(), 0.50, 0.71, 0.235, 0.175, 16);
  g[9].push_back({{0.70, 0.20}, {0.52, 0.13}, {0.33, 0.22}, {0.30, 0.38}, {0.44, 0.47},
                  {0.64, 0.42}, {0.70, 0.24}, {0.70, 0.88}});
  return g;
}

void stamp(u8* img, int w, int h, f64 cx, f64 cy, f64 r, f64 val) {
  const int x0 = std::max(0, (int)std::floor(cx - r - 1.0));
  const int x1 = std::min(w - 1, (int)std::ceil(cx + r + 1.0));
  const int y0 = std::max(0, (int)std::floor(cy - r - 1.0));
  const int y1 = std::min(h - 1, (int)std::ceil(cy + r + 1.0));
  for (int y = y0; y <= y1; ++y) {
    for (int x = x0; x <= x1; ++x) {
      const f64 dx = x + 0.5 - cx;
      const f64 dy = y + 0.5 - cy;
      const f64 d = std::sqrt(dx * dx + dy * dy);
      f64 cov = clampd(r + 0.5 - d, 0.0, 1.0);
      const u8 v = (u8)clampd(cov * val, 0.0, 255.0);
      if (v > img[y * w + x]) img[y * w + x] = v;
    }
  }
}

void draw_polyline(u8* img, int w, int h, const Poly& pts, f64 r, f64 val) {
  for (std::size_t i = 1; i < pts.size(); ++i) {
    const f64 x0 = pts[i - 1].x, y0 = pts[i - 1].y;
    const f64 x1 = pts[i].x, y1 = pts[i].y;
    const f64 len = std::sqrt((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0));
    const int steps = std::max(1, (int)(len * 3.0));
    for (int s = 0; s <= steps; ++s) {
      const f64 t = (f64)s / (f64)steps;
      stamp(img, w, h, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, val);
    }
  }
}

void render_digit(u8* img, int size, int digit, Rng* rng, bool jitter) {
  std::memset(img, 0, (std::size_t)size * size);
  static const GlyphSet gs = build_glyphs();
  const auto& strokes = gs[(std::size_t)(digit % 10)];

  f64 sx = 1.0, sy = 1.0, ox = 0.0, oy = 0.0, thick = 1.05;
  f64 jx[16][16];
  if (rng) {
    sx = rng->range(0.92, 1.04);
    sy = rng->range(0.92, 1.04);
    ox = rng->range(-1.2, 1.2);
    oy = rng->range(-1.2, 1.2);
    thick = rng->range(0.95, 1.30);
    for (auto& row : jx)
      for (f64& v : row) v = rng->range(-0.6, 0.6);
  } else {
    thick = 1.15;
  }

  const f64 margin = 0.10 * size;
  const f64 span = (f64)size - 2.0 * margin;
  for (std::size_t s = 0; s < strokes.size(); ++s) {
    Poly mapped;
    mapped.reserve(strokes[s].size());
    for (std::size_t i = 0; i < strokes[s].size(); ++i) {
      f64 px = (strokes[s][i].x - 0.5) * sx + 0.5;
      f64 py = (strokes[s][i].y - 0.5) * sy + 0.5;
      f64 x = margin + px * span + ox;
      f64 y = margin + py * span + oy;
      if (rng) {
        x += jx[s % 16][i % 16];
        y += jx[(s + 3) % 16][i % 16];
      }
      mapped.push_back({x, y});
    }
    draw_polyline(img, size, size, mapped, thick, 255.0);
  }
}

// ---------------------------------------------------------------------------
// AI / ML workload: 784-32-10 template network with integer MACs
// ---------------------------------------------------------------------------
class AiWorkload final : public IWorkload {
 public:
  static constexpr int kImg = 28;
  static constexpr int kIn = kImg * kImg;
  static constexpr int kHid = 32;
  static constexpr int kOut = 10;
  static constexpr f64 kMacsPerInference = (f64)(kIn * kHid + kHid * kOut);

  Workload kind() const override { return Workload::Ai; }
  const char* name() const override { return "ai"; }

  void configure(const Params& p) override {
    p_ = p;
    w1_.assign((std::size_t)kHid * kIn, 0);
    energy_.assign(kHid, 1.0);
    u8 tmpl[kIn];
    Rng rng(p.seed * 2654435761ull + 17);

    for (int h = 0; h < kHid; ++h) {
      render_digit(tmpl, kImg, h % kOut, nullptr, false);
      i64 e = 0;
      for (int pxl = 0; pxl < kIn; ++pxl) {
        const f64 w = 2.0 * (f64)tmpl[pxl] * rng.range(0.94, 1.06);
        const i32 wi = (i32)std::lround(w);
        w1_[(std::size_t)h * kIn + pxl] = wi;
        e += (i64)wi * wi;
      }
      energy_[h] = (f64)std::max<i64>(1, e);
    }
    for (f64& v : logits_) v = 0.0;
    std::memset(img_, 0, sizeof(img_));
  }

  void apply_mask(std::vector<SectorState>& sectors, const SectorWindow& win) const override {
    const int cols = p_.sector_cols;
    const int rows = std::max(1, win.count / std::max(1, cols));
    for (int j = 0; j < win.count; ++j) {
      SectorState& s = sectors[(std::size_t)(win.begin + j)];
      const int x = j % cols;
      const int y = j / cols;
      const bool ring = (x < 2 || x >= cols - 2 || y == 0 || y == rows - 1);
      const int blk = ((x / 4) * 3 + (y / 4) * 5) % 5;
      f64 m;
      u8 tag;
      if (ring) {
        m = 0.30;
        tag = 3;
      } else if (blk == 0 || blk == 3) {
        m = 1.00;
        tag = 2;
      } else {
        m = 0.42;
        tag = 1;
      }
      s.mask = clampd(m * demand(), 0.0, 1.0);
      s.tag = tag;
    }
  }

  void step(const WorkloadContext& ctx) override {
    const int batch = (int)clampd(ctx.ops_capacity / kMacsPerInference, 1.0, 32.0);
    Rng rng(p_.seed ^ (ctx.frame * 0x9E3779B97F4A7C15ull) ^ 0xA11CEull);
    i64 macs = 0;
    for (int b = 0; b < batch; ++b) {
      truth_ = (int)((frame_counter_ + (u64)b) % 10u);
      render_digit(img_, kImg, truth_, &rng, true);
      macs += inference();
      ++samples_;
    }
    frame_counter_ += (u64)batch;
    last_macs_ = macs;
    last_batch_ = batch;
  }

  void rasterize(u8* dst, int w, int h) const override {
    std::memset(dst, 0, (std::size_t)w * h);
    // 28x28 digit scaled into the left third of the panel
    const int scale = 1;
    const int dw = kImg * scale;
    const int dh = kImg * scale;
    const int ox = 3, oy = (h - dh) / 2;
    for (int y = 0; y < dh; ++y) {
      for (int x = 0; x < dw; ++x) {
        const int dx = ox + x, dy = oy + y;
        if (dx < 0 || dx >= w || dy < 0 || dy >= h) continue;
        const u8 v = img_[(std::size_t)y * kImg + x];
        if (v) dst[(std::size_t)dy * w + dx] = (u8)(40 + (v * 215) / 255);
      }
    }
    // softmax output confidence bars (square-root scale keeps the
    // low-probability classes visible next to a saturated winner)
    const int bx = 40;
    const int bw = w - bx - 4;
    for (int d = 0; d < kOut; ++d) {
      const int y0 = 1 + d * (h - 2) / kOut;
      const int y1 = y0 + (h - 2) / kOut - 2;  // 1 px gutter keeps classes apart
      const f64 pr = probs_[d];
      const int len = (int)(std::sqrt(pr) * (f64)bw + 0.5);
      const bool win = (d == argmax_);
      for (int y = y0; y <= y1; ++y) {
        for (int x = 0; x < bw; ++x) {
          const int px = bx + x;
          if (px < 0 || px >= w || y < 0 || y >= h) continue;
          u8 v = (u8)(x < len ? (win ? 240 : 150) : 24);
          if (win && x < 2) v = 255;
          dst[(std::size_t)y * w + px] = std::max(dst[(std::size_t)y * w + px], v);
        }
      }
    }
  }

  std::vector<std::pair<std::string, f64>> report() const override {
    std::vector<std::pair<std::string, f64>> r;
    r.push_back({"prediction", (f64)argmax_});
    r.push_back({"confidence", probs_[argmax_]});
    r.push_back({"ground_truth", (f64)truth_});
    r.push_back({"accuracy_pct", samples_ ? 100.0 * (f64)correct_ / (f64)samples_ : 0.0});
    r.push_back({"inferences", (f64)samples_});
    r.push_back({"batch_per_frame", (f64)last_batch_});
    for (int d = 0; d < kOut; ++d) {
      char key[16];
      std::snprintf(key, sizeof(key), "p%d", d);
      r.push_back({key, probs_[d]});
    }
    return r;
  }

  f64 demand() const override { return p_.demand > 0.0 ? p_.demand : 0.55; }
  u64 executed_macs() const override { return (u64)std::max<i64>(0, last_macs_); }
  u64 signature() const override {
    u64 h = 0xCBF29CE484222325ull;
    h = fnv1a(img_, sizeof(img_), h);
    h = fnv1a(probs_, sizeof(probs_), h);
    h = fnv1a(&samples_, sizeof(samples_), h);
    return h ^ (u64)argmax_;
  }

 private:
  i64 inference() {
    i64 acc[kHid];
    i64 eimg = 0;
    for (int p = 0; p < kIn; ++p) eimg += (i64)img_[p] * (i64)img_[p];
    for (int h = 0; h < kHid; ++h) {
      const i32* wrow = &w1_[(std::size_t)h * kIn];
      i64 s = 0;
      for (int p = 0; p < kIn; ++p) s += (i64)img_[p] * (i64)wrow[p];
      acc[h] = s;
    }
    f64 hid[kHid];
    const f64 denom_img = std::sqrt((f64)std::max<i64>(1, eimg));
    for (int h = 0; h < kHid; ++h) {
      // cosine correlation of the input against the unit's template
      const f64 score = (f64)acc[h] / (denom_img * std::sqrt(energy_[h]) + 1e-9);
      hid[h] = clampd((score - 0.52) / 0.46, 0.0, 1.6);
    }
    f64 lg[kOut];
    for (int d = 0; d < kOut; ++d) lg[d] = 0.0;
    for (int h = 0; h < kHid; ++h) lg[h % kOut] += hid[h];
    f64 mx = lg[0];
    for (int d = 1; d < kOut; ++d) mx = std::max(mx, lg[d]);
    f64 sum = 0.0;
    for (int d = 0; d < kOut; ++d) {
      probs_[d] = std::exp((lg[d] - mx) / 0.30);
      sum += probs_[d];
    }
    argmax_ = 0;
    for (int d = 0; d < kOut; ++d) {
      probs_[d] /= sum;
      if (probs_[d] > probs_[argmax_]) argmax_ = d;
    }
    if (argmax_ == truth_) ++correct_;
    return (i64)kMacsPerInference;
  }

  Params p_{};
  std::vector<i32> w1_;
  std::vector<f64> energy_;
  u8 img_[kIn]{};
  f64 probs_[kOut]{};
  f64 logits_[kOut]{};
  int argmax_ = 0;
  int truth_ = 0;
  u64 samples_ = 0;
  u64 correct_ = 0;
  u64 frame_counter_ = 0;
  i64 last_macs_ = 0;
  int last_batch_ = 0;
};

// ---------------------------------------------------------------------------
// Robotics workload: 3 link arm, Kalman filtered sensors, cascaded PID
// ---------------------------------------------------------------------------
class RobotWorkload final : public IWorkload {
 public:
  Workload kind() const override { return Workload::Robot; }
  const char* name() const override { return "robot"; }

  void configure(const Params& p) override {
    p_ = p;
    for (int i = 0; i < 3; ++i) {
      q_[i] = 0.2 * i;
      v_[i] = 0.0;
      qhat_[i] = q_[i];
      pvar_[i] = 0.5;
      integ_[i] = 0.0;
      qd_[i] = q_[i];
    }
    t_ = 0.0;
    err2_ = 0.0;
    steps_ = 0;
    peak_torque_ = 0.0;
    rng_ = Rng(p.seed ^ 0x00B07CAFull);
  }

  void apply_mask(std::vector<SectorState>& sectors, const SectorWindow& win) const override {
    const int cols = p_.sector_cols;
    const int rows = std::max(1, win.count / std::max(1, cols));
    const f64 cx = cols * 0.5, cy = rows * 0.5;
    for (int j = 0; j < win.count; ++j) {
      SectorState& s = sectors[(std::size_t)(win.begin + j)];
      const int x = j % cols;
      const int y = j / cols;
      const f64 d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
      f64 m = std::exp(-d2 / 22.0);
      u8 tag = 0;
      if (m > 0.45) {
        tag = 2;
      } else if (m > 0.12) {
        tag = 1;
      } else {
        m = std::max(m, 0.02);
      }
      s.mask = clampd(m * demand(), 0.0, 1.0);
      s.tag = tag;
    }
    // peripheral sensor / actuator ring along the edge of the owned region
    for (int j = 0; j < win.count; ++j) {
      const int y = j / cols;
      if (y != 0 && y != rows - 1) continue;
      SectorState& s = sectors[(std::size_t)(win.begin + j)];
      s.mask = std::max(s.mask, 0.05 * demand());
      s.tag = s.tag ? s.tag : 3;
    }
  }

  void step(const WorkloadContext& ctx) override {
    const int substeps = 8;
    const f64 h = ctx.dt_s / (f64)substeps;
    // budgeted control rate: the exact slice can only close so many loops
    const f64 loops_capacity = ctx.ops_capacity / 96.0;  // ~96 MACs per control step
    const int loops = (int)clampd(loops_capacity, 1.0, (f64)substeps);
    i64 macs = 0;
    for (int k = 0; k < loops; ++k) {
      t_ += h;
      control_step(h);
      macs += 96;
      ++steps_;
    }
    last_loops_ = loops;
    last_macs_ = macs;
  }

  void rasterize(u8* dst, int w, int h) const override {
    std::memset(dst, 0, (std::size_t)w * h);
    // faint workcell grid
    for (int y = 4; y < h; y += 8)
      for (int x = 2; x < w; x += 8) dst[(std::size_t)y * w + x] = 24;

    // three-link arm anchored on a pedestal
    const f64 base_x = 16.0;
    const f64 base_y = (f64)h - 7.0;
    for (int i = 0; i < 7; ++i) {
      const int py = (int)base_y + 4 + i / 4;
      const int px = (int)base_x - 3 + i;
      if (px >= 0 && px < w && py >= 0 && py < h) dst[(std::size_t)py * w + px] = 80;
    }
    f64 x = base_x, y = base_y, ang = 0.0;
    const f64 len[3] = {34.0, 28.0, 20.0};
    for (int i = 0; i < 3; ++i) {
      ang += q_[i];
      const f64 nx = x + len[i] * std::cos(ang);
      const f64 ny = y - len[i] * std::sin(ang);
      draw_line(dst, w, h, x, y, nx, ny, 1.8, (u8)(200 - i * 25));
      for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
          const int px = (int)std::lround(nx) + dx, py = (int)std::lround(ny) + dy;
          if (px >= 0 && px < w && py >= 0 && py < h && dx * dx + dy * dy <= 4)
            dst[(std::size_t)py * w + px] = (u8)(255 - i * 45);
        }
      x = nx;
      y = ny;
    }

    // tracking error trace against its zero line (right half of the panel)
    const int gx = 106, gw = w - gx - 4;
    const int mid = h / 2;
    for (int px = gx; px < gx + gw; ++px) dst[(std::size_t)mid * w + px] = 46;
    int prev_x = gx, prev_y = mid;
    for (int i = 0; i < kTrace; ++i) {
      const f64 e = clampd(trace_err_[(trace_pos_ + i) % kTrace] * 2.0, -1.0, 1.0);
      const int px = gx + (i * (gw - 1)) / (kTrace - 1);
      const int py = mid - (int)std::lround(e * (f64)(h / 2 - 4));
      draw_line(dst, w, h, (f64)prev_x, (f64)prev_y, (f64)px, (f64)py, 0.8, 215);
      prev_x = px;
      prev_y = py;
    }
  }

  std::vector<std::pair<std::string, f64>> report() const override {
    std::vector<std::pair<std::string, f64>> r;
    r.push_back({"rms_error_deg", steps_ ? std::sqrt(err2_ / (f64)steps_) * 57.29578 : 0.0});
    r.push_back({"peak_torque_nm", peak_torque_});
    r.push_back({"control_hz", 1.0 / (p_.dt_sim_s / 8.0)});
    r.push_back({"steps", (f64)steps_});
    r.push_back({"loops_per_frame", (f64)last_loops_});
    for (int i = 0; i < 3; ++i) {
      char key[16];
      std::snprintf(key, sizeof(key), "q%d_deg", i);
      r.push_back({key, q_[i] * 57.29578});
      std::snprintf(key, sizeof(key), "qd%d_deg", i);
      r.push_back({key, qd_[i] * 57.29578});
    }
    return r;
  }

  f64 demand() const override { return p_.demand > 0.0 ? p_.demand : 0.11; }
  u64 executed_macs() const override { return (u64)std::max<i64>(0, last_macs_); }
  u64 signature() const override {
    u64 h = 0x84222325CBF29CE4ull;
    h = fnv1a(q_, sizeof(q_), h);
    h = fnv1a(v_, sizeof(v_), h);
    h = fnv1a(trace_err_, sizeof(trace_err_), h);
    return h ^ steps_;
  }

 private:
  static constexpr int kTrace = 64;

  static void draw_line(u8* img, int w, int h, f64 x0, f64 y0, f64 x1, f64 y1, f64 r,
                        u8 val) {
    const f64 len = std::sqrt((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0));
    const int steps = std::max(1, (int)(len * 2.0));
    for (int s = 0; s <= steps; ++s) {
      const f64 t = (f64)s / (f64)steps;
      const f64 cx = x0 + (x1 - x0) * t;
      const f64 cy = y0 + (y1 - y0) * t;
      for (int dy = -(int)r; dy <= (int)r; ++dy)
        for (int dx = -(int)r; dx <= (int)r; ++dx) {
          if ((f64)(dx * dx + dy * dy) > r * r) continue;
          const int px = (int)cx + dx, py = (int)cy + dy;
          if (px >= 0 && px < w && py >= 0 && py < h)
            img[(std::size_t)py * w + px] = std::max(img[(std::size_t)py * w + px], val);
        }
    }
  }

  void control_step(f64 h) {
    double tr[3];
    for (int i = 0; i < 3; ++i) {
      const f64 w = 0.9 + 0.25 * i;
      tr[i] = 0.55 * std::sin(w * t_ + 0.8 * i) + 0.12 * std::sin(2.3 * w * t_);
    }
    for (int i = 0; i < 3; ++i) {
      // sensor model + 1D Kalman filter
      const f64 meas = q_[i] + rng_.range(-0.02, 0.02);
      pvar_[i] += 0.004 + 1e-4;
      const f64 k = pvar_[i] / (pvar_[i] + 0.0025);
      qhat_[i] += k * (meas - qhat_[i]);
      pvar_[i] *= (1.0 - k);

      // PID on the filtered state
      const f64 e = tr[i] - qhat_[i];
      integ_[i] = clampd(integ_[i] + e * h, -1.5, 1.5);
      const f64 der = -v_[i];
      const f64 tau = 9.0 * e + 1.2 * integ_[i] + 1.6 * der;
      peak_torque_ = std::max(peak_torque_, std::fabs(tau));

      // plant: inertia, viscous drag, gravity load
      const f64 inertia = 0.09 + 0.03 * i;
      const f64 acc = (tau - 1.4 * v_[i] - 0.9 * std::sin(q_[i])) / inertia;
      v_[i] += acc * h;
      q_[i] += v_[i] * h;
      qd_[i] = tr[i];

      const f64 err = tr[i] - q_[i];
      err2_ += err * err;
    }
    trace_err_[trace_pos_] = (f32)clampd((tr[0] - q_[0]) * 1.4, -0.5, 0.5);
    trace_pos_ = (trace_pos_ + 1) % kTrace;
  }

  Params p_{};
  f64 q_[3]{}, v_[3]{}, qhat_[3]{}, pvar_[3]{}, integ_[3]{}, qd_[3]{};
  f64 t_ = 0.0, err2_ = 0.0, peak_torque_ = 0.0;
  u64 steps_ = 0;
  int last_loops_ = 0;
  i64 last_macs_ = 0;
  Rng rng_{1};
  f32 trace_err_[kTrace]{};
  int trace_pos_ = 0;
};

// ---------------------------------------------------------------------------
// Supercomputing workload: 2D diffusion stencil with a moving source
// ---------------------------------------------------------------------------
class SuperWorkload final : public IWorkload {
 public:
  static constexpr int GX = 90;
  static constexpr int GY = 26;

  Workload kind() const override { return Workload::Super; }
  const char* name() const override { return "super"; }

  void configure(const Params& p) override {
    p_ = p;
    for (int i = 0; i < GX * GY; ++i) {
      a_[i] = 0.0;
      b_[i] = 0.0;
    }
    t_ = 0.0;
    elapsed_s_ = 0.0;
    iters_ = 0;
    residual_ = 0.0;
    last_iters_ = 0;
    last_macs_ = 0;
    // two initial plumes
    add_source(0.35, 0.5, 3.5, 8.0);
    add_source(0.7, 0.35, 2.5, 5.0);
  }

  void apply_mask(std::vector<SectorState>& sectors, const SectorWindow& win) const override {
    const int cols = p_.sector_cols;
    for (int j = 0; j < win.count; ++j) {
      SectorState& s = sectors[(std::size_t)(win.begin + j)];
      const int x = j % cols;
      const int y = j / cols;
      f64 m = 0.82 + 0.18 * std::sin(0.55 * x + 0.31 * y);
      u8 tag = 2;
      if (x < 3) {
        m *= 0.35;
        tag = 3;
      } else if ((x / 5 + y / 3) % 7 == 0) {
        m *= 0.55;
        tag = 1;
      }
      s.mask = clampd(m * demand(), 0.0, 1.0);
      s.tag = tag;
    }
  }

  void step(const WorkloadContext& ctx) override {
    const f64 per_iter = 9.0 * (f64)(GX * GY);
    const int iters = (int)clampd(ctx.ops_capacity / per_iter, 1.0, 256.0);
    const f64 dt = 0.11;
    elapsed_s_ += ctx.dt_s;  // engine time, not the stencil's domain time
    f64 max_change = 0.0;
    for (int it = 0; it < iters; ++it) {
      t_ += 0.004;
      step_once(dt, max_change);
      ++iters_;
    }
    residual_ = max_change;
    last_iters_ = iters;
    last_macs_ = (i64)(per_iter * (f64)iters);
  }

  void rasterize(u8* dst, int w, int h) const override {
    std::memset(dst, 0, (std::size_t)w * h);
    f64 mx = 1e-9;
    for (int i = 0; i < GX * GY; ++i) mx = std::max(mx, a_[i]);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const int gx = x * GX / w;
        const int gy = y * GY / h;
        const f64 v = a_[(std::size_t)gy * GX + gx] / mx;
        dst[(std::size_t)y * w + x] = (u8)clampd(std::pow(v, 0.55) * 255.0, 0.0, 255.0);
      }
    }
  }

  std::vector<std::pair<std::string, f64>> report() const override {
    f64 mx = 0.0, sum = 0.0;
    for (int i = 0; i < GX * GY; ++i) {
      mx = std::max(mx, a_[i]);
      sum += a_[i];
    }
    std::vector<std::pair<std::string, f64>> r;
    r.push_back({"field_max", mx});
    r.push_back({"field_mean", sum / (f64)(GX * GY)});
    r.push_back({"residual", residual_});
    r.push_back({"iterations_total", (f64)iters_});
    r.push_back({"iterations_per_frame", (f64)last_iters_});
    r.push_back({"grid_points", (f64)(GX * GY)});
    r.push_back({"sim_time_s", elapsed_s_});
    r.push_back({"domain_time_s", t_});
    return r;
  }

  f64 demand() const override { return p_.demand > 0.0 ? p_.demand : 0.86; }
  u64 executed_macs() const override { return (u64)std::max<i64>(0, last_macs_); }
  u64 signature() const override {
    u64 acc = 0;
    for (int i = 0; i < GX * GY; ++i) {
      const i64 q = (i64)std::llround(a_[i] * 4096.0);
      acc ^= fnv1a(&q, sizeof(q), 0x100000001B3ull);
      acc = (acc << 7) | (acc >> 57);
    }
    return acc ^ (u64)iters_;
  }

 private:
  void add_source(f64 fx, f64 fy, f64 sigma, f64 amp) {
    for (int y = 0; y < GY; ++y)
      for (int x = 0; x < GX; ++x) {
        const f64 dx = (f64)x - fx * GX;
        const f64 dy = (f64)y - fy * GY;
        a_[(std::size_t)y * GX + x] += amp * std::exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
      }
  }

  void step_once(f64 dt, f64& max_change) {
    const f64 k = 0.55;
    const f64 sx = GX * (0.5 + 0.30 * std::sin(t_ * 1.7));
    const f64 sy = GY * (0.5 + 0.28 * std::cos(t_ * 1.13));
    for (int y = 1; y < GY - 1; ++y) {
      for (int x = 1; x < GX - 1; ++x) {
        const std::size_t i = (std::size_t)y * GX + x;
        const f64 lap = a_[i - 1] + a_[i + 1] + a_[i - GX] + a_[i + GX] - 4.0 * a_[i];
        const f64 dx = (f64)x - sx;
        const f64 dy = (f64)y - sy;
        const f64 src = 26.0 * std::exp(-(dx * dx + dy * dy) / 26.0);
        const f64 next = a_[i] + dt * (k * lap - 0.05 * a_[i]) + dt * src * 0.9;
        b_[i] = next < 0.0 ? 0.0 : next;
        max_change = std::max(max_change, std::fabs(next - a_[i]));
      }
    }
    for (int x = 0; x < GX; ++x) {
      b_[x] = 0.0;
      b_[(std::size_t)(GY - 1) * GX + x] = 0.0;
    }
    for (int y = 0; y < GY; ++y) {
      b_[(std::size_t)y * GX] = 0.0;
      b_[(std::size_t)y * GX + GX - 1] = 0.0;
    }
    std::swap(a_, b_);
  }

  Params p_{};
  f64 a_[GX * GY]{}, b_[GX * GY]{};
  f64 t_ = 0.0;
  f64 elapsed_s_ = 0.0;
  f64 residual_ = 0.0;
  u64 iters_ = 0;
  int last_iters_ = 0;
  i64 last_macs_ = 0;
};

// ---------------------------------------------------------------------------
// Full-system pattern engine
//
// The pattern is a real mathematical field with its own update rule.  The
// system model turns the pattern's arithmetic intensity into a roofline over
// compute, aggregate memory bandwidth and mesh NoC bandwidth, then charges the
// executed sample against the fabric.  There is no operating system in the
// loop: the pattern runtime is bare metal.
// ---------------------------------------------------------------------------
class PatternWorkload final : public IWorkload {
 public:
  Workload kind() const override { return Workload::Pattern; }
  const char* name() const override { return "pattern"; }

  void configure(const Params& p) override {
    p_ = p;
    pattern_ = (int)clampd((f64)p.pattern, 0.0, 5.0);
    n_ = std::max(8, std::min(256, p.pattern_size));
    if (pattern_ == (int)PatternKind::Fft) {
      int n = 8;
      while (n < n_) n <<= 1;
      n_ = n;
    }
    const std::size_t cells = (std::size_t)n_ * (std::size_t)n_;
    a_.assign(cells, 0.0);
    b_.assign(cells, 0.0);
    c_.assign(cells, 0.0);
    d_.assign(cells, 0.0);
    intensity_.assign(cells, 0.0);
    ca_.assign(cells, 0);
    ca_next_.assign(cells, 0);
    re_.assign(cells, 0.0);
    im_.assign(cells, 0.0);
    A_.assign(cells, 0.0);
    B_.assign(cells, 0.0);
    C_.assign(cells, 0.0);
    off_.clear();
    adj_.clear();
    frontier_.clear();
    next_frontier_.clear();
    visited_.clear();
    dist_.clear();

    seed_ = p.seed ? p.seed : 0x9E3779B97F4A7C15ull;
    elapsed_s_ = 0.0;
    domain_time_ = 0.0;
    residual_ = 0.0;
    total_macs_ = 0.0;
    last_macs_ = 0.0;
    iterations_ = 0;
    generation_ = 0;
    tile_index_ = 0;
    stage_ = 0;
    butterflies_ = 0;
    system_mac_s_ = 0.0;
    compute_util_ = 0.0;
    mem_util_ = 0.0;
    noc_util_ = 0.0;
    stall_frac_ = 0.0;
    traffic_bytes_ = 0.0;
    arithmetic_intensity_ = 1.0;
    noc_intensity_ = 1.0;

    init_pattern();
    set_traits();
    update_intensity();
  }

  void apply_mask(std::vector<SectorState>& sectors,
                  const SectorWindow& win) const override {
    const int cols = std::max(1, p_.sector_cols);
    const int rows = std::max(1, p_.sector_rows);
    for (int j = 0; j < win.count; ++j) {
      SectorState& s = sectors[(std::size_t)(win.begin + j)];
      const int x = j % cols;
      const int y = j / cols;
      const int px = std::min(n_ - 1, x * n_ / cols);
      const int py = std::min(n_ - 1, y * n_ / rows);
      const f64 v = intensity_[(std::size_t)py * (std::size_t)n_ + (std::size_t)px];
      s.mask = std::isfinite(v) ? clampd(v * demand(), 0.0, 1.0) : 0.0;
      s.tag = pattern_tag();
    }
  }

  void step(const WorkloadContext& ctx) override {
    const f64 dt = std::max(1e-12, ctx.dt_s);
    const f64 compute_limit = std::max(0.0, ctx.ops_capacity / dt);
    const f64 mem_limit =
        std::max(0.0, p_.mem_bw_gbs) * 1e9 * arithmetic_intensity_;
    const f64 noc_limit =
        std::max(0.0, p_.noc_bw_gbs) * 1e9 * noc_intensity_;

    f64 raw = compute_limit;
    if (mem_limit > 0.0) raw = std::min(raw, mem_limit);
    if (noc_limit > 0.0) raw = std::min(raw, noc_limit);

    const f64 latency_cycles =
        std::max(0.0, p_.mem_latency_ns) * 1e-9 * std::max(0.0, ctx.clock_hz);
    const f64 parallelism =
        std::max(1.0, (f64)p_.cores * std::max(0.1, p_.ipc));
    const f64 latency_eff = 1.0 / (1.0 + latency_cycles / parallelism);
    const f64 core_eff =
        1.0 - 0.5 / std::sqrt((f64)std::max(1, p_.cores));

    system_mac_s_ = raw * latency_eff * core_eff;
    compute_util_ = compute_limit > 0.0
                        ? std::min(1.0, system_mac_s_ / compute_limit)
                        : 0.0;
    mem_util_ = mem_limit > 0.0
                    ? std::min(1.0, system_mac_s_ / mem_limit)
                    : 0.0;
    noc_util_ = noc_limit > 0.0
                    ? std::min(1.0, system_mac_s_ / noc_limit)
                    : 0.0;
    stall_frac_ = clampd(1.0 - compute_util_, 0.0, 1.0);

    const f64 budget =
        std::min(std::max(0.0, ctx.ops_capacity), system_mac_s_ * dt);

    switch (pattern_) {
      case (int)PatternKind::Wave:
        run_wave(budget);
        break;
      case (int)PatternKind::Diffusion:
        run_diffusion(budget);
        break;
      case (int)PatternKind::Graph:
        run_graph(budget);
        break;
      case (int)PatternKind::Tensor:
        run_tensor(budget);
        break;
      case (int)PatternKind::Cellular:
        run_cellular(budget);
        break;
      case (int)PatternKind::Fft:
      default:
        run_fft(budget);
        break;
    }

    total_macs_ += last_macs_;
    ++iterations_;
    elapsed_s_ += dt;
    update_intensity();
  }

  void rasterize(u8* dst, int w, int h) const override {
    std::memset(dst, 0, (std::size_t)w * (std::size_t)h);
    f64 mx = 1e-9;
    for (f64 v : intensity_) mx = std::max(mx, v);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const int gx = std::min(n_ - 1, x * n_ / std::max(1, w));
        const int gy = std::min(n_ - 1, y * n_ / std::max(1, h));
        const f64 v = intensity_[(std::size_t)gy * (std::size_t)n_ +
                                 (std::size_t)gx] / mx;
        dst[(std::size_t)y * (std::size_t)w + (std::size_t)x] =
            (u8)clampd(std::sqrt(clampd(v, 0.0, 1.0)) * 255.0, 0.0, 255.0);
      }
    }
  }

  std::vector<std::pair<std::string, f64>> report() const override {
    std::vector<std::pair<std::string, f64>> r;
    r.push_back({"pattern", (f64)pattern_});
    r.push_back({"pattern_size", (f64)n_});
    r.push_back({"cores", (f64)p_.cores});
    r.push_back({"ipc", p_.ipc});
    r.push_back({"system_mac_s", system_mac_s_});
    r.push_back({"compute_util", compute_util_});
    r.push_back({"memory_util", mem_util_});
    r.push_back({"noc_util", noc_util_});
    r.push_back({"stall_frac", stall_frac_});
    r.push_back({"arithmetic_intensity", arithmetic_intensity_});
    r.push_back({"executed_macs", total_macs_});
    r.push_back({"iterations", (f64)iterations_});
    r.push_back({"sim_time_s", elapsed_s_});
    r.push_back({"domain_time_s", domain_time_});

    if (pattern_ == (int)PatternKind::Wave) {
      f64 mx = 0.0, energy = 0.0;
      for (f64 v : a_) {
        mx = std::max(mx, std::fabs(v));
        energy += v * v;
      }
      r.push_back({"amplitude", mx});
      r.push_back({"energy", energy});
      r.push_back({"residual", residual_});
      r.push_back({"cfl", 0.08});
    } else if (pattern_ == (int)PatternKind::Diffusion) {
      f64 mx = 0.0, sum = 0.0;
      for (f64 v : b_) {
        mx = std::max(mx, v);
        sum += v;
      }
      r.push_back({"field_max", mx});
      r.push_back({"field_mean", sum / (f64)std::max<std::size_t>(1, b_.size())});
      r.push_back({"residual", residual_});
      r.push_back({"reaction_rate", 0.035});
    } else if (pattern_ == (int)PatternKind::Graph) {
      r.push_back({"frontier", (f64)frontier_.size()});
      r.push_back({"visited", (f64)visited_count_});
      r.push_back({"graph_nodes", (f64)(n_ * n_)});
      r.push_back({"graph_edges", (f64)adj_.size()});
      r.push_back({"diameter", (f64)diameter_});
      r.push_back({"traffic_bytes", traffic_bytes_});
    } else if (pattern_ == (int)PatternKind::Tensor) {
      const f64 tile_macs =
          (f64)block_ * (f64)block_ * (f64)block_;
      const f64 tiles = (f64)tiles_total_;
      r.push_back({"tiles_done", (f64)tile_index_});
      r.push_back({"tiles_total", tiles});
      r.push_back({"tile_macs", tile_macs});
      r.push_back({"gflops", system_mac_s_ * 2.0 / 1e9});
      r.push_back({"residual", residual_});
    } else if (pattern_ == (int)PatternKind::Cellular) {
      f64 live = 0.0, entropy = 0.0;
      f64 hist[8] = {};
      for (u8 v : ca_) {
        ++hist[v & 7u];
        if ((v & 7u) >= 4u) live += 1.0;
      }
      const f64 total = (f64)std::max<std::size_t>(1, ca_.size());
      for (f64 h : hist) {
        const f64 p = h / total;
        if (p > 0.0) entropy -= p * std::log2(p);
      }
      r.push_back({"live_cells", live});
      r.push_back({"entropy", entropy});
      r.push_back({"generation", (f64)generation_});
      r.push_back({"rule", (f64)rule_});
    } else {
      f64 energy = 0.0;
      for (std::size_t i = 0; i < re_.size(); ++i)
        energy += re_[i] * re_[i] + im_[i] * im_[i];
      r.push_back({"spectral_energy", energy});
      r.push_back({"butterflies", butterflies_});
      r.push_back({"stages_done", (f64)stage_});
      r.push_back({"stages_total", (f64)fft_stages_});
    }
    return r;
  }

  f64 demand() const override {
    return p_.demand > 0.0 ? p_.demand : 0.82;
  }
  u64 executed_macs() const override {
    return (u64)std::max<f64>(0.0, std::floor(last_macs_ + 0.5));
  }
  f64 achieved_mac_s() const override { return system_mac_s_; }

  u64 signature() const override {
    u64 h = 0xCBF29CE484222325ull;
    for (f64 v : intensity_) {
      const i64 q = (i64)std::llround(v * 4096.0);
      h = fnv1a(&q, sizeof(q), h);
    }
    h = fnv1a(&total_macs_, sizeof(total_macs_), h);
    h = fnv1a(&generation_, sizeof(generation_), h);
    return h;
  }

 private:
  // Keep one frame bounded regardless of how large the pattern domain grows.
  // The analytic fabric can retire an astronomical MAC budget, but a real host
  // only has milliseconds per frame; this cap is the bridge between the two.
  static constexpr f64 kMaxCellUpdates = 262144.0;

  int capped_iters(f64 budget, f64 per_iter, f64 cells, int max_iters) const {
    if (max_iters < 1) return 0;
    const f64 by_budget = budget / std::max(1e-9, per_iter);
    const f64 by_cells = cells > 0.0 ? kMaxCellUpdates / cells : (f64)max_iters;
    return (int)clampd(std::min(by_budget, by_cells), 1.0, (f64)max_iters);
  }

  u8 pattern_tag() const {
    switch (pattern_) {
      case (int)PatternKind::Graph:
        return 1;
      case (int)PatternKind::Tensor:
        return 2;
      case (int)PatternKind::Fft:
        return 3;
      default:
        return 2;
    }
  }

  void set_traits() {
    switch (pattern_) {
      case (int)PatternKind::Wave:
        arithmetic_intensity_ = 6.0;
        noc_intensity_ = 2.0;
        break;
      case (int)PatternKind::Diffusion:
        arithmetic_intensity_ = 10.0;
        noc_intensity_ = 3.0;
        break;
      case (int)PatternKind::Graph:
        arithmetic_intensity_ = 0.5;
        noc_intensity_ = 0.25;
        break;
      case (int)PatternKind::Tensor:
        arithmetic_intensity_ = 32.0;
        noc_intensity_ = 8.0;
        break;
      case (int)PatternKind::Cellular:
        arithmetic_intensity_ = 12.0;
        noc_intensity_ = 4.0;
        break;
      case (int)PatternKind::Fft:
      default:
        arithmetic_intensity_ = 16.0;
        noc_intensity_ = 6.0;
        break;
    }
  }

  void init_pattern() {
    Rng rng(seed_);
    const int n = n_;
    if (pattern_ == (int)PatternKind::Wave) {
      for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
          const f64 dx = (f64)x - 0.35 * n;
          const f64 dy = (f64)y - 0.45 * n;
          const f64 dx2 = (f64)x - 0.68 * n;
          const f64 dy2 = (f64)y - 0.55 * n;
          const f64 v = 2.2 * std::exp(-(dx * dx + dy * dy) / 28.0) -
                        1.6 * std::exp(-(dx2 * dx2 + dy2 * dy2) / 20.0);
          a_[(std::size_t)y * n + x] = v;
          b_[(std::size_t)y * n + x] = v;
        }
      }
    } else if (pattern_ == (int)PatternKind::Diffusion) {
      for (std::size_t i = 0; i < a_.size(); ++i) a_[i] = 1.0;
      for (int s = 0; s < 8; ++s) {
        const int cx = 8 + (int)(rng.next() % (u64)std::max(1, n - 16));
        const int cy = 8 + (int)(rng.next() % (u64)std::max(1, n - 16));
        for (int y = -3; y <= 3; ++y)
          for (int x = -3; x <= 3; ++x) {
            const int px = cx + x, py = cy + y;
            if (px < 0 || py < 0 || px >= n || py >= n) continue;
            if (x * x + y * y <= 9)
              b_[(std::size_t)py * n + px] = 1.0;
          }
      }
    } else if (pattern_ == (int)PatternKind::Graph) {
      const int nodes = n * n;
      const int degree = 4;
      off_.assign((std::size_t)nodes + 1, 0);
      adj_.assign((std::size_t)nodes * degree, 0);
      for (int i = 0; i < nodes; ++i) {
        off_[(std::size_t)i] = i * degree;
        for (int d = 0; d < degree; ++d)
          adj_[(std::size_t)i * degree + d] =
              (int)(rng.next() % (u64)nodes);
      }
      off_[(std::size_t)nodes] = nodes * degree;
      visited_.assign((std::size_t)nodes, 0);
      dist_.assign((std::size_t)nodes, 0);
      frontier_.push_back(0);
      visited_[0] = 1;
      visited_count_ = 1;
      diameter_ = 0;
    } else if (pattern_ == (int)PatternKind::Tensor) {
      block_ = std::max(4, n / 4);
      while (block_ > 4 && (n % block_) != 0) block_ /= 2;
      tiles_per_side_ = std::max(1, n / block_);
      tiles_total_ = tiles_per_side_ * tiles_per_side_ * tiles_per_side_;
      for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
          const std::size_t i = (std::size_t)y * n + x;
          A_[i] = std::sin(0.17 * x + 0.11 * y);
          B_[i] = std::cos(0.13 * x - 0.19 * y);
          C_[i] = 0.0;
        }
      }
    } else if (pattern_ == (int)PatternKind::Cellular) {
      for (std::size_t i = 0; i < ca_.size(); ++i)
        ca_[i] = (u8)(rng.next() & 7u);
      rule_ = (int)(seed_ % 7ull) + 1;
    } else {
      const int total = n * n;
      for (int i = 0; i < total; ++i) {
        const f64 x = (f64)(i % n) / (f64)std::max(1, n - 1);
        const f64 y = (f64)(i / n) / (f64)std::max(1, n - 1);
        re_[(std::size_t)i] =
            std::sin(6.0 * kPi * x) + 0.5 * std::cos(4.0 * kPi * y) +
            0.25 * std::sin(9.0 * kPi * (x + y));
        im_[(std::size_t)i] = 0.0;
      }
      fft_stages_ = 0;
      while ((1 << fft_stages_) < total) ++fft_stages_;
      // bit-reversal permutation
      for (int i = 1, j = 0; i < total; ++i) {
        int bit = total >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
          std::swap(re_[(std::size_t)i], re_[(std::size_t)j]);
          std::swap(im_[(std::size_t)i], im_[(std::size_t)j]);
        }
      }
    }
  }

  void update_intensity() {
    const int n = n_;
    const std::size_t cells = intensity_.size();
    f64 mx = 1e-12;
    if (pattern_ == (int)PatternKind::Wave) {
      for (f64 v : a_) mx = std::max(mx, std::fabs(v));
      for (std::size_t i = 0; i < cells; ++i)
        intensity_[i] = std::sqrt(std::fabs(a_[i]) / mx);
    } else if (pattern_ == (int)PatternKind::Diffusion) {
      for (f64 v : b_) mx = std::max(mx, v);
      for (std::size_t i = 0; i < cells; ++i)
        intensity_[i] = clampd(b_[i] / mx, 0.0, 1.0);
    } else if (pattern_ == (int)PatternKind::Graph) {
      std::fill(intensity_.begin(), intensity_.end(), 0.0);
      for (int i = 0; i < n * n; ++i) {
        if (visited_[(std::size_t)i]) {
          const int x = i % n, y = i / n;
          const f64 d = (f64)dist_[(std::size_t)i];
          intensity_[(std::size_t)y * n + x] =
              clampd(0.35 + 0.65 / (1.0 + d), 0.0, 1.0);
        }
      }
      for (int node : frontier_) {
        const int x = node % n, y = node / n;
        intensity_[(std::size_t)y * n + x] = 1.0;
      }
    } else if (pattern_ == (int)PatternKind::Tensor) {
      for (f64 v : C_) mx = std::max(mx, std::fabs(v));
      for (std::size_t i = 0; i < cells; ++i)
        intensity_[i] = std::sqrt(std::fabs(C_[i]) / mx);
    } else if (pattern_ == (int)PatternKind::Cellular) {
      for (std::size_t i = 0; i < cells; ++i)
        intensity_[i] = (f64)(ca_[i] & 7u) / 7.0;
    } else {
      for (std::size_t i = 0; i < cells; ++i)
        mx = std::max(mx, std::sqrt(re_[i] * re_[i] + im_[i] * im_[i]));
      for (std::size_t i = 0; i < cells; ++i) {
        const f64 m = std::sqrt(re_[i] * re_[i] + im_[i] * im_[i]);
        intensity_[i] = std::sqrt(clampd(m / mx, 0.0, 1.0));
      }
    }
    for (f64& v : intensity_)
      if (!std::isfinite(v)) v = 0.0;
  }

  void run_wave(f64 budget) {
    const f64 per_iter = (f64)n_ * (f64)n_ * 5.0;
    const int iters = capped_iters(budget, per_iter, (f64)n_ * (f64)n_, 64);
    for (int it = 0; it < iters; ++it) step_wave();
    last_macs_ = per_iter * (f64)iters;
    domain_time_ += 0.004 * (f64)iters;
  }

  void step_wave() {
    const int n = n_;
    const f64 sx = n * (0.5 + 0.28 * std::sin(domain_time_ * 1.7));
    const f64 sy = n * (0.5 + 0.24 * std::cos(domain_time_ * 1.13));
    // the Gaussian source is negligible beyond three sigma; evaluating it only
    // inside that window removes thousands of exp() calls per frame
    const int x0 = std::max(1, (int)std::floor(sx - 9.0));
    const int x1 = std::min(n - 2, (int)std::ceil(sx + 9.0));
    const int y0 = std::max(1, (int)std::floor(sy - 9.0));
    const int y1 = std::min(n - 2, (int)std::ceil(sy + 9.0));
    f64 max_change = 0.0;
    std::fill(c_.begin(), c_.end(), 0.0);
    for (int y = 1; y < n - 1; ++y) {
      for (int x = 1; x < n - 1; ++x) {
        const std::size_t i = (std::size_t)y * n + x;
        const f64 lap = a_[i - 1] + a_[i + 1] + a_[i - (std::size_t)n] +
                        a_[i + (std::size_t)n] - 4.0 * a_[i];
        f64 src = 0.0;
        if (x >= x0 && x <= x1 && y >= y0 && y <= y1) {
          const f64 dx = (f64)x - sx, dy = (f64)y - sy;
          src = 2.4 * std::exp(-(dx * dx + dy * dy) / 18.0);
        }
        const f64 next = 2.0 * a_[i] - b_[i] + 0.08 * lap -
                         0.002 * (a_[i] - b_[i]) + 0.02 * src;
        c_[i] = next;
        max_change = std::max(max_change, std::fabs(next - a_[i]));
      }
    }
    residual_ = max_change;
    std::swap(b_, a_);
    std::swap(a_, c_);
    domain_time_ += 0.004;
  }

  void run_diffusion(f64 budget) {
    const f64 per_iter = (f64)n_ * (f64)n_ * 12.0;
    const int iters = capped_iters(budget, per_iter, (f64)n_ * (f64)n_, 32);
    for (int it = 0; it < iters; ++it) step_diffusion();
    last_macs_ = per_iter * (f64)iters;
    domain_time_ += 0.004 * (f64)iters;
  }

  void step_diffusion() {
    const int n = n_;
    const f64 du = 0.16, dv = 0.08, f = 0.035, k = 0.065;
    f64 max_change = 0.0;
    for (int y = 1; y < n - 1; ++y) {
      for (int x = 1; x < n - 1; ++x) {
        const std::size_t i = (std::size_t)y * n + x;
        const f64 u = a_[i], v = b_[i];
        const f64 lapu = a_[i - 1] + a_[i + 1] + a_[i - (std::size_t)n] +
                         a_[i + (std::size_t)n] - 4.0 * u;
        const f64 lapv = b_[i - 1] + b_[i + 1] + b_[i - (std::size_t)n] +
                         b_[i + (std::size_t)n] - 4.0 * v;
        const f64 uvv = u * v * v;
        const f64 nu = clampd(u + du * lapu - uvv + f * (1.0 - u), 0.0, 1.0);
        const f64 nv = clampd(v + dv * lapv + uvv - (f + k) * v, 0.0, 1.0);
        c_[i] = nu;
        d_[i] = nv;
        max_change = std::max(max_change, std::fabs(nu - u) + std::fabs(nv - v));
      }
    }
    residual_ = max_change;
    std::swap(a_, c_);
    std::swap(b_, d_);
    domain_time_ += 0.004;
  }

  void run_graph(f64 budget) {
    const int nodes = n_ * n_;
    const f64 per_step = (f64)nodes * 0.5;
    const int steps = capped_iters(budget, std::max(1.0, per_step),
                                   (f64)std::max(1, nodes), 8);
    f64 macs = 0.0;
    for (int s = 0; s < steps; ++s) macs += (f64)step_graph();
    last_macs_ = std::max(1.0, macs);
    domain_time_ += (f64)steps;
  }

  f64 step_graph() {
    next_frontier_.clear();
    i64 scanned = 0;
    for (int node : frontier_) {
      for (int e = off_[(std::size_t)node];
           e < off_[(std::size_t)node + 1]; ++e) {
        ++scanned;
        const int v = adj_[(std::size_t)e];
        if (!visited_[(std::size_t)v]) {
          visited_[(std::size_t)v] = 1;
          dist_[(std::size_t)v] = dist_[(std::size_t)node] + 1;
          diameter_ = std::max(diameter_, dist_[(std::size_t)v]);
          ++visited_count_;
          next_frontier_.push_back(v);
        }
      }
    }
    frontier_.swap(next_frontier_);
    traffic_bytes_ += (f64)scanned * 12.0;
    if (frontier_.empty()) {
      // restart the traversal to keep the machine busy; a real graph engine
      // would move to the next root, which is what this does.
      ++generation_;
      std::fill(visited_.begin(), visited_.end(), 0);
      std::fill(dist_.begin(), dist_.end(), 0);
      const int root = (int)((seed_ + generation_ * 2654435761ull) %
                             (u64)std::max(1, n_ * n_));
      frontier_.push_back(root);
      visited_[(std::size_t)root] = 1;
      visited_count_ = 1;
      diameter_ = 0;
    }
    return (f64)std::max<i64>(1, scanned);
  }

  void run_tensor(f64 budget) {
    const f64 tile_macs =
        (f64)block_ * (f64)block_ * (f64)block_;
    const int max_tiles =
        (int)clampd(kMaxCellUpdates / std::max(1.0, tile_macs), 1.0, 8.0);
    const int tiles = (int)clampd(budget / tile_macs, 1.0, (f64)max_tiles);
    for (int t = 0; t < tiles; ++t) step_tensor_tile();
    last_macs_ = tile_macs * (f64)tiles;
    domain_time_ += (f64)tiles;
  }

  void step_tensor_tile() {
    const int n = n_;
    const int side = tiles_per_side_;
    if (tile_index_ % (u64)std::max(1, tiles_total_) == 0)
      std::fill(C_.begin(), C_.end(), 0.0);
    const int tile = (int)(tile_index_ % (u64)std::max(1, tiles_total_));
    ++tile_index_;
    const int tk = tile % side;
    const int tj = (tile / side) % side;
    const int ti = tile / (side * side);
    f64 max_change = 0.0;
    for (int i = 0; i < block_; ++i) {
      for (int j = 0; j < block_; ++j) {
        const std::size_t ci =
            (std::size_t)(ti * block_ + i) * n + (tj * block_ + j);
        f64 acc = C_[ci];
        for (int k = 0; k < block_; ++k) {
          const std::size_t ai =
              (std::size_t)(ti * block_ + i) * n + (tk * block_ + k);
          const std::size_t bi =
              (std::size_t)(tk * block_ + k) * n + (tj * block_ + j);
          acc += A_[ai] * B_[bi];
        }
        C_[ci] = acc;
        max_change = std::max(max_change, std::fabs(acc));
      }
    }
    residual_ = max_change;
  }

  void run_cellular(f64 budget) {
    const f64 per_iter = (f64)n_ * (f64)n_ * 9.0;
    const int iters = capped_iters(budget, per_iter, (f64)n_ * (f64)n_, 32);
    for (int it = 0; it < iters; ++it) step_cellular();
    last_macs_ = per_iter * (f64)iters;
    domain_time_ += (f64)iters;
  }

  void step_cellular() {
    const int n = n_;
    const int gen5 = (int)(generation_ % 5ull);
    for (int y = 0; y < n; ++y) {
      const int ym = y == 0 ? n - 1 : y - 1;
      const int yp = y == n - 1 ? 0 : y + 1;
      const std::size_t row = (std::size_t)y * n;
      const std::size_t rowm = (std::size_t)ym * n;
      const std::size_t rowp = (std::size_t)yp * n;
      for (int x = 0; x < n; ++x) {
        const int xm = x == 0 ? n - 1 : x - 1;
        const int xp = x == n - 1 ? 0 : x + 1;
        const int sum = (int)ca_[rowm + xm] + (int)ca_[rowm + x] +
                        (int)ca_[rowm + xp] + (int)ca_[row + xm] +
                        (int)ca_[row + xp] + (int)ca_[rowp + xm] +
                        (int)ca_[rowp + x] + (int)ca_[rowp + xp];
        const int next = ((int)ca_[row + x] + (sum % 3) + gen5 + rule_) & 7;
        ca_next_[row + x] = (u8)next;
      }
    }
    ca_.swap(ca_next_);
    ++generation_;
  }

  void run_fft(f64 budget) {
    const int total = n_ * n_;
    const f64 per_stage = (f64)(total / 2) * 10.0;
    const int stages = capped_iters(budget, std::max(1.0, per_stage),
                                    (f64)std::max(1, total / 2), fft_stages_);
    for (int s = 0; s < stages; ++s) step_fft_stage();
    last_macs_ = per_stage * (f64)stages;
    domain_time_ += (f64)stages;
  }

  void step_fft_stage() {
    const int total = n_ * n_;
    if (stage_ >= fft_stages_) {
      // A forward transform without normalization grows by N every pass and
      // eventually overflows.  Normalize the finished spectrum to unit L2
      // before starting the next pass, then perturb it so the machine keeps
      // producing a live spectrum instead of freezing on a finished FFT.
      const f64 norm = 1.0 / std::sqrt((f64)std::max(1, total));
      for (int i = 0; i < total; ++i) {
        re_[(std::size_t)i] *= norm;
        im_[(std::size_t)i] *= norm;
      }
      stage_ = 0;
      Rng rng(seed_ ^ (u64)generation_ ^ (u64)total_macs_);
      for (int i = 0; i < total; ++i)
        re_[(std::size_t)i] += 0.01 * (rng.unit() - 0.5);
      ++generation_;
    }
    const int len = 1 << (stage_ + 1);
    const int half = len >> 1;
    const f64 ang = -2.0 * kPi / (f64)len;
    for (int i = 0; i < total; i += len) {
      for (int j = 0; j < half; ++j) {
        const f64 wr = std::cos(ang * (f64)j);
        const f64 wi = std::sin(ang * (f64)j);
        const std::size_t a = (std::size_t)(i + j);
        const std::size_t b = (std::size_t)(i + j + half);
        const f64 ur = re_[a], ui = im_[a];
        const f64 vr = re_[b] * wr - im_[b] * wi;
        const f64 vi = re_[b] * wi + im_[b] * wr;
        re_[a] = ur + vr;
        im_[a] = ui + vi;
        re_[b] = ur - vr;
        im_[b] = ui - vi;
      }
    }
    ++stage_;
    butterflies_ += (u64)(total / 2);
    residual_ = 0.0;
  }

  Params p_{};
  int pattern_ = 0;
  int n_ = 64;
  u64 seed_ = 0x9E3779B97F4A7C15ull;

  std::vector<f64> a_, b_, c_, d_;
  std::vector<f64> intensity_;
  std::vector<u8> ca_, ca_next_;
  std::vector<f64> re_, im_;
  std::vector<f64> A_, B_, C_;
  std::vector<int> off_, adj_, frontier_, next_frontier_;
  std::vector<u8> visited_;
  std::vector<int> dist_;

  int block_ = 16;
  int tiles_per_side_ = 4;
  int tiles_total_ = 64;
  u64 tile_index_ = 0;
  int stage_ = 0;
  int fft_stages_ = 0;
  u64 butterflies_ = 0;
  int rule_ = 1;
  u64 generation_ = 0;
  int visited_count_ = 0;
  int diameter_ = 0;

  f64 elapsed_s_ = 0.0;
  f64 domain_time_ = 0.0;
  f64 residual_ = 0.0;
  f64 total_macs_ = 0.0;
  f64 last_macs_ = 0.0;
  u64 iterations_ = 0;
  f64 system_mac_s_ = 0.0;
  f64 compute_util_ = 0.0;
  f64 mem_util_ = 0.0;
  f64 noc_util_ = 0.0;
  f64 stall_frac_ = 0.0;
  f64 traffic_bytes_ = 0.0;
  f64 arithmetic_intensity_ = 1.0;
  f64 noc_intensity_ = 1.0;
};

}  // namespace

const char* workload_name(Workload w) {
  switch (w) {
    case Workload::Ai:
      return "ai";
    case Workload::Robot:
      return "robot";
    case Workload::Super:
      return "super";
    case Workload::Multi:
      return "multi";
    case Workload::Pattern:
      return "pattern";
    case Workload::Vm:
      return "vm";
    case Workload::PopOs:
      return "pop-os";
  }
  return "unknown";
}

std::unique_ptr<IWorkload> make_workload(Workload kind) {
  switch (kind) {
    case Workload::Robot:
      return std::unique_ptr<IWorkload>(new RobotWorkload());
    case Workload::Super:
      return std::unique_ptr<IWorkload>(new SuperWorkload());
    case Workload::Pattern:
      return std::unique_ptr<IWorkload>(new PatternWorkload());
    case Workload::Vm:
      return make_vm_workload();
    case Workload::PopOs:
      return make_popos_workload();
    case Workload::Multi:
    case Workload::Ai:
    default:
      return std::unique_ptr<IWorkload>(new AiWorkload());
  }
}

void rasterize_workload(const IWorkload& wl, WorkloadView& out) {
  out.raster.assign((std::size_t)kViewW * kViewH, 0);
  wl.rasterize(out.raster.data(), kViewW, kViewH);
  const Workload k = wl.kind();
  out.palette = (k == Workload::Super || k == Workload::Pattern ||
                 k == Workload::Vm || k == Workload::PopOs)
                    ? 0
                    : (k == Workload::Robot ? 1 : 2);
}

}  // namespace gt
