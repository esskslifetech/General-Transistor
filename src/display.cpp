// General-Transistor - framebuffer drawing primitives
#include "gt/draw.hpp"

#include <algorithm>
#include <cmath>

namespace gt {
namespace draw {
namespace {

inline f64 clamp01(f64 v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

inline u8 lerp8(u8 a, u8 b, f64 t) {
  return (u8)std::lround((f64)a + ((f64)b - (f64)a) * t);
}

inline Rgb ramp(const Rgb stops[4], const f64 pos[4], f64 t) {
  t = clamp01(t);
  for (int i = 0; i < 3; ++i) {
    if (t <= pos[i + 1]) {
      const f64 span = pos[i + 1] - pos[i];
      const f64 u = span > 1e-9 ? (t - pos[i]) / span : 0.0;
      return {lerp8(stops[i].r, stops[i + 1].r, u), lerp8(stops[i].g, stops[i + 1].g, u),
              lerp8(stops[i].b, stops[i + 1].b, u)};
    }
  }
  return stops[3];
}

}  // namespace

Rgb mix(Rgb a, Rgb b, f64 t) {
  t = clamp01(t);
  return {lerp8(a.r, b.r, t), lerp8(a.g, b.g, t), lerp8(a.b, b.b, t)};
}

Rgb heat(f64 t) {
  static const Rgb s[4] = {{10, 12, 34}, {176, 32, 52}, {244, 150, 30}, {255, 246, 214}};
  static const f64 p[4] = {0.0, 0.38, 0.72, 1.0};
  return ramp(s, p, t);
}

Rgb ice(f64 t) {
  static const Rgb s[4] = {{6, 10, 30}, {24, 92, 186}, {70, 206, 224}, {236, 255, 255}};
  static const f64 p[4] = {0.0, 0.42, 0.75, 1.0};
  return ramp(s, p, t);
}

Rgb activity(f64 t) {
  static const Rgb s[4] = {{4, 4, 22}, {48, 12, 128}, {206, 54, 128}, {255, 208, 96}};
  static const f64 p[4] = {0.0, 0.36, 0.70, 1.0};
  return ramp(s, p, t);
}

Rgb gray(f64 t) {
  const u8 v = (u8)std::lround(clamp01(t) * 255.0);
  return {v, v, (u8)std::min<int>(255, (int)v + 6)};
}

void px(std::vector<u8>& fb, int w, int h, int x, int y, Rgb c) {
  if (x < 0 || y < 0 || x >= w || y >= h) return;
  const std::size_t i = (std::size_t)(y * w + x) * 4u;
  fb[i + 0] = c.r;
  fb[i + 1] = c.g;
  fb[i + 2] = c.b;
  fb[i + 3] = 255;
}

void blend_px(std::vector<u8>& fb, int w, int h, int x, int y, Rgb c, f64 a) {
  if (x < 0 || y < 0 || x >= w || y >= h) return;
  a = clamp01(a);
  const std::size_t i = (std::size_t)(y * w + x) * 4u;
  fb[i + 0] = (u8)std::lround(fb[i + 0] + ((f64)c.r - fb[i + 0]) * a);
  fb[i + 1] = (u8)std::lround(fb[i + 1] + ((f64)c.g - fb[i + 1]) * a);
  fb[i + 2] = (u8)std::lround(fb[i + 2] + ((f64)c.b - fb[i + 2]) * a);
  fb[i + 3] = 255;
}

void clear(std::vector<u8>& fb, int w, int h, Rgb c) {
  fb.assign((std::size_t)(w * h) * 4u, 0);
  for (int i = 0; i < w * h; ++i) {
    fb[(std::size_t)i * 4 + 0] = c.r;
    fb[(std::size_t)i * 4 + 1] = c.g;
    fb[(std::size_t)i * 4 + 2] = c.b;
    fb[(std::size_t)i * 4 + 3] = 255;
  }
}

void fill(std::vector<u8>& fb, int w, int h, int x, int y, int rw, int rh, Rgb c) {
  const int x0 = std::max(0, x), y0 = std::max(0, y);
  const int x1 = std::min(w, x + rw), y1 = std::min(h, y + rh);
  for (int yy = y0; yy < y1; ++yy)
    for (int xx = x0; xx < x1; ++xx) px(fb, w, h, xx, yy, c);
}

void box(std::vector<u8>& fb, int w, int h, int x, int y, int rw, int rh, Rgb c) {
  for (int i = 0; i < rw; ++i) {
    px(fb, w, h, x + i, y, c);
    px(fb, w, h, x + i, y + rh - 1, c);
  }
  for (int i = 0; i < rh; ++i) {
    px(fb, w, h, x, y + i, c);
    px(fb, w, h, x + rw - 1, y + i, c);
  }
}

void blit(std::vector<u8>& fb, int fw, int fh, int ox, int oy, const u8* src, int sw,
          int sh, int palette) {
  if (!src) return;
  for (int y = 0; y < sh; ++y) {
    for (int x = 0; x < sw; ++x) {
      const f64 v = (f64)src[(std::size_t)y * sw + x] / 255.0;
      Rgb c;
      switch (palette) {
        case 0:
          c = heat(v);
          break;
        case 1:
          c = ice(v);
          break;
        default:
          c = gray(v);
          break;
      }
      px(fb, fw, fh, ox + x, oy + y, c);
    }
  }
}

void plot(std::vector<u8>& fb, int fw, int fh, int ox, int oy, int pw, int ph,
          const f64* series, int count, f64 lo, f64 hi, Rgb c) {
  if (!series || count < 2 || pw < 2 || ph < 2) return;
  // backdrop + vertical grid
  fill(fb, fw, fh, ox, oy, pw, ph, {8, 10, 18});
  for (int i = 0; i < pw; i += 8) {
    for (int y = oy; y < oy + ph; ++y) blend_px(fb, fw, fh, ox + i, y, {40, 46, 64}, 0.55);
  }
  for (int y = oy; y < oy + ph; y += (ph - 1) / 2) {
    for (int x = ox; x < ox + pw; ++x) blend_px(fb, fw, fh, x, y, {30, 34, 50}, 0.45);
  }
  const f64 span = (hi - lo) > 1e-12 ? (hi - lo) : 1.0;
  int prev_x = ox, prev_y = oy + ph - 1;
  if (count > 512) count = 512;
  int trace[512];
  for (int i = 0; i < count; ++i) {
    const f64 v = (series[i] - lo) / span;
    const int x = ox + (i * (pw - 1)) / (count - 1);
    const int y = oy + ph - 1 - (int)std::lround(clamp01(v) * (f64)(ph - 1));
    trace[i] = y;
    // area under the trace keeps the shape readable at small sizes
    for (int yy = y + 1; yy < oy + ph; ++yy) blend_px(fb, fw, fh, x, yy, c, 0.16);
    const int steps = std::max(1, std::abs(x - prev_x));
    for (int s = 0; s <= steps; ++s) {
      const f64 t = (f64)s / (f64)steps;
      const int lx = prev_x + (int)std::lround((x - prev_x) * t);
      const int ly = prev_y + (int)std::lround((y - prev_y) * t);
      px(fb, fw, fh, lx, ly, c);
      px(fb, fw, fh, lx, ly + 1, {(u8)(c.r / 3), (u8)(c.g / 3), (u8)(c.b / 3)});
    }
    prev_x = x;
    prev_y = y;
  }
  // newest sample is marked so the direction of time is obvious
  const int lx = ox + pw - 1;
  fill(fb, fw, fh, lx - 1, trace[count - 1] - 1, 3, 3, {250, 252, 255});
}

}  // namespace draw
}  // namespace gt
