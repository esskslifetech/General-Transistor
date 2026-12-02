// General-Transistor - framebuffer drawing primitives
#pragma once

#include <vector>

#include "gt/core.hpp"

namespace gt {
namespace draw {

struct Rgb {
  u8 r, g, b;
};

Rgb heat(f64 t);
Rgb ice(f64 t);
Rgb activity(f64 t);
Rgb gray(f64 t);
Rgb mix(Rgb a, Rgb b, f64 t);

void clear(std::vector<u8>& fb, int w, int h, Rgb c);
void fill(std::vector<u8>& fb, int w, int h, int x, int y, int rw, int rh, Rgb c);
void box(std::vector<u8>& fb, int w, int h, int x, int y, int rw, int rh, Rgb c);
void px(std::vector<u8>& fb, int w, int h, int x, int y, Rgb c);
void blend_px(std::vector<u8>& fb, int w, int h, int x, int y, Rgb c, f64 a);
void blit(std::vector<u8>& fb, int fw, int fh, int ox, int oy, const u8* src, int sw,
          int sh, int palette);
void plot(std::vector<u8>& fb, int fw, int fh, int ox, int oy, int pw, int ph,
          const f64* series, int count, f64 lo, f64 hi, Rgb c);

}  // namespace draw
}  // namespace gt
