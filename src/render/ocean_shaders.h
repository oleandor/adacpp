// WGSL for the ocean environment (effects.h OceanDesc; host side in ocean_gpu.cpp/.h).
//
// kOceanSimInitWGSL, kOceanSimEvolveWGSL, kOceanFftRowsWGSL, kOceanFftColsWGSL and kOceanFoamTexWGSL are
// ported with only mechanical changes (parameterising N/LOGN/CASCADES as {{N}}/{{LOGN}}/{{CASCADES}}, see
// ocean_gpu.cpp's expand()) from noniv/web-ocean's js/wgsl/sim.js. The simulation itself needs no axis
// swizzle: it runs on abstract 2D wavevectors and a vertical scalar; only kOceanSurfaceWGSL (new, not from
// web-ocean), which turns that simulation into a drawn surface, has to know the world is z-up rather than
// y-up, and does the swizzle once, at the point the displacement texture's channels become a world position
// (world.z = level + disp.y; see the comment above it). kOceanSurfaceWGSL's shading (the water body, sun
// glitter, foam) follows web-ocean's js/wgsl/ocean.js fragment shader's formulas, rewritten against this
// renderer's own Frame uniform and image-based-lighting group (shaders.h's `ibl`/`env_uv`) instead of
// web-ocean's own Hillaire-atmosphere cubemap and CDLOD instancing -- see ocean_gpu.cpp and the Phase 1
// hand-back notes for what that drops.
//
// MIT License
//
// Copyright (c) 2026 Maksymilian Dendura
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

namespace adacpp::render::detail {

// Constants and pure functions every ocean compute shader needs, with no binding of its own: {{N}} is the
// per-cascade FFT resolution, substituted by ocean_gpu.cpp's expand(). The FFT passes (kOceanFftRowsWGSL /
// kOceanFftColsWGSL, via kOceanFftCoreWGSL) use only this -- they have no need of the Sim uniform below,
// so it is kept out of their group(0) binding(0), which they use for their own storage buffers instead.
inline constexpr const char *kOceanSimConstsWGSL = R"WGSL(
const N: u32 = {{N}}u;
const LOGN: u32 = {{LOGN}}u;
const PI: f32 = 3.14159265358979;
const GRAV: f32 = 9.81;
const SURF: f32 = 7.4e-5;

fn waveVec(x: u32, y: u32, L: f32) -> vec2<f32> {
  let nx = select(i32(x), i32(x) - i32(N), x >= N / 2u);
  let ny = select(i32(y), i32(y) - i32(N), y >= N / 2u);
  return vec2<f32>(f32(nx), f32(ny)) * (2.0 * PI / L);
}
fn omegaOf(k: f32) -> f32 { return sqrt(GRAV * k + SURF * k * k * k); }
fn dOmegaOf(k: f32) -> f32 { return (GRAV + 3.0 * SURF * k * k) / (2.0 * omegaOf(k)); }
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn mulI(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(-a.y, a.x); }
)WGSL";

// The spectrum uniform (one per simulated tier): cascade patch sizes/bounds, wind, swell, misc, time.
// Used by kOceanSimInitWGSL and kOceanSimEvolveWGSL only (see kOceanSimConstsWGSL's comment); its group(0)
// binding(0) leaves bindings 1.. for each shader's own buffers.
inline constexpr const char *kOceanSimUniformWGSL = R"WGSL(
struct Sim {
  L:          array<vec4<f32>, 2>, // patch size per cascade (m), index [c>>2][c&3]
  kMin:       array<vec4<f32>, 2>, // band-limit per cascade (1/m): 0 unless a coarser cascade covers it
  kMax:       array<vec4<f32>, 2>, // Nyquist wavenumber per cascade (1/m)
  wind:       vec4<f32>,  // U10 m/s, direction rad, fetch m, gamma
  swell:      vec4<f32>,  // Hs m, direction rad, peak omega, spreading exponent
  misc:       vec4<f32>,  // choppiness, short wave cut (m), loop period s, seed
  timeP:      vec4<f32>,  // time (looped), dt, foam gain, spectrum gain
};
@group(0) @binding(0) var<uniform> S: Sim;
)WGSL";

inline constexpr const char *kOceanNoiseWGSL = R"WGSL(
fn pcgHash(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn hashGrad(i: vec2<i32>) -> vec2<f32> {
  let h = pcgHash(u32(i.x) * 1664525u + pcgHash(u32(i.y) + 1013904223u));
  let a = f32(h) * (6.28318530718 / 4294967296.0);
  return vec2<f32>(cos(a), sin(a));
}
fn gnoise(p: vec2<f32>) -> f32 {
  let i = vec2<i32>(floor(p));
  let f = p - floor(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let a = dot(hashGrad(i), f);
  let b = dot(hashGrad(i + vec2<i32>(1, 0)), f - vec2<f32>(1.0, 0.0));
  let c = dot(hashGrad(i + vec2<i32>(0, 1)), f - vec2<f32>(0.0, 1.0));
  let d = dot(hashGrad(i + vec2<i32>(1, 1)), f - vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn pnoise(p: vec2<f32>, period: i32) -> f32 {
  let i = vec2<i32>(floor(p));
  let f = p - floor(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let i00 = (i % period + period) % period;
  let i10 = ((i + vec2<i32>(1, 0)) % period + period) % period;
  let i01 = ((i + vec2<i32>(0, 1)) % period + period) % period;
  let i11 = ((i + vec2<i32>(1, 1)) % period + period) % period;
  let a = dot(hashGrad(i00), f);
  let b = dot(hashGrad(i10), f - vec2<f32>(1.0, 0.0));
  let c = dot(hashGrad(i01), f - vec2<f32>(0.0, 1.0));
  let d = dot(hashGrad(i11), f - vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn pfbm(p: vec2<f32>, period: i32, oct: i32) -> f32 {
  var s = 0.0; var a = 0.5; var q = p; var per = period;
  for (var o = 0; o < oct; o++) {
    s += a * pnoise(q, per);
    q *= 2.0; per *= 2; a *= 0.5;
  }
  return s;
}
)WGSL";

// h0(k): the time-zero spectrum amplitude, one complex sample per wavevector per cascade (dispatched
// {{N}} x {{N}} x CASCADES, workgroup 16x16x1).
inline constexpr const char *kOceanSimInitWGSL = R"WGSL(
@group(0) @binding(1) var<storage, read_write> h0: array<vec4<f32>>;

fn rand01(s: u32) -> f32 { return (f32(pcgHash(s) >> 8u) + 0.5) / 16777216.0; }
fn gauss2(seed: u32) -> vec2<f32> {
  let u1 = rand01(seed * 2u + 17u);
  let u2 = rand01(seed * 2u + 18u + pcgHash(seed));
  let r = sqrt(-2.0 * log(u1));
  let a = 2.0 * PI * u2;
  return r * vec2<f32>(cos(a), sin(a));
}
fn wrapAngle(a: f32) -> f32 {
  var x = a;
  x = x - 2.0 * PI * floor((x + PI) / (2.0 * PI));
  return x;
}
fn jonswap(w: f32, wp: f32, alpha: f32, gamma: f32) -> f32 {
  let sigma = select(0.09, 0.07, w <= wp);
  let d = (w - wp) / (sigma * wp);
  let r = exp(-0.5 * d * d);
  let q = wp / w;
  let q2 = q * q;
  return alpha * GRAV * GRAV / (w * w * w * w * w) * exp(-1.25 * q2 * q2) * pow(gamma, r);
}
fn donelanBanner(theta: f32, w: f32, wp: f32) -> f32 {
  let ratio = w / wp;
  var beta: f32;
  if (ratio < 0.95) {
    beta = 2.61 * pow(ratio, 1.3);
  } else if (ratio < 1.6) {
    beta = 2.28 * pow(ratio, -1.3);
  } else {
    let eps = -0.4 + 0.8393 * exp(-0.567 * log(ratio * ratio));
    beta = pow(10.0, eps);
  }
  let sh = 1.0 / cosh(clamp(beta * theta, -20.0, 20.0));
  return beta / (2.0 * tanh(beta * PI)) * sh * sh;
}
fn cosSpread(theta: f32, s: f32) -> f32 {
  let q = sqrt(s + 0.25) / (2.0 * sqrt(PI));
  return q * pow(abs(cos(theta * 0.5)), 2.0 * s);
}

fn spectrum(k: vec2<f32>) -> f32 {
  let kl = length(k);
  let w = omegaOf(kl);
  let theta = atan2(k.y, k.x);
  let U = S.wind.x;
  let F = S.wind.z;
  var Sw = 0.0;
  if (U > 0.1) {
    let alpha = 0.076 * pow(U * U / (F * GRAV), 0.22);
    let wp = 22.0 * pow(GRAV * GRAV / (U * F), 1.0 / 3.0);
    Sw = jonswap(w, wp, alpha, S.wind.w) * donelanBanner(wrapAngle(theta - S.wind.y), w, wp);
  }
  if (S.swell.x > 0.001) {
    let ws = S.swell.z;
    let gs = 6.0;
    let hs4 = S.swell.x * 0.25;
    let alphaS = hs4 * hs4 * 5.0 * ws * ws * ws * ws / (GRAV * GRAV) * (1.0 - 0.287 * log(gs));
    Sw += jonswap(w, ws, alphaS, gs) * cosSpread(wrapAngle(theta - S.swell.y), S.swell.w);
  }
  let sc = S.misc.y;
  Sw *= exp(-kl * kl * sc * sc);
  return Sw * dOmegaOf(kl) / kl * S.timeP.w;
}

fn amplitude(k: vec2<f32>, c: u32) -> f32 {
  let kl = length(k);
  if (kl < 1e-5 || kl < S.kMin[c >> 2u][c & 3u] || kl >= S.kMax[c >> 2u][c & 3u]) { return 0.0; }
  let dk = 2.0 * PI / S.L[c >> 2u][c & 3u];
  let g = select(1.0, select(0.85, 0.6, c == 5u), c >= 4u);
  return sqrt(max(spectrum(k), 0.0)) * dk * 0.5 * g;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.z;
  let L = S.L[c >> 2u][c & 3u];
  let k = waveVec(id.x, id.y, L);
  let mx = (N - id.x) % N;
  let my = (N - id.y) % N;
  let seed = u32(S.misc.w) * 7919u + c * 1000003u;
  let a = gauss2(seed + (id.y * N + id.x)) * amplitude(k, c);
  let b = gauss2(seed + (my * N + mx)) * amplitude(-k, c);
  h0[(c * N + id.y) * N + id.x] = vec4<f32>(a, b.x, -b.y);
}
)WGSL";

// h0 -> the spectrum at S.timeP.x (looped, quantised to the base frequency so the whole tile repeats every
// S.misc.z seconds), plus the slope-moment terms the surface shader needs for foam and glitter.
inline constexpr const char *kOceanSimEvolveWGSL = R"WGSL(
@group(0) @binding(1) var<storage, read> h0: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> specA: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> specB: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.z;
  let idx = (c * N + id.y) * N + id.x;
  let k = waveVec(id.x, id.y, S.L[c >> 2u][c & 3u]);
  let kl = length(k);
  if (kl < 1e-5) {
    specA[idx] = vec4<f32>(0.0);
    specB[idx] = vec4<f32>(0.0);
    return;
  }
  let w0 = 2.0 * PI / S.misc.z;
  let w = floor(omegaOf(kl) / w0) * w0;
  let ph = w * S.timeP.x;
  let e = vec2<f32>(cos(ph), sin(ph));
  let H0 = h0[idx];
  let h = cmul(H0.xy, vec2<f32>(e.x, -e.y)) + cmul(H0.zw, e);
  let ih = mulI(h);
  let lam = S.misc.x;
  let ik = 1.0 / kl;
  let Dx = ih * (lam * k.x * ik);
  let Dz = ih * (lam * k.y * ik);
  let jxz = h * (-lam * k.x * k.y * ik);
  let sx = ih * k.x;
  let sz = ih * k.y;
  let jxx = h * (-lam * k.x * k.x * ik);
  let jzz = h * (-lam * k.y * k.y * ik);
  specA[idx] = vec4<f32>(Dx + mulI(Dz), h + mulI(jxz));
  specB[idx] = vec4<f32>(sx + mulI(sz), jxx + mulI(jzz));
}
)WGSL";

inline constexpr const char *kOceanFftCoreWGSL = R"WGSL(
var<workgroup> wa: array<vec4<f32>, {{N}}>;
var<workgroup> wb: array<vec4<f32>, {{N}}>;
fn bitrev(i: u32) -> u32 { return reverseBits(i) >> (32u - LOGN); }
fn butterflies(t: u32) {
  for (var s = 0u; s < LOGN; s++) {
    let half = 1u << s;
    let pos = t & (half - 1u);
    let i0 = ((t >> s) << (s + 1u)) + pos;
    let i1 = i0 + half;
    let ang = PI * f32(pos) / f32(half);
    let w = vec2<f32>(cos(ang), sin(ang));
    let a0 = wa[i0]; let a1 = wa[i1];
    let b0 = wb[i0]; let b1 = wb[i1];
    let ta = vec4<f32>(cmul(a1.xy, w), cmul(a1.zw, w));
    let tb = vec4<f32>(cmul(b1.xy, w), cmul(b1.zw, w));
    wa[i0] = a0 + ta; wa[i1] = a0 - ta;
    wb[i0] = b0 + tb; wb[i1] = b0 - tb;
    workgroupBarrier();
  }
}
)WGSL";

// Row pass of the 2D inverse FFT (in place over shared memory, input already bit-reversed per row).
inline constexpr const char *kOceanFftRowsWGSL = R"WGSL(
@group(0) @binding(0) var<storage, read> inA: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> inB: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> outA: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outB: array<vec4<f32>>;

@compute @workgroup_size({{N_HALF}})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let base = (wg.z * N + wg.x) * N;
  let e0 = t;
  let e1 = t + N / 2u;
  wa[bitrev(e0)] = inA[base + e0];
  wa[bitrev(e1)] = inA[base + e1];
  wb[bitrev(e0)] = inB[base + e0];
  wb[bitrev(e1)] = inB[base + e1];
  workgroupBarrier();
  butterflies(t);
  outA[base + e0] = wa[e0];
  outA[base + e1] = wa[e1];
  outB[base + e0] = wb[e0];
  outB[base + e1] = wb[e1];
}
)WGSL";

// Column pass + final assembly into the three per-cascade texture arrays the surface shader samples:
// displacement (world-offset xyz + the xz slope-moment cross term), the horizontal-plane slope
// derivatives + diagonal Jacobian terms, and the slope second moments (for foam / glitter statistics).
inline constexpr const char *kOceanFftColsWGSL = R"WGSL(
@group(0) @binding(0) var<storage, read> inA: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> inB: array<vec4<f32>>;
@group(0) @binding(2) var dispOut: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var derivOut: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var momOut: texture_storage_2d_array<rgba16float, write>;

fn emit(x: u32, y: u32, c: u32, a: vec4<f32>, b: vec4<f32>) {
  // a = (Dx, Dz, Dy, jxz): Dy (vertical, world z after the surface shader's swizzle) goes to channel 1 so
  // the surface shader can read disp.xyz as (world x offset, vertical offset, world y offset) uniformly.
  let p = vec2<u32>(x, y);
  textureStore(dispOut, p, c, vec4<f32>(a.x, a.z, a.y, a.w));
  textureStore(derivOut, p, c, b);
  textureStore(momOut, p, c, vec4<f32>(b.x * b.x, b.y * b.y, b.x * b.y, 0.0));
}

@compute @workgroup_size({{N_HALF}})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let x = wg.x;
  let c = wg.z;
  let e0 = t;
  let e1 = t + N / 2u;
  let i0 = (c * N + e0) * N + x;
  let i1 = (c * N + e1) * N + x;
  wa[bitrev(e0)] = inA[i0];
  wa[bitrev(e1)] = inA[i1];
  wb[bitrev(e0)] = inB[i0];
  wb[bitrev(e1)] = inB[i1];
  workgroupBarrier();
  butterflies(t);
  emit(x, e0, c, wa[e0], wb[e0]);
  emit(x, e1, c, wa[e1], wb[e1]);
}
)WGSL";

// A tileable foam micro-structure (R/G bubble lace at two scales, B soft density, A wind-streak noise),
// built once at startup: the surface shader's per-pixel foam break-up pattern.
inline constexpr const char *kOceanFoamTexWGSL = R"WGSL(
@group(0) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
const SIZE: f32 = 512.0;

fn h2(i: vec2<i32>, salt: u32) -> vec2<f32> {
  let h = pcgHash((u32(i.x) * 73856093u) ^ pcgHash(u32(i.y) * 19349663u + salt));
  let h2v = pcgHash(h + 0x9e3779b9u);
  return vec2<f32>(f32(h >> 8u), f32(h2v >> 8u)) / 16777216.0;
}
fn bubbles(uv: vec2<f32>, period: i32, salt: u32, rmin: f32, rmax: f32) -> f32 {
  let w = vec2<f32>(pfbm(uv * f32(period) * 0.5, period / 2, 3), pfbm(uv * f32(period) * 0.5 + 17.0, period / 2, 3));
  let p = uv * f32(period) + w * 0.9;
  let ip = vec2<i32>(floor(p));
  let fp = p - floor(p);
  var v = 9.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let o = vec2<i32>(i, j);
      let cell = ((ip + o) % period + period) % period;
      let hh = h2(cell, salt);
      let r = vec2<f32>(o) + hh * 0.9 + 0.05 - fp;
      let rad = mix(rmin, rmax, h2(cell, salt + 7u).x);
      v = min(v, length(r) / rad);
    }
  }
  return smoothstep(0.8, 1.25, v);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let uv = (vec2<f32>(id.xy) + 0.5) / SIZE;
  let w1 = vec2<f32>(pfbm(uv * 5.0, 5, 3), pfbm(uv * 5.0 + vec2<f32>(3.7, 9.1), 5, 3));
  let m1 = smoothstep(-0.14, 0.06, pfbm(uv * 10.0 + w1 * 1.4, 10, 5));
  let w2 = vec2<f32>(pfbm(uv * 12.0 + 1.3, 12, 2), pfbm(uv * 12.0 + 7.9, 12, 2));
  let m2 = smoothstep(-0.16, 0.04, pfbm(uv * 27.0 + w2 * 0.9, 27, 4));
  let b3 = bubbles(uv, 29, 37u, 0.06, 0.45);
  let b4 = bubbles(uv, 61, 53u, 0.05, 0.42);
  let dens = pfbm(uv * 4.0, 4, 5) * 0.5 + 0.5;
  let fineD = pfbm(uv * 16.0, 16, 3) * 0.5 + 0.5;
  let big = m1 * (0.55 + 0.45 * m2) * (0.75 + 0.25 * b3);
  let fine = 0.45 + 0.55 * b3 * (0.7 + 0.3 * b4);
  let streak = pfbm(uv * vec2<f32>(4.0, 16.0), 4, 5) * 0.5 + 0.5;
  textureStore(dst, id.xy, vec4<f32>(clamp(big * 0.6 + dens * 0.4, 0.0, 1.0), clamp(fine * 0.8 + fineD * 0.2, 0.0, 1.0), dens, streak));
}
)WGSL";

// What every ocean draw shares: the bindings, and the optics of the water. Frame/env_uv/env_spec/env_irr
// mirror shaders.h exactly (same buffer, same group 2 -- see the comment above OceanUniform in ocean_gpu.h
// for why this must stay in step with it), so the ocean reads this renderer's own image-based lighting
// instead of web-ocean's Hillaire sky cubemap.
inline constexpr const char *kOceanCommonWGSL = R"WGSL(
struct Frame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    light_dir: vec4<f32>,
    params: vec4<f32>,
    clip_info: vec4<u32>,
    clip: array<vec4<f32>, 6>,
    cap_color: vec4<f32>,
    fx: vec4<f32>,
    fx_info: vec4<u32>,
    env_rot: array<vec4<f32>, 3>,
};
@group(0) @binding(0) var<uniform> F: Frame;
const PI: f32 = 3.14159265358979;

struct OceanU {
  center:    vec4<f32>,  // camera-snapped grid centre.xy, level_z, time
  windDir:   vec4<f32>,  // wind direction (unit, world xy), swell direction (unit, world xy)
  water:     vec4<f32>,  // water_color.rgb, opacity
  cascL:     array<vec4<f32>, 2>,
  cascInvL:  array<vec4<f32>, 2>,
  misc:      vec4<f32>,  // cascades, radius, unresolved roughness, foam_gain
  sun:       vec4<f32>,  // fx::ocean_sun_direction(), world xyz (unit), w unused
  ext:       vec4<f32>,  // fx::ocean_extinction() (1/m, linear RGB), w: 1 = see-through water
};
@group(1) @binding(0) var<uniform> U: OceanU;
@group(1) @binding(1) var dispTex: texture_2d_array<f32>;
@group(1) @binding(2) var derivTex: texture_2d_array<f32>;
@group(1) @binding(3) var momTex: texture_2d_array<f32>;
@group(1) @binding(4) var foamTex: texture_2d<f32>;
@group(1) @binding(5) var sampR: sampler;

// Image-based lighting (effects_gpu.h's Environment, shared with the main pipeline's group 2 -- the
// SAME slot number, and the same bind group object; see ocean_gpu.h's constructor comment for why):
// sampler, prefiltered radiance, irradiance. binding(3) (the split-sum BRDF table) is part of the same
// layout but not declared here -- the ocean's water shading uses plain Schlick Fresnel terms instead, not
// the split-sum metal/dielectric BRDF the model's surfaces do.
@group(2) @binding(0) var env_samp: sampler;
@group(2) @binding(1) var env_spec: texture_2d<f32>;
@group(2) @binding(2) var env_irr: texture_2d<f32>;

// The drawn scene as the water sees it (group 3, the ocean's own; ocean_gpu.h's OceanReflection and
// OceanScene). `reflect_vp` is the mirrored camera's view_proj, the SAME convention as Frame.view_proj;
// `reflect_tex` is always bound to something valid (the real reflection, or a 1x1 alpha-0 dummy while it is
// off) so its own alpha IS the reflection's silhouette: 0 outside it falls back to the sky/IBL term with no
// separate flag. `scene_tex` is the opaque model resolved, `scene_depth` its depth, still multisampled (the
// ocean pass has that same depth attached read-only).
struct SceneU {
  reflect_vp:  mat4x4<f32>,
  clip_to_rel: mat4x4<f32>,  // NDC -> world, relative to the camera position (so no precision is lost)
  fwd:         vec4<f32>,    // the view direction (unit), w: 1 = orthographic
};
@group(3) @binding(0) var<uniform> SC: SceneU;
@group(3) @binding(1) var reflect_tex: texture_2d<f32>;
@group(3) @binding(2) var clamp_samp: sampler;
@group(3) @binding(3) var scene_tex: texture_2d<f32>;
@group(3) @binding(4) var scene_depth: texture_depth_multisampled_2d;

const FX_LINEAR: u32 = 1u;
const FAR: f32 = 1e5;         // metres: the "scene point" where nothing was drawn
const WATER_ETA: f32 = 0.752; // 1 / 1.33

// The scene copy and the reflection hold what the model's own shader wrote: linear light in the HDR target,
// sRGB-encoded without it (shaders.h's fs_main). The water works in linear light and writes the same way.
fn from_target(c: vec3<f32>) -> vec3<f32> {
  if ((F.fx_info.y & FX_LINEAR) != 0u) { return c; }
  let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  return select(pow((v + 0.055) / 1.055, vec3<f32>(2.4)), v / 12.92, v <= vec3<f32>(0.04045));
}
fn to_target(c: vec3<f32>) -> vec3<f32> {
  if ((F.fx_info.y & FX_LINEAR) != 0u) { return c; }
  let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  return select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3<f32>(0.0031308));
}

// Camera-relative world position <-> the main target's uv.
fn rel_at(uv: vec2<f32>, depth: f32) -> vec3<f32> {
  let p = SC.clip_to_rel * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  return p.xyz / p.w;
}
fn uv_of(rel: vec3<f32>) -> vec2<f32> {
  let c = F.view_proj * vec4<f32>(rel + F.cam_pos.xyz, 1.0);
  return c.xy / max(c.w, 1e-5) * vec2<f32>(0.5, -0.5) + 0.5;
}

// What is left of a colour after `len` metres of water with the thing `drop` metres under the surface: the
// light out to the eye, and (less, it comes from the whole sky) the daylight down to it.
const DOWN: f32 = 0.25;
fn water_transmission(len: f32, drop: f32) -> vec3<f32> {
  return exp(-U.ext.rgb * (len + DOWN * max(drop, 0.0)));
}

fn env_uv(d: vec3<f32>) -> vec2<f32> {
  let e = normalize(vec3<f32>(dot(F.env_rot[0].xyz, d), dot(F.env_rot[1].xyz, d), dot(F.env_rot[2].xyz, d)));
  return vec2<f32>(atan2(e.x, -e.z) / (2.0 * PI) + 0.5, acos(clamp(e.y, -1.0, 1.0)) / PI);
}

// `world`'s screen-space UV in the mirrored camera's reflection target: standard clip -> NDC -> UV, with
// the Y flip every renderer needs between NDC (+Y up) and texture space (+V down). `nrm.xy`, scaled down,
// perturbs it for the wave-rippled look -- the same surface normal the shading below already computed, so
// this costs one more matrix-vector multiply and a couple of lines, not a second pass of its own.
fn reflect_uv(world: vec3<f32>, nrm: vec3<f32>) -> vec2<f32> {
  let clip = SC.reflect_vp * vec4<f32>(world, 1.0);
  let ndc = clip.xy / max(clip.w, 1e-5);
  let uv = ndc * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
  return clamp(uv + nrm.xy * 0.03, vec2<f32>(0.0015), vec2<f32>(0.9985));
}

)WGSL";

// The drawn surface: a single camera-centred grid (ocean_gpu.cpp's grid()), warped so vertex density falls
// off with distance from the camera (a continuous, seamless stand-in for web-ocean's CDLOD quadtree -- see
// the Phase 1 notes for why), displaced by summing every cascade's FFT output. Follows kOceanCommonWGSL.
inline constexpr const char *kOceanSurfaceWGSL = R"WGSL(
struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) rel: vec3<f32>,
  @location(1) xy: vec2<f32>,
  @location(2) height: f32,
};

@vertex fn vs(@location(0) grid: vec2<f32>) -> VSOut {
  let xy = grid + U.center.xy;
  var disp = vec3<f32>(0.0);
  for (var c = 0u; c < {{CASCADES}}u; c++) {
    disp += textureSampleLevel(dispTex, sampR, xy * U.cascInvL[c >> 2u][c & 3u], c, 0.0).xyz;
  }
  var o: VSOut;
  // world.xy: horizontal + the two horizontal FFT offsets (disp.x, disp.z); world.z: still-water level +
  // the vertical offset (disp.y) -- the one swizzle the simulation's output needs for a z-up world.
  let world = vec3<f32>(xy.x + disp.x, xy.y + disp.z, U.center.z + disp.y);
  // o.rel (camera-relative) is for the fragment shader's distance/view-vector only (fresnelWater, the
  // sun-glitter term): F.view_proj already carries the camera's own translation (every other shader in
  // this renderer projects the ABSOLUTE world position, e.g. shaders.h's `frame.view_proj * vec4(world,
  // 1.0)` -- see its own frame.cam_pos uses, all for lighting, never for the clip position), so applying
  // it a second time here, to o.rel instead of world, shifted the whole surface by -cam_pos in world
  // space every frame: invisible against an empty background (Phase 1/1b never exercised the ocean
  // against competing opaque depth), but silently wrong depth everywhere, including against water level
  // changes bigger than the camera-height error happened to hide.
  o.rel = world - F.cam_pos.xyz;
  o.pos = F.view_proj * vec4<f32>(world, 1.0);
  o.xy = xy;
  o.height = disp.y;
  return o;
}

fn fresnelWater(c: f32) -> f32 {
  let x = 1.0 - clamp(c, 0.0, 1.0);
  let x2 = x * x;
  return 0.02 + 0.98 * x2 * x2 * x;
}

fn foamPattern(xy: vec2<f32>, t: f32) -> f32 {
  let a = textureSample(foamTex, sampR, xy * 0.23 + vec2<f32>(0.013, 0.0) * t).r;
  let b = textureSample(foamTex, sampR, xy * 0.71 + vec2<f32>(0.37, 0.71)).g;
  return a * 0.78 + b * 0.22;
}

// The light that comes up through the surface at `s` (camera-relative) along the view direction `dir`: the
// scene behind it, refracted by the wave slope `sl`, faded over the way through the water into the water's
// own colour `body`. `frag` is the fragment's position; the scene's depth samples in front of it are not
// under water, so a refracted lookup that lands on one is dropped for the straight one -- else a leg above
// the surface smears into the water behind it.
fn see_through(frag: vec4<f32>, s: vec3<f32>, dir: vec3<f32>, sl: vec2<f32>, body: vec3<f32>) -> vec3<f32> {
  let size = vec2<f32>(textureDimensions(scene_depth));
  let uv0 = frag.xy / size;
  // Straight on, to know how much water there is to bend the ray in.
  var far0 = FAR;
  for (var k = 0; k < 4; k++) {
    let d = textureLoad(scene_depth, vec2<i32>(frag.xy), k);
    if (d > 0.0 && d <= frag.z) { far0 = min(far0, dot(rel_at(uv0, d) - s, dir)); }
  }
  // Twice: what the bent ray finds may be nearer than what is straight behind, and then bends it less (or a
  // leg spreads sideways into the water next to it where it goes through the surface).
  var uv = uv0;
  var at = far0;
  for (var i = 0; i < 2; i++) {
    let bent = uv_of(s + dir * min(at, 12.0) + vec3<f32>(sl * 0.3 * clamp(at, 0.0, 8.0), 0.0));
    if (any(bent <= vec2<f32>(0.0)) || any(bent >= vec2<f32>(1.0))) { uv = uv0; break; }
    uv = bent;
    for (var k = 0; k < 4; k++) {
      let d = textureLoad(scene_depth, vec2<i32>(uv * size), k);
      if (d <= 0.0) { continue; }
      let p = rel_at(uv, d) - s;
      if (d > frag.z || p.z > 0.0) { uv = uv0; at = 0.0; break; }
      at = min(at, length(p));
    }
  }
  // The refracted ray goes down more steeply than the straight one the scene was drawn along: the water in
  // front of a point `drop` below the surface is shorter than the straight distance to it.
  let cosr = sqrt(1.0 - (1.0 - dir.z * dir.z) * WATER_ETA * WATER_ETA);
  let xyi = vec2<i32>(uv * size);
  var trans = vec3<f32>(0.0);
  var veil = vec3<f32>(0.0);
  var n = 0.0;
  for (var k = 0; k < 4; k++) {
    let d = textureLoad(scene_depth, xyi, k);
    if (d > frag.z) { continue; }
    n += 1.0;
    if (d <= 0.0) { veil += vec3<f32>(1.0); continue; } // open water: the body colour alone
    let p = rel_at(uv, d) - s;
    let geo = length(p);
    let drop = max(-p.z, 0.0);
    let len = mix(geo, min(drop / cosr, geo), smoothstep(0.0, 0.5, drop));
    let t = water_transmission(len, drop);
    trans += t;
    veil += vec3<f32>(1.0) - t;
  }
  if (n == 0.0) { return body; }
  let scene = from_target(textureSampleLevel(scene_tex, clamp_samp, uv, 0.0).rgb);
  return (scene * trans + body * veil) / n;
}

@fragment fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let xy = in.xy;
  var s = vec2<f32>(0.0);
  var jxx = 0.0; var jzz = 0.0; var jxz = 0.0;
  var cov = vec3<f32>(0.0);
  for (var c = 0u; c < {{CASCADES}}u; c++) {
    let uv = xy * U.cascInvL[c >> 2u][c & 3u];
    let dv = textureSample(derivTex, sampR, uv, c);
    let mv = textureSample(momTex, sampR, uv, c);
    let av = textureSample(dispTex, sampR, uv, c);
    s += dv.xy;
    jxx += dv.z; jzz += dv.w; jxz += av.w;
    cov += vec3<f32>(max(mv.x - dv.x * dv.x, 0.0), max(mv.y - dv.y * dv.y, 0.0), mv.z - dv.x * dv.y);
  }
  let dist = length(in.rel);
  let V = select(-in.rel / max(dist, 1e-6), -SC.fwd.xyz, SC.fwd.w > 0.5);
  let Ld = U.sun.xyz;

  let unres = U.misc.z + 0.0035 * smoothstep(30.0, 500.0, dist);
  cov.x += unres; cov.y += unres;
  let jx = max(1.0 + jxx, 0.15);
  let jz = max(1.0 + jzz, 0.15);
  let sl = vec2<f32>(s.x / jx, s.y / jz);
  // The one other swizzle: the "up" slot in the surface normal is z here, not y.
  let nrm = normalize(vec3<f32>(-sl.x, -sl.y, 1.0));
  let J = (1.0 + jxx) * (1.0 + jzz) - jxz * jxz;

  let sunE = max(Ld.z, 0.0) * 3.0 + 0.3;
  let skyUp = textureSampleLevel(env_spec, env_samp, env_uv(vec3<f32>(0.0, 0.0, 1.0)), 0.0).rgb;
  let skyN = textureSampleLevel(env_irr, env_samp, env_uv(nrm), 0.0).rgb / PI;

  // Sun glitter: an isotropic Gaussian slope distribution (Cook-Torrance with a Beckmann-style D term from
  // the same slope covariance the shading uses, not a separate anisotropic fit).
  let Hv = normalize(V + Ld);
  let hs = -Hv.xy / max(Hv.z, 1e-3);
  let dsl = hs - sl;
  let det = max(cov.x * cov.y - cov.z * cov.z, 1e-10);
  let e = (dsl.x * dsl.x * cov.y + dsl.y * dsl.y * cov.x - 2.0 * dsl.x * dsl.y * cov.z) / det;
  let pdf = exp(-0.5 * e) / (2.0 * PI * sqrt(det));
  let hz2 = Hv.z * Hv.z;
  let Dm = pdf / max(hz2 * hz2, 1e-6);
  let Fh = fresnelWater(dot(V, Hv));
  let spec = sunE * (Fh * Dm / (4.0 * max(V.z, 0.02))) * step(0.0, Ld.z);

  var R = reflect(-V, nrm);
  R.z = max(R.z, 0.02);
  R = normalize(R);
  let skyRefl = textureSampleLevel(env_spec, env_samp, env_uv(R), 0.0).rgb;
  // The planar reflection where it has one (its own alpha is the silhouette -- see reflect_uv's comment
  // and Ocean::draw's), the sky/IBL term everywhere else (open water, or reflections off/not ready, where
  // the bound texture is the 1x1 alpha-0 dummy and this mix is a no-op).
  let world = in.rel + F.cam_pos.xyz;
  let sceneRefl = textureSampleLevel(reflect_tex, clamp_samp, reflect_uv(world, nrm), 0.0);
  let refl = mix(skyRefl, from_target(sceneRefl.rgb), sceneRefl.a);
  let Fr = fresnelWater(max(dot(nrm, V), 0.0));

  var body = U.water.rgb * (skyN * 1.6 + sunE * max(Ld.z, 0.0) * 0.8);

  // Foam: instantaneous crest breaking from the Jacobian fold (no persistent clipmap -- Phase 1 drops
  // web-ocean's advected, temporally-decaying foam; see the hand-back notes), broken up by the noise
  // texture so it is not a flat wash. The fold has to be fairly severe (J well below 1, a crest actually
  // overtaking itself) before any foam shows, so whitecaps stay scattered instead of a flat wash over the
  // whole, merely choppy, surface.
  let fresh = clamp((0.55 - J) * 4.0, 0.0, 1.0);
  let cover = clamp(fresh * U.misc.w, 0.0, 1.5);
  let pat = foamPattern(xy, U.center.w);
  let fw = fwidth(pat) + 0.03;
  let fm = smoothstep(1.0 - cover - fw, 1.0 - cover + fw, pat);
  let foamMask = clamp(fm * smoothstep(0.0, 0.5, cover), 0.0, 1.0);
  let foamAlb = vec3<f32>(0.85, 0.9, 0.93);
  let foamLit = foamAlb * (sunE * max(dot(nrm, Ld), 0.0) * 0.3 + skyN * 1.2);

  if (U.ext.w > 0.5) { body = see_through(in.pos, in.rel, -V, sl, body); }
  var col = body * (1.0 - Fr) + refl * Fr + spec;
  col = mix(col, foamLit, foamMask * 0.95);

  // Beer-Lambert-ish aerial haze towards the horizon, with the water's own colour (a cheap stand-in for
  // distance absorption; see the hand-back notes on the Phase 2 depth-aware version).
  let hz = exp(-dist / 4000.0);
  col = mix(U.water.rgb, col, clamp(hz + 0.4, 0.0, 1.0));
  return vec4<f32>(to_target(col), U.water.a);
}
)WGSL";

// The sky as the background while the ocean is on, for a PERSPECTIVE camera (new, not from web-ocean,
// which builds its own atmosphere for this instead -- see this file's top comment): a fullscreen triangle
// whose vertex shader hands each corner a world-space view ray (reconstructed from the camera's basis and
// tan(fov/2), via SkyU -- see Ocean::draw_sky's comment for the derivation), interpolated correctly across
// the triangle because every corner's clip w is the same (1.0); the fragment shader samples the same
// image-based-lighting group the surface reads (group 1), so the background is exactly the sky the ocean
// reflects. Drawn first, before the opaque model, with no depth write: the renderer already clears depth
// to the far plane (reversed-Z), so it is naturally drawn over wherever nothing else is, and whatever is
// behind the model would have won anyway. Orthographic cameras keep the flat colour (set_ocean's own
// Renderer::set_background call) instead: an orthographic projection's rays are parallel, so the "right"
// answer there already IS one flat colour, not a per-pixel gradient.
inline constexpr const char *kOceanSkyBgWGSL = R"WGSL(
struct Frame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    light_dir: vec4<f32>,
    params: vec4<f32>,
    clip_info: vec4<u32>,
    clip: array<vec4<f32>, 6>,
    cap_color: vec4<f32>,
    fx: vec4<f32>,
    fx_info: vec4<u32>,
    env_rot: array<vec4<f32>, 3>,
};
@group(0) @binding(0) var<uniform> F: Frame;
const PI: f32 = 3.14159265358979;

struct SkyU {
  camRight: vec4<f32>, // world xyz * tan(fovX / 2), w unused
  camUp:    vec4<f32>, // world xyz * tan(fovY / 2), w unused
  camFwd:   vec4<f32>, // world xyz (unit), w unused
};
@group(1) @binding(0) var<uniform> S: SkyU;

// The SAME slot number (2), and the same bind group object, as the main pipeline's own environment group
// (and the ocean surface's -- see ocean_gpu.h's constructor comment for why).
@group(2) @binding(0) var env_samp: sampler;
@group(2) @binding(1) var env_spec: texture_2d<f32>;

fn env_uv(d: vec3<f32>) -> vec2<f32> {
  let e = normalize(vec3<f32>(dot(F.env_rot[0].xyz, d), dot(F.env_rot[1].xyz, d), dot(F.env_rot[2].xyz, d)));
  return vec2<f32>(atan2(e.x, -e.z) / (2.0 * PI) + 0.5, acos(clamp(e.y, -1.0, 1.0)) / PI);
}

struct VO { @builtin(position) pos: vec4<f32>, @location(0) dir: vec3<f32> };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  // The standard oversized fullscreen triangle: i in 0..2 -> NDC (-1,-1), (3,-1), (-1,3), which covers
  // the [-1,1] viewport exactly once each (the extra area outside it is clipped).
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o: VO;
  o.pos = vec4<f32>(p, 0.0, 1.0);
  o.dir = S.camFwd.xyz + p.x * S.camRight.xyz + p.y * S.camUp.xyz;
  return o;
}

@fragment fn fs(in: VO) -> @location(0) vec4<f32> {
  let c = textureSampleLevel(env_spec, env_samp, env_uv(normalize(in.dir)), 0.0).rgb;
  if ((F.fx_info.y & 1u) != 0u) { return vec4<f32>(c, 1.0); } // FX_LINEAR, the HDR target
  let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  return vec4<f32>(select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3<f32>(0.0031308)), 1.0);
}
)WGSL";

} // namespace adacpp::render::detail
