// adacpp_render_ocean_demo: the ocean environment (effects.h OceanDesc) on a small synthetic jacket-like
// structure (four legs below the waterline, a deck above it), rendered headless to PNG stills and timed.
// Not real model data -- a stand-in with the one property the ocean needs to show off: parts above AND
// below z = 0.
//
//   adacpp_render_ocean_demo <out_dir> [--size WxH] [--bench N] [--backend B]
//
// Writes <out_dir>/{off,on-eye-low,on-eye-high,on-above-low,on-above-high}.png and prints each tier's
// mean frame time (ms) over --bench frames as it goes.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include "glb_scene.h"
#include "native_device.h"
#include "renderer.h"

using namespace adacpp::render;

namespace {

struct Mesh {
    std::vector<float> positions, normals;
    std::vector<uint32_t> indices;
};

Mesh box(float x0, float y0, float z0, float x1, float y1, float z1) {
    Mesh m;
    auto quad = [&](std::array<float, 3> o, std::array<float, 3> u, std::array<float, 3> v, std::array<float, 3> n) {
        const uint32_t b = uint32_t(m.positions.size() / 3);
        for (int c = 0; c < 4; ++c) {
            const float a = (c == 1 || c == 2) ? 1.0f : 0.0f, d = c >= 2 ? 1.0f : 0.0f;
            for (int k = 0; k < 3; ++k) {
                m.positions.push_back(o[k] + a * u[k] + d * v[k]);
                m.normals.push_back(n[k]);
            }
        }
        m.indices.insert(m.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
    };
    const float dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    quad({x0, y0, z1}, {dx, 0, 0}, {0, dy, 0}, {0, 0, 1});
    quad({x0, y1, z0}, {dx, 0, 0}, {0, -dy, 0}, {0, 0, -1});
    quad({x0, y0, z0}, {dx, 0, 0}, {0, 0, dz}, {0, -1, 0});
    quad({x1, y1, z0}, {-dx, 0, 0}, {0, 0, dz}, {0, 1, 0});
    quad({x1, y0, z0}, {0, dy, 0}, {0, 0, dz}, {1, 0, 0});
    quad({x0, y1, z0}, {0, -dy, 0}, {0, 0, dz}, {-1, 0, 0});
    return m;
}

// A tube along z from z0 to z1, radius r around (x, y), capped (a jacket leg or brace stub).
Mesh cylinder_z(float x, float y, float z0, float z1, float r, int n = 24) {
    Mesh m;
    for (int i = 0; i <= n; ++i) {
        const float a = 2.0f * 3.14159265f * i / n, c = std::cos(a), s = std::sin(a);
        for (float z : {z0, z1}) {
            m.positions.insert(m.positions.end(), {x + r * c, y + r * s, z});
            m.normals.insert(m.normals.end(), {c, s, 0});
        }
    }
    for (uint32_t i = 0; i < uint32_t(n); ++i) {
        const uint32_t a = i * 2, b = a + 1, c = a + 2, d = a + 3;
        m.indices.insert(m.indices.end(), {a, c, d, a, d, b});
    }
    for (int side = 0; side < 2; ++side) {
        const float z = side ? z1 : z0, nz = side ? 1.0f : -1.0f;
        const uint32_t centre = uint32_t(m.positions.size() / 3);
        m.positions.insert(m.positions.end(), {x, y, z});
        m.normals.insert(m.normals.end(), {0, 0, nz});
        for (int i = 0; i <= n; ++i) {
            const float a = 2.0f * 3.14159265f * i / n;
            m.positions.insert(m.positions.end(), {x + r * std::cos(a), y + r * std::sin(a), z});
            m.normals.insert(m.normals.end(), {0, 0, nz});
        }
        for (uint32_t i = 0; i < uint32_t(n); ++i)
            if (side)
                m.indices.insert(m.indices.end(), {centre, centre + 1 + i, centre + 2 + i});
            else
                m.indices.insert(m.indices.end(), {centre, centre + 2 + i, centre + 1 + i});
    }
    return m;
}

void add(Renderer &r, const Mesh &m, std::array<float, 4> color, float metal, float rough) {
    GeometryDesc g;
    g.positions = m.positions.data();
    g.vertex_count = m.positions.size() / 3;
    g.normals = m.normals.data();
    g.indices = m.indices.data();
    g.index_count = m.indices.size();
    const uint32_t inst = r.add_instance(r.add_geometry(g));
    InstanceDesc d;
    d.color = color;
    d.metalness = metal;
    d.roughness = rough;
    r.set_instance(inst, d);
}

// Legs from z = -30 (seabed-ish) to z = +14 (above the waterline), diagonal braces, a deck plate on top:
// a small, unmistakably offshore silhouette that straddles z = 0.
void build_jacket(Renderer &r) {
    const std::array<float, 4> steel{0.75f, 0.6f, 0.08f, 1}; // offshore yellow, a placeholder (Phase 3)
    const float legs[4][2] = {{-6, -6}, {6, -6}, {6, 6}, {-6, 6}};
    for (auto &l : legs)
        add(r, cylinder_z(l[0], l[1], -30.0f, 14.0f, 0.6f), steel, 0.2f, 0.45f);
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) % 4;
        for (float z0 : {-20.0f, -4.0f}) {
            Mesh brace = cylinder_z(0, 0, 0, std::sqrt((legs[j][0] - legs[i][0]) * (legs[j][0] - legs[i][0]) +
                                                       (legs[j][1] - legs[i][1]) * (legs[j][1] - legs[i][1]) + 36.0f),
                                    0.22f, 10);
            // Rotate + translate the brace from local z-axis onto the leg-to-leg diagonal; cheap and good
            // enough for a demo silhouette, not a real member.
            const float dx = legs[j][0] - legs[i][0], dy = legs[j][1] - legs[i][1], dz = 6.0f;
            const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
            const float ax = dx / len, ay = dy / len, az = dz / len;
            for (size_t v = 0; v < brace.positions.size(); v += 3) {
                const float t = brace.positions[v + 2];
                const float px = brace.positions[v], py = brace.positions[v + 1];
                brace.positions[v] = legs[i][0] + ax * t + px;
                brace.positions[v + 1] = legs[i][1] + ay * t + py;
                brace.positions[v + 2] = z0 + az * t;
            }
            add(r, brace, steel, 0.2f, 0.45f);
        }
    }
    add(r, box(-7.5f, -7.5f, 14.0f, 7.5f, 7.5f, 15.0f), {0.55f, 0.55f, 0.58f, 1}, 0.1f, 0.6f); // deck plate
    add(r, box(-3.0f, -3.0f, 15.0f, 3.0f, 3.0f, 20.0f), {0.62f, 0.63f, 0.66f, 1}, 0.0f, 0.8f); // a module on deck
}

bool save(const std::filesystem::path &path, std::vector<uint8_t> rgba, uint32_t w, uint32_t h) {
    if (!stbi_write_png(path.string().c_str(), int(w), int(h), 4, rgba.data(), int(w * 4))) {
        std::fprintf(stderr, "failed to write %s\n", path.string().c_str());
        return false;
    }
    return true;
}

double time_frames(Renderer &r, NativeDevice &dev, OffscreenTarget &t, uint32_t w, uint32_t h, int n,
                   double t0 = 10.0) {
    r.render(t.view(), w, h);
    dev.wait_idle();
    const auto start = std::chrono::steady_clock::now();
    for (int f = 0; f < n; ++f) {
        r.set_time(t0 + f / 60.0);
        r.render(t.view(), w, h);
        dev.wait_idle();
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / n;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <out_dir> [--size WxH] [--bench N] [--backend B]\n", argv[0]);
        return 2;
    }
    const std::filesystem::path out = argv[1];
    uint32_t w = 1280, h = 720;
    int bench = 60;
    std::string backend = "auto";
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--size" && i + 1 < argc)
            std::sscanf(argv[++i], "%ux%u", &w, &h);
        else if (a == "--bench" && i + 1 < argc)
            bench = std::atoi(argv[++i]);
        else if (a == "--backend" && i + 1 < argc)
            backend = argv[++i];
    }
    try {
        std::filesystem::create_directories(out);
        NativeDevice dev(backend);
        std::fprintf(stderr, "adapter: %s (%s)\n", dev.info().device.c_str(), dev.info().backend.c_str());
        Renderer r(dev.device(), OffscreenTarget::kFormat);
        build_jacket(r);
        r.set_lighting(1.2f, 1.0f);
        OffscreenTarget t(dev, w, h);

        // Eye level, near the waterline, close to a leg.
        const float eye_eye[3] = {14.0f, -14.0f, 3.0f}, eye_target[3] = {0.0f, 0.0f, 0.0f};
        // From above, at a distance: the whole jacket and a wide patch of sea.
        const float above_eye[3] = {60.0f, -60.0f, 55.0f}, above_target[3] = {0.0f, 0.0f, 0.0f};
        const Camera fit = frame_bounds(r.bounds(), {1, -1, 0.3f}, {0, 0, 1}, 50.0f, float(w) / float(h));
        const Camera eye_cam = look_at(eye_eye, eye_target, {0, 0, 1}, 60.0f, float(w) / float(h), fit.proj);
        const Camera above_cam = look_at(above_eye, above_target, {0, 0, 1}, 45.0f, float(w) / float(h), fit.proj);

        auto shoot = [&](const char *name, const Camera &cam, bool ocean_on, OceanQuality q) {
            r.set_camera(cam.view.data(), cam.proj.data(), false);
            OceanDesc ocean;
            ocean.enabled = ocean_on;
            ocean.level_z = 0.0f;
            ocean.wind_speed = 10.0f;
            ocean.swell_hs = 1.2f;
            ocean.swell_period = 8.0f;
            ocean.water_color = {0.015f, 0.09f, 0.12f};
            ocean.absorption = 0.18f;
            ocean.opacity = 1.0f;
            ocean.quality = q;
            r.set_ocean(ocean);
            r.set_time(10.0);
            r.render(t.view(), w, h);
            save(out / (std::string(name) + ".png"), t.read_rgba(), w, h);
            if (ocean_on && bench > 0) {
                const double ms = time_frames(r, dev, t, w, h, bench);
                std::fprintf(stderr, "%s: %.2f ms/frame (%s quality) over %d frames\n", name, ms,
                            q == OceanQuality::Low ? "low" : "high", bench);
            }
        };

        shoot("off-eye", eye_cam, false, OceanQuality::Low);
        shoot("off-above", above_cam, false, OceanQuality::Low);
        shoot("on-eye-low", eye_cam, true, OceanQuality::Low);
        shoot("on-eye-high", eye_cam, true, OceanQuality::High);
        shoot("on-above-low", above_cam, true, OceanQuality::Low);
        shoot("on-above-high", above_cam, true, OceanQuality::High);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
