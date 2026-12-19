// The ocean (effects.h OceanDesc, Renderer::set_ocean) needs a GPU: the FFT simulation's compute pipelines
// and the surface's render pipeline (ocean_shaders.h, ocean_gpu.h) are built and run for real, and the
// drawn image is read back and checked. Skips itself (exit code 77) on a machine with no adapter, like
// test_render_scene.cpp. Built and registered with ctest by src/render/CMakeLists.txt (pixi run -e render
// test-render).
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "native_device.h"
#include "renderer.h"

using namespace adacpp::render;

namespace {

int failures = 0, checks = 0;

void check(bool ok, const char *what, int line) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAILED line %d: %s\n", line, what);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

using Mat4 = std::array<float, 16>;
using Vec3 = std::array<float, 3>;

// A right-handed look-at view matrix (column-major, the convention set_camera/write_frame use: row 0 =
// world-space "right", row 1 = "up", row 2 = "-forward", translation = -R*eye). Lets the reflection test
// below use a grazing, off-axis camera -- the Stage's own top-down orthographic one is exactly on the
// mirror's axis, where a reflected point always lands on the SAME screen pixel as the real one (so a
// reflection can never be told apart from direct occlusion there; see that test's own comment).
Mat4 look_at(const Vec3 &eye, const Vec3 &target, const Vec3 &up) {
    auto sub = [](const Vec3 &a, const Vec3 &b) { return Vec3{a[0] - b[0], a[1] - b[1], a[2] - b[2]}; };
    auto norm = [](Vec3 v) {
        const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        return Vec3{v[0] / l, v[1] / l, v[2] / l};
    };
    auto cross = [](const Vec3 &a, const Vec3 &b) {
        return Vec3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    };
    auto dot = [](const Vec3 &a, const Vec3 &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    const Vec3 fwd = norm(sub(target, eye));
    const Vec3 right = norm(cross(fwd, up));
    const Vec3 up2 = cross(right, fwd);
    Mat4 m{};
    m[0] = right[0];
    m[4] = right[1];
    m[8] = right[2];
    m[1] = up2[0];
    m[5] = up2[1];
    m[9] = up2[2];
    m[2] = -fwd[0];
    m[6] = -fwd[1];
    m[10] = -fwd[2];
    m[12] = -dot(right, eye);
    m[13] = -dot(up2, eye);
    m[14] = dot(fwd, eye);
    m[15] = 1;
    return m;
}

// An OpenGL-convention perspective projection (set_camera remaps it to WebGPU's reversed-Z), as
// test_render_scene.cpp's own Stage::perspective derives it: square pixels (aspect baked in), vertical
// `fov_deg`.
Mat4 perspective_proj(float fov_deg, float aspect, float n, float f) {
    const float focal = 1.0f / std::tan(fov_deg * 3.14159265f / 360.0f);
    Mat4 proj{};
    proj[0] = focal / aspect;
    proj[5] = focal;
    proj[10] = (f + n) / (n - f);
    proj[11] = -1;
    proj[14] = 2 * f * n / (n - f);
    return proj;
}

// A top-down orthographic view of the water from z = 10, as test_render_scene.cpp's own Stage: simple
// enough that "the ocean drew something" and "it keeps the model above the surface untouched" are a matter
// of reading a handful of pixels.
struct Stage {
    static constexpr uint32_t kSize = 128;
    Renderer r;
    OffscreenTarget target;
    float half;

    Stage(NativeDevice &dev, float half_extent)
        : r(dev.device(), OffscreenTarget::kFormat), target(dev, kSize, kSize), half(half_extent) {
        const Mat4 view{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -10, 1};
        Mat4 proj{};
        proj[0] = 1.0f / half;
        proj[5] = 1.0f / half;
        proj[10] = -2.0f / 99.9f;
        proj[14] = -100.1f / 99.9f;
        proj[15] = 1;
        r.set_camera(view.data(), proj.data(), true);
        r.set_background(10 / 255.0f, 20 / 255.0f, 30 / 255.0f);
    }
    void draw() {
        r.render(target.view(), kSize, kSize);
    }
    std::array<int, 4> at(uint32_t px, uint32_t py) {
        const auto image = target.read_rgba();
        const uint8_t *c = &image[(size_t(py) * kSize + px) * 4];
        return {c[0], c[1], c[2], c[3]};
    }
    std::array<int, 4> center() {
        return at(kSize / 2, kSize / 2);
    }
};

void test_ocean_draws_and_animates(NativeDevice &dev) {
    Stage s(dev, 50.0f);
    s.draw();
    const auto bg = s.center();
    CHECK(bg[0] == 10 && bg[1] == 20 && bg[2] == 30); // nothing on: the plain background
    CHECK(!s.r.animating());

    EnvironmentDesc env;
    env.enabled = true; // isolates the ocean's own shading from set_ocean's environment auto-wiring
    s.r.set_environment(env);
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.level_z = 0.0f;
    ocean.wind_speed = 10.0f;
    ocean.water_color = {0.02f, 0.3f, 0.4f}; // a saturated, unmistakable teal: not the grey background
    ocean.opacity = 1.0f;
    ocean.quality = OceanQuality::Low;
    s.r.set_ocean(ocean);
    CHECK(s.r.animating()); // it keeps redrawing while it is on
    s.r.set_time(0.0);
    s.draw();
    const auto on0 = s.center();
    CHECK(!(on0[0] == 10 && on0[1] == 20 && on0[2] == 30)); // the ocean drew over the background
    // Teal: green and blue well above red.
    CHECK(on0[1] > on0[0] + 5);
    CHECK(on0[2] > on0[0] + 5);

    // It animates: a later time looks different somewhere on the (necessarily choppy) surface, even
    // though the camera and the water colour did not change.
    bool any_pixel_moved = false;
    s.r.set_time(0.0);
    s.draw();
    const auto frame0 = s.target.read_rgba();
    s.r.set_time(3.0);
    s.draw();
    const auto frame1 = s.target.read_rgba();
    for (size_t i = 0; i < frame0.size() && !any_pixel_moved; ++i)
        any_pixel_moved = frame0[i] != frame1[i];
    CHECK(any_pixel_moved);

    ocean.enabled = false;
    s.r.set_ocean(ocean);
    CHECK(!s.r.animating());
    s.draw();
    CHECK(s.center()[0] == 10 && s.center()[1] == 20 && s.center()[2] == 30); // back to the plain background
}

// Both quality tiers build and draw without error (the FFT resolution / cascade count is baked into the
// WGSL per tier -- see ocean_gpu.cpp's expand()).
void test_quality_tiers(NativeDevice &dev) {
    for (OceanQuality q : {OceanQuality::Low, OceanQuality::High}) {
        Stage s(dev, 50.0f);
        OceanDesc ocean;
        ocean.enabled = true;
        ocean.quality = q;
        s.r.set_ocean(ocean);
        s.r.set_time(1.0);
        s.draw();
        const auto c = s.center();
        CHECK(!(c[0] == 10 && c[1] == 20 && c[2] == 30));
    }
}

// The largest increase in any one pixel's red channel from `before` to `after` (same camera, same scene,
// nothing else changed between the two draws that produced them): whether reflections being on moved any
// pixel's colour at all towards the plate's, wherever in the frame that turns out to land, with no need to
// classify a pixel as "water" / "sky" / "the plate's own silhouette" first.
int max_red_increase(const std::vector<uint8_t> &before, const std::vector<uint8_t> &after) {
    int best = 0;
    for (size_t i = 0; i < before.size(); i += 4) {
        const int d = int(after[i]) - int(before[i]);
        if (d > best)
            best = d;
    }
    return best;
}

// The planar reflection (OceanDesc::reflections, Phase 2): on at High quality, a bright red plate held
// above and beyond the water's horizon moves some pixel's red channel up from where it was with
// reflections off (or, at Low quality, where it is regardless -- see reflection_scale_for, which this
// quality tier never reflects at). A grazing, off-axis camera is used, not the Stage's own top-down
// orthographic one: looking straight down the mirror's axis, a reflected point always lands on the exact
// same screen pixel as the real one (see look_at's own comment), so there everything the reflection could
// possibly show is already covered by the plate's own direct silhouette and the two can never be told
// apart. Also checks an EMPTY scene (no instances at all) with reflections on at High quality draws
// without crashing: the reflection pass's own cull sees zero opaque instances and must do nothing, not
// read past the end of an empty compacted-visible buffer.
void test_reflections_on_off_and_empty_scene(NativeDevice &dev) {
    Stage s(dev, 80.0f);
    // A grazing view from behind and above the origin, toward it and a little beyond.
    const Mat4 view = look_at({0, -25, 12}, {0, 0, 0}, {0, 0, 1});
    const Mat4 proj = perspective_proj(70.0f, 1.0f, 0.1f, 300.0f);
    s.r.set_camera(view.data(), proj.data(), false);

    // An unlit, double-sided red wall, elevated well above the water and beyond the origin (+y): a plain
    // vertical quad facing back toward the camera.
    const float plate[] = {-10, 20, 6, 10, 20, 6, 10, 20, 20, -10, 20, 20};
    const uint32_t plate_indices[] = {0, 1, 2, 0, 2, 3};
    GeometryDesc gd;
    gd.positions = plate;
    gd.vertex_count = 4;
    gd.indices = plate_indices;
    gd.index_count = 6;
    const uint32_t geometry = s.r.add_geometry(gd);
    const uint32_t instance = s.r.add_instance(geometry);
    InstanceDesc id;
    id.color = {1, 0, 0, 1};
    id.flags = kUnlit | kDoubleSided;
    s.r.set_instance(instance, id);

    OceanDesc ocean;
    ocean.enabled = true;
    ocean.level_z = 0.0f;
    ocean.quality = OceanQuality::High;
    ocean.reflections = false;
    s.r.set_ocean(ocean);
    s.r.set_time(0.0);
    s.draw();
    const auto off = s.target.read_rgba();

    ocean.reflections = true;
    s.r.set_ocean(ocean);
    s.draw();
    const auto on = s.target.read_rgba();
    CHECK(max_red_increase(off, on) > 10); // a solid margin: on genuinely reflects the plate somewhere

    // Low quality never reflects, even asked to: at that tier, reflections on vs off draws the same image
    // (the wave simulation itself differs between quality tiers regardless of reflections, so this compares
    // Low-on against Low-off, not against the High-quality "off" above).
    ocean.quality = OceanQuality::Low;
    ocean.reflections = false;
    s.r.set_ocean(ocean);
    s.draw();
    const auto low_off = s.target.read_rgba();
    ocean.reflections = true;
    s.r.set_ocean(ocean);
    s.draw();
    const auto low_on = s.target.read_rgba();
    CHECK(max_red_increase(low_off, low_on) <= 2); // MSAA/float noise only, no reflection contribution

    // An empty scene (the plate removed) with reflections on at High quality: the reflection pass's own
    // cull must handle zero opaque instances without reading past an empty compacted-visible buffer.
    s.r.remove_instance(instance);
    s.r.remove_geometry(geometry);
    ocean.quality = OceanQuality::High;
    s.r.set_ocean(ocean);
    s.draw(); // must not crash
    CHECK(true);
}

// A second set_ocean call, while the ocean is already enabled, must move the water: level_z is read
// fresh from OceanDesc every frame (Ocean::simulate -> write_ocean_uniform), with no "only on enable"
// gate anywhere in the path. Proven here without reflections or a grazing camera at all, with the
// Stage's own top-down orthographic view: a flat plate at z = 5 is occluded by the opaque pass when the
// water is below it (level_z = 0 < 5, the plate nearer the camera wins the depth test) and must become
// occluded BY the water once a later call raises the water above it (level_z = 7 > 5, the water surface
// is now the nearer one) -- the two states can only differ if the second set_ocean call's level_z
// actually reached this frame's draw.
void test_level_update_while_enabled_moves_the_water(NativeDevice &dev) {
    Stage s(dev, 50.0f);
    const float plate[] = {-10, -10, 5, 10, -10, 5, 10, 10, 5, -10, 10, 5};
    const uint32_t plate_indices[] = {0, 1, 2, 0, 2, 3};
    GeometryDesc gd;
    gd.positions = plate;
    gd.vertex_count = 4;
    gd.indices = plate_indices;
    gd.index_count = 6;
    const uint32_t geometry = s.r.add_geometry(gd);
    const uint32_t instance = s.r.add_instance(geometry);
    InstanceDesc id;
    id.color = {1, 0, 0, 1};
    id.flags = kUnlit | kDoubleSided;
    s.r.set_instance(instance, id);

    OceanDesc ocean;
    ocean.enabled = true;
    ocean.level_z = 0.0f; // below the plate (z = 5): the plate wins the depth test, drawn opaquely first
    s.r.set_ocean(ocean);
    s.r.set_time(0.0);
    s.draw();
    const auto below = s.center(); // the plate's own red, not the water

    ocean.level_z = 7.0f; // above the plate (z = 5) but clear of the Stage's own camera (z = 10): an
                          // ordinary second call, same as a live UI change -- NOT a fresh enable
    s.r.set_ocean(ocean);
    s.draw();
    const auto above = s.center(); // the water, now nearer the camera than the plate, must occlude it

    CHECK(below[0] > 150 && below[1] < 50); // sanity: the plate really was visible (red) first
    CHECK(above[0] != below[0] || above[1] != below[1] || above[2] != below[2]); // the update moved it
    CHECK(above[1] > above[0]); // the water, teal-ish (its default colour), not the plate's red
}

// Regression for a bug where turning the ocean on in a host that had already called set_background
// (as every host does routinely, just to mirror its own scene's background colour, e.g. the viewer's
// SceneSync on frame 1) never got its auto sky/environment wiring: set_background used to mark
// env_touched_by_host, so set_ocean's guard treated that routine call as the host having deliberately
// taken over the environment, and silently left it disabled -- the ocean still drew (with its own
// water colour) but fully unlit, which is easy to miss visually against a dark background.
void test_ocean_enables_environment_after_routine_set_background(NativeDevice &dev) {
    Stage s(dev, 50.0f); // the constructor already calls set_background, like a real host does
    CHECK(!s.r.environment().enabled);
    OceanDesc ocean;
    ocean.enabled = true;
    s.r.set_ocean(ocean);
    CHECK(s.r.environment().enabled); // set_ocean's own auto-wiring must still have kicked in
    s.draw();                         // and must not crash with that environment now in play

    ocean.enabled = false;
    s.r.set_ocean(ocean);
    CHECK(!s.r.environment().enabled); // turning it off restores the no-environment default
}

// Renderer::set_ocean sanitizes bad input instead of crashing or hanging the simulation.
void test_bad_input_does_not_crash(NativeDevice &dev) {
    Stage s(dev, 50.0f);
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.wind_speed = -100.0f;
    ocean.fetch = -1.0f;
    ocean.swell_period = 0.0f;
    ocean.patch_size = 0.0f;
    s.r.set_ocean(ocean);
    s.r.set_time(0.5);
    s.draw(); // must not crash or hang
    CHECK(true);
}

} // namespace

int main() {
    std::unique_ptr<NativeDevice> dev;
    try {
        dev = std::make_unique<NativeDevice>();
    } catch (const std::exception &e) {
        std::printf("SKIPPED: no adapter to draw with (%s)\n", e.what());
        return 77;
    }
    std::printf("adapter: %s (%s)\n", dev->info().device.c_str(), dev->info().backend.c_str());
    test_ocean_draws_and_animates(*dev);
    test_quality_tiers(*dev);
    test_reflections_on_off_and_empty_scene(*dev);
    test_level_update_while_enabled_moves_the_water(*dev);
    test_ocean_enables_environment_after_routine_set_background(*dev);
    test_bad_input_does_not_crash(*dev);
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
