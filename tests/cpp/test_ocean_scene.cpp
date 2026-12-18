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
    test_ocean_enables_environment_after_routine_set_background(*dev);
    test_bad_input_does_not_crash(*dev);
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
