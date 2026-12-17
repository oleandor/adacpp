// GPU side of the ocean environment (effects.h OceanDesc): the Tessendorf FFT spectrum (ocean_shaders.h,
// ported from web-ocean), the surface mesh, and the render pipeline that draws it. Internal to the
// renderer, the same way effects_gpu.h's Environment/PostChain/Particles are; see ocean_shaders.h for what
// is ported, what is new, and what is dropped from web-ocean.
#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include "effects.h"
#include "gpu.h"

namespace adacpp::render::detail {

class Ocean {
public:
    // `frame_layout` / `env_layout` are the renderer's own bind group 0 (Frame uniform) and image-based
    // lighting group (Environment::layout()): the ocean's pipeline is built against them directly, so it
    // can be drawn into the main pass without disturbing what is already bound there (Renderer::Impl
    // passes its own frame_bind / environment->bind() straight through to draw()).
    Ocean(WGPUDevice device, WGPUQueue queue, WGPUBindGroupLayout frame_layout, WGPUBindGroupLayout env_layout);
    ~Ocean();
    Ocean(const Ocean &) = delete;
    Ocean &operator=(const Ocean &) = delete;

    // `desc` is taken as given (Renderer::set_ocean sanitizes it first, see fx::sanitize_ocean).
    void set_desc(const OceanDesc &desc);
    const OceanDesc &desc() const;
    bool enabled() const;

    // Runs this frame's spectrum evolution + inverse FFT, and writes the uniform draw() will use (cheap
    // enough to call every frame the ocean is on; does nothing when it is not). Call once per render(),
    // before the pass that draws the surface, once `cam_pos` (the frame's camera position) is known.
    void simulate(WGPUCommandEncoder enc, double time, const std::array<float, 3> &cam_pos);

    // Draws the surface into the pass already open, leaving bind groups 0 (frame) and 1 (environment) as
    // the caller had them (both are re-set defensively before the draw) and its own group 2 set after.
    void draw(WGPURenderPassEncoder pass, WGPUBindGroup frame_bind, WGPUBindGroup env_bind,
              WGPUTextureFormat color_format, WGPUTextureFormat depth_format, uint32_t sample_count);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace adacpp::render::detail
