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
    // `frame_layout` (group 0, the Frame uniform) and `env_layout` (the renderer's group 2, Environment::
    // layout()) are the renderer's own; the ocean's pipelines put the environment at the SAME group
    // number (2) the main pipeline does, with the ocean's own data at group 1 instead (never group 2):
    // group 2 is set once for the whole frame and never re-set per draw, so the ocean draws must leave it
    // exactly as the main pipeline already expects, where group 1 (the main pipeline's vertex-pulling
    // data there) is re-set fresh before every opaque/transparent draw regardless of what the ocean left
    // there. Renderer::Impl passes its own frame_bind / environment->bind() straight through to draw().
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

    // The sky as the background, for a perspective camera: a fullscreen pass drawn first in the pass
    // (before the opaque model), replacing the flat background colour with a per-pixel view-ray sample of
    // the same environment the surface reflects. Does nothing (the caller's existing flat background
    // shows through) when the ocean is off, or `ortho` is true (see ocean_shaders.h's kOceanSkyBgWGSL for
    // why orthographic keeps the flat colour). `view` / `proj_gl` are the renderer's own camera matrices
    // (Renderer::Impl::view / ::proj: column-major, OpenGL-convention proj, the same ones set_camera()
    // takes), read directly -- no swizzle needed, this derives the camera's world-space basis from them
    // the same way Renderer::Impl::write_frame derives cam_pos / fwd.
    void draw_sky(WGPURenderPassEncoder pass, WGPUBindGroup frame_bind, WGPUBindGroup env_bind,
                  WGPUTextureFormat color_format, WGPUTextureFormat depth_format, uint32_t sample_count,
                  const std::array<float, 16> &view, const std::array<float, 16> &proj_gl, bool ortho);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace adacpp::render::detail
