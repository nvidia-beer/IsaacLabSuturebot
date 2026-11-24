"""Public camera-buffer steel shading, with four separately shaded samples.

The diffuse Newton camera currently omits specular reflection. This pass uses
its actual world normals, visibility and camera rays to reflect an analytic
studio environment. It is an illustrative optical model, not calibrated metal
or indirect multi-bounce illumination. No installed renderer code is patched.
"""

import warp as wp


@wp.func
def _srgb(linear: float):
    value = wp.clamp(linear, 0.0, 1.0)
    if value <= 0.0031308:
        return 12.92 * value
    return 1.055 * wp.pow(value, 1.0 / 2.4) - 0.055


@wp.func
def _steel(normal: wp.vec3, view: wp.vec3, roughness: float):
    n = wp.normalize(normal)
    v = wp.normalize(view)
    if wp.dot(n, v) < 0.0:
        n = -n
    cosine = wp.clamp(wp.dot(n, v), 0.0, 1.0)
    reflection = 2.0 * cosine * n - v
    # Broad operating-light reflections and darker lower surroundings give
    # steel its recognizable bright/dark bands. Roughness broadens the lobes.
    key = wp.normalize(wp.vec3(-0.45, -0.25, 1.0))
    fill = wp.normalize(wp.vec3(0.8, 0.35, 0.7))
    spread = wp.max(roughness * roughness, 0.012)
    key_light = 4.0 * wp.exp((wp.dot(reflection, key) - 1.0) / spread)
    fill_light = 1.8 * wp.exp((wp.dot(reflection, fill) - 1.0) / (2.0 * spread))
    # Endoscope illumination travels with the viewing direction. Its finite
    # angular size produces a broad specular band on the small curved needle.
    camera_light = 2.4 * wp.exp((wp.dot(reflection, v) - 1.0) / (0.08 + spread))
    upward = wp.clamp(reflection[2] * 0.5 + 0.5, 0.0, 1.0)
    environment = (1.0 - upward) * wp.vec3(0.14, 0.10, 0.085) + upward * wp.vec3(0.65, 0.68, 0.72)
    environment += (key_light + camera_light) * wp.vec3(1.0, 0.98, 0.94) + fill_light * wp.vec3(0.86, 0.93, 1.0)
    fresnel = wp.vec3(0.62, 0.64, 0.67) + wp.pow(1.0 - cosine, 5.0) * wp.vec3(0.38, 0.36, 0.33)
    radiance = wp.cw_mul(fresnel, environment)
    return wp.vec3(
        radiance[0] / (1.0 + radiance[0]), radiance[1] / (1.0 + radiance[1]), radiance[2] / (1.0 + radiance[2])
    )


@wp.kernel(enable_backward=False)
def resolve_metal_samples(
    hdr: wp.array3d[wp.vec3],
    normals: wp.array3d[wp.vec3],
    shapes: wp.array3d[wp.uint32],
    depths: wp.array3d[float],
    rays: wp.array4d[wp.vec3],
    cameras: wp.array[wp.transform],
    roughness: wp.array[float],
    colors: wp.array3d[wp.uint32],
    depth: wp.array3d[float],
):
    world, y, x = wp.tid()
    total = wp.vec3(0.0)
    nearest = float(1e10)  # noqa: UP018 -- mutable Warp loop accumulator
    for sy in range(2):
        for sx in range(2):
            yy, xx = 2 * y + sy, 2 * x + sx
            distance = depths[world, yy, xx]
            color = hdr[world, yy, xx]
            if distance < 0.0:
                # Linear equivalent of the explicit surgical background.
                color = wp.vec3(0.05448, 0.09531, 0.11193)
            else:
                nearest = wp.min(nearest, distance)
                shape = int(shapes[world, yy, xx])
                if shape >= 0 and shape < roughness.shape[0]:
                    material = roughness[shape]
                    if material >= 0.0:
                        ray = wp.transform_vector(cameras[world], rays[yy, xx, 0, 1])
                        color = _steel(normals[world, yy, xx], -ray, material)
            total += color
    total *= 0.25
    r = wp.uint32(wp.round(255.0 * _srgb(total[0])))
    g = wp.uint32(wp.round(255.0 * _srgb(total[1])))
    b = wp.uint32(wp.round(255.0 * _srgb(total[2])))
    colors[world, y, x] = r | (g << wp.uint32(8)) | (b << wp.uint32(16)) | (wp.uint32(255) << wp.uint32(24))
    depth[world, y, x] = nearest if nearest < 1e9 else -1.0
