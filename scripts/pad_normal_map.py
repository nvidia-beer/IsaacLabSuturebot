"""Write the pad's tangent-space normal map: a tileable surface of fine pores on gentle undulations.

The texture covers 2 cm of the pad, as its material scales it (``assets/materials.usda``). Its heights are
band-limited noise, periodic by construction (filtered in the Fourier domain), so the tile repeats without seams.

    python scripts/pad_normal_map.py
"""

from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 1024
TILE_M = 0.02
OUTPUT = Path(__file__).parents[1] / "src/isaaclab_suturebot/assets/textures/pad_normal.png"
# (wavelength [m], height [m]) of each band of the surface.
BANDS = ((0.0004, 4e-6), (0.003, 1.5e-5))


def heights(rng: np.random.Generator) -> np.ndarray:
    frequency = np.hypot(*np.meshgrid(np.fft.fftfreq(SIZE), np.fft.fftfreq(SIZE)))
    result = np.zeros((SIZE, SIZE))
    for wavelength, height in BANDS:
        centre = TILE_M / SIZE / wavelength
        band = np.exp(-0.5 * ((frequency - centre) / (0.35 * centre)) ** 2)
        noise = np.fft.ifft2(np.fft.fft2(rng.standard_normal((SIZE, SIZE))) * band).real
        result += height * noise / noise.std()
    return result


def main() -> None:
    height = heights(np.random.default_rng(0))
    step = TILE_M / SIZE
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / (2 * step)
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / (2 * step)
    # Image rows run down while v runs up.
    normal = np.stack((-dx, dy, np.ones_like(height)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round((normal + 1) * 127.5).astype(np.uint8)).save(OUTPUT)
    tilt = np.degrees(np.arccos(normal[..., 2]))
    print(f"{OUTPUT}: tilt median {np.median(tilt):.1f} deg, 99th percentile {np.percentile(tilt, 99):.1f} deg")


if __name__ == "__main__":
    main()
