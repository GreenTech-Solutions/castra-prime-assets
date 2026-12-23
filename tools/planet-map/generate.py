#!/usr/bin/env python3
"""Generate the equirectangular Castra surface and tangent-space normal map."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image


WIDTH = 2048
HEIGHT = 1024
SEED = 7
OUTPUT_DIRECTORY = Path(__file__).resolve().parents[2] / "graphics" / "planet"

# Palette samples from the lit, cloud-free starmap icon. Coordinates are (x, y).
OCHRE_PLAIN = (204, 171, 133)  # (180, 105)
OCHRE_SHADE = (186, 140, 92)  # picked by eye
RUST_ROCK = (172, 109, 58)  # (180, 240)
PINK_ROCK = (150, 108, 88)  # picked by eye
YELLOW_GREEN = (148, 134, 58)  # (150, 170), toned down by eye
DARK_GREEN = (78, 84, 24)  # (250, 330)
BROWN_HIGH = (121, 82, 42)  # (370, 220)
BROWN_LOW = (77, 53, 27)  # (110, 300)
NORMAL_STRENGTH = 1.0


def gradient_noise(points: np.ndarray, seed: int) -> np.ndarray:
    """Sample deterministic 3D gradient noise."""
    random = np.random.default_rng(seed)
    rotation, _ = np.linalg.qr(random.normal(size=(3, 3)))
    points = points @ rotation.T.astype(np.float32) + random.uniform(0, 64, 3).astype(np.float32)
    permutation = random.permutation(256)
    permutation = np.concatenate((permutation, permutation))
    gradients = random.normal(size=(256, 3))
    gradients = (gradients / np.linalg.norm(gradients, axis=1, keepdims=True)).astype(np.float32)
    lattice = np.floor(points).astype(np.int32)
    fraction = points - lattice
    lattice &= 255
    blend = fraction * fraction * fraction * (fraction * (fraction * 6 - 15) + 10)
    result = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                hashed = permutation[permutation[permutation[(lattice[..., 0] + dx) & 255]
                                                + ((lattice[..., 1] + dy) & 255)]
                                     + ((lattice[..., 2] + dz) & 255)]
                gradient = gradients[hashed]
                dot = (gradient[..., 0] * (fraction[..., 0] - dx)
                       + gradient[..., 1] * (fraction[..., 1] - dy)
                       + gradient[..., 2] * (fraction[..., 2] - dz))
                wx = blend[..., 0] if dx else 1 - blend[..., 0]
                wy = blend[..., 1] if dy else 1 - blend[..., 1]
                wz = blend[..., 2] if dz else 1 - blend[..., 2]
                result = result + dot * wx * wy * wz
    return result * 1.6


def fractal_noise(points: np.ndarray, frequency: float, octaves: int, gain: float, seed: int,
                  ridged: bool = False) -> np.ndarray:
    """Combine noise octaves, optionally shaping them into ridges."""
    total = 0
    amplitude = 1.0
    amplitude_sum = 0
    for octave in range(octaves):
        value = gradient_noise(points * (frequency * 2**octave), seed * 100 + octave)
        if ridged:
            value = (1 - np.abs(value) * 1.6) ** 2
        total = total + amplitude * value
        amplitude_sum += amplitude
        amplitude *= gain
    return total / amplitude_sum


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    """Return a quantile weighted by spherical surface area."""
    order = np.argsort(values.ravel())
    cumulative = np.cumsum(weights.ravel()[order])
    return float(values.ravel()[order[np.searchsorted(cumulative, quantile * cumulative[-1])]])


def smooth_step(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    fraction = np.clip((values - lower) / (upper - lower), 0, 1)
    return fraction * fraction * (3 - 2 * fraction)


def normalized_rank(values: np.ndarray) -> np.ndarray:
    return np.clip(0.5 + (values - values.mean()) / (5 * values.std()), 0, 1)


def mix_colors(first: np.ndarray, second: np.ndarray, amount: np.ndarray) -> np.ndarray:
    return first * (1 - amount[..., None]) + second * amount[..., None]


def make_normal_map(latitude: np.ndarray, continent: np.ndarray, lowland: np.ndarray,
                    lowland_level: float, detail: np.ndarray, roughness: np.ndarray,
                    ridge: np.ndarray, rock: np.ndarray) -> np.ndarray:
    """Build tangent-space normals from the same height layers as the surface."""
    continent_scale = continent.std()
    height = (continent / continent_scale * 0.030 * (1 - lowland)
              + lowland * lowland_level / continent_scale * 0.030
              + detail / detail.std() * 0.0045 * (np.clip(roughness, 0, 1.1) * (1 - lowland) + 0.12 * lowland)
              + ridge / ridge.std() * 0.007 * rock * (1 - lowland))
    cosine_latitude = np.maximum(np.cos(latitude), 0.16)
    east_gradient = np.gradient(np.pad(height, ((0, 0), (1, 1)), mode="wrap"), axis=1)[:, 1:-1]
    east_gradient *= WIDTH / (2 * np.pi) / cosine_latitude
    north_gradient = -np.gradient(height, axis=0) * HEIGHT / np.pi
    normal = np.stack((-east_gradient * NORMAL_STRENGTH, -north_gradient * NORMAL_STRENGTH,
                       np.ones_like(height)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.rint((normal * 0.5 + 0.5) * 255).astype(np.uint8)


def generate() -> None:
    started = time.perf_counter()
    latitudes = np.pi * (0.5 - (np.arange(HEIGHT) + 0.5) / HEIGHT)
    longitudes = 2 * np.pi * (np.arange(WIDTH) + 0.5) / WIDTH
    latitude, longitude = np.meshgrid(latitudes, longitudes, indexing="ij")
    sphere = np.stack((np.cos(latitude) * np.cos(longitude), np.sin(latitude),
                       np.cos(latitude) * np.sin(longitude)), axis=-1).astype(np.float32)
    area_weights = np.cos(latitude)

    warp = np.stack([fractal_noise(sphere, 2.0, 5, 0.5, SEED + offset) for offset in (1, 2, 3)], axis=-1)
    warped_sphere = sphere + 0.30 * warp
    continent = fractal_noise(warped_sphere, 1.3, 9, 0.56, SEED + 4)
    ridge = fractal_noise(warped_sphere, 4, 7, 0.55, SEED + 5, ridged=True)
    detail = fractal_noise(sphere + 0.06 * warp, 10, 6, 0.68, SEED + 6)
    rock_zone = fractal_noise(warped_sphere, 2.6, 9, 0.62, SEED + 7)
    vegetation_zone = fractal_noise(warped_sphere, 2.2, 9, 0.62, SEED + 8)
    tint = fractal_noise(warped_sphere, 5, 7, 0.6, SEED + 9)

    lowland_level = weighted_quantile(continent, area_weights, 0.35)
    continent_scale = continent.std()
    lowland = 1 - smooth_step(continent, lowland_level - 0.02 * continent_scale,
                              lowland_level + 0.02 * continent_scale)
    detail_rank = normalized_rank(detail)
    ridge_rank = normalized_rank(ridge)
    tint_rank = normalized_rank(tint)
    colors = mix_colors(np.array(OCHRE_SHADE, np.float32), np.array(OCHRE_PLAIN, np.float32),
                        smooth_step(tint_rank, 0.3, 0.7))
    rock = smooth_step(rock_zone, weighted_quantile(rock_zone, area_weights, 0.60),
                       weighted_quantile(rock_zone, area_weights, 0.68))
    colors = mix_colors(colors, mix_colors(np.array(RUST_ROCK, np.float32), np.array(PINK_ROCK, np.float32),
                                           smooth_step(tint_rank, 0.4, 0.6)), rock)
    vegetation = smooth_step(vegetation_zone, weighted_quantile(vegetation_zone, area_weights, 0.66),
                             weighted_quantile(vegetation_zone, area_weights, 0.72))
    colors = mix_colors(colors, mix_colors(np.array(DARK_GREEN, np.float32), np.array(YELLOW_GREEN, np.float32),
                                           smooth_step(tint_rank, 0.35, 0.65)), vegetation * 0.9)
    roughness = 0.35 + 0.65 * rock + 0.25 * vegetation
    land_brightness = 1 + (detail_rank - 0.5) * 0.9 * np.clip(roughness, 0, 1.1) + (ridge_rank - 0.5) * 0.7 * rock
    colors *= land_brightness[..., None]
    lowland_noise = fractal_noise(warped_sphere, 3, 8, 0.6, SEED + 10)
    lowland_colors = mix_colors(np.array(BROWN_LOW, np.float32), np.array(BROWN_HIGH, np.float32),
                                smooth_step(normalized_rank(lowland_noise), 0.25, 0.75))
    lowland_colors *= (1 + (detail_rank - 0.5) * 0.45)[..., None]
    colors = mix_colors(colors, lowland_colors, lowland)

    crack_noise = fractal_noise(sphere + 0.12 * warp, 5, 3, 0.5, SEED + 11)
    gradient_y = np.gradient(crack_noise, axis=0)
    gradient_x = np.gradient(np.pad(crack_noise, ((0, 0), (1, 1)), mode="wrap"), axis=1)[:, 1:-1]
    distance = np.abs(crack_noise) / np.maximum(np.hypot(gradient_x, gradient_y), 1e-4)
    crack = np.clip(1.8 - distance, 0, 1) * (1 - lowland) * (1 - rock) * (1 - vegetation)
    crack *= smooth_step(np.cos(latitude), np.sin(np.radians(20)), np.sin(np.radians(30)))
    crack *= smooth_step(continent, weighted_quantile(continent, area_weights, 0.72),
                         weighted_quantile(continent, area_weights, 0.80))
    colors *= (1 - 0.4 * crack)[..., None]
    colors *= 80 / np.mean((colors @ np.array((0.299, 0.587, 0.114), np.float32))[200:824])
    surface = np.clip(colors, 0, 255).astype(np.uint8)
    normal = make_normal_map(latitude, continent, lowland, lowland_level, detail, roughness, ridge, rock)

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    Image.fromarray(surface).save(OUTPUT_DIRECTORY / "castra-surface.png")
    Image.fromarray(normal).save(OUTPUT_DIRECTORY / "castra-surface-normal.png")
    print(f"Generated planet maps in {time.perf_counter() - started:.2f}s with seed {SEED}")


if __name__ == "__main__":
    generate()
