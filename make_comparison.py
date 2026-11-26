"""Side-by-side: one demosaiced frame vs 4-shot vs 16-shot, on simulated captures.

    python make_comparison.py docs/comparison.png
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage import data

import pixelshift as ps


def zone_plate(n=768):
    y, x = np.mgrid[0:n, 0:n] - n / 2
    k = np.pi / (2 * n)                      # rises to the fine-grid Nyquist at the edges
    g = 0.5 + 0.45 * np.cos(k * (x * x + y * y))
    return np.repeat(g[..., None], 3, axis=2).astype(np.float32)


def run(scene, noise=0.002):
    """Returns sensor-grid truth, demosaic, 4-shot; fine-grid truth, 16-shot."""
    offs16 = ps.standard_offsets(2)
    frames = ps.simulate_capture(scene, offs16, 2, noise=noise)
    A = ps.aperture(scene, 2)                 # what a photosite integrates

    r16 = ps.combine(frames, offs16, 2)
    oy, ox = r16.origin
    h, w = r16.rgb.shape[:2]
    t16 = A[oy:oy + h, ox:ox + w]

    offs4 = offs16[:4]                        # the whole-pixel moves: a 4-shot set
    r4 = ps.combine(frames[:4], offs4, 1)
    oy4, ox4 = r4.origin
    h4, w4 = r4.rgb.shape[:2]
    t4 = A[2 * oy4:2 * (oy4 + h4):2, 2 * ox4:2 * (ox4 + w4):2]
    demo = ps.bilinear_demosaic(frames[0])[oy4:oy4 + h4, ox4:ox4 + w4]
    return dict(t4=t4, demo=demo, r4=r4.rgb, t16=t16, r16=r16.rgb, o4=(oy4, ox4), o16=(oy, ox))


def psnr(a, b):
    return 10 * np.log10(1 / np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2))


def colour_error(a):
    """Mean |R-G| + |B-G|: zero for a grey scene, so it measures false colour."""
    a = np.asarray(a, float)
    return np.mean(np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 2] - a[..., 1]))


def tile(img, label, size):
    im = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).resize(size, Image.NEAREST)
    canvas = Image.new("RGB", (size[0], size[1] + 26), "white")
    canvas.paste(im, (0, 26))
    ImageDraw.Draw(canvas).text((6, 6), label, fill="black")
    return canvas


def main(out):
    zp = run(zone_plate())
    ast = run(data.astronaut().astype(np.float32) / 255.0)

    # Crop the same scene region from every result (scene coords on the fine grid).
    y0, x0, n = 520, 520, 160                 # high-frequency corner of the zone plate

    def crop_sensor(img, o):
        ys, xs = (y0 // 2) - o[0], (x0 // 2) - o[1]
        return img[ys:ys + n // 2, xs:xs + n // 2]

    def crop_fine(img, o):
        ys, xs = y0 - o[0], x0 - o[1]
        return img[ys:ys + n, xs:xs + n]

    size = (360, 360)
    tiles = [
        tile(crop_sensor(zp["demo"], zp["o4"]), "1 frame, demosaiced", size),
        tile(crop_sensor(zp["r4"], zp["o4"]), "4-shot (same resolution)", size),
        tile(crop_fine(zp["r16"], zp["o16"]), "16-shot (2x resolution)", size),
        tile(crop_fine(zp["t16"], zp["o16"]), "ideal (what the pixels saw)", size),
    ]
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 10 * 5, tiles[0].height + 20), "white")
    x = 10
    for t in tiles:
        sheet.paste(t, (x, 10))
        x += t.width + 10
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)

    rows = [
        ("Zone plate", zp), ("Astronaut photo", ast),
    ]
    print(f"{'scene':<16}{'demosaic':>10}{'4-shot':>9}{'16-shot':>9}   (PSNR dB vs ideal, higher is better)")
    for name, r in rows:
        print(f"{name:<16}{psnr(r['demo'], r['t4']):10.1f}{psnr(r['r4'], r['t4']):9.1f}{psnr(r['r16'], r['t16']):9.1f}")
    print(f"false colour on the grey zone plate: demosaic {colour_error(zp['demo']):.4f}, "
          f"4-shot {colour_error(zp['r4']):.4f}, 16-shot {colour_error(zp['r16']):.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/comparison.png")
