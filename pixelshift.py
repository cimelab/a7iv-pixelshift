"""pixelshift: combine sensor-shifted Bayer RAW frames into one full-colour image.

How it works
------------
A Bayer sensor records one colour per photosite. If the sensor is moved by exactly
one pixel between shots, the same scene point is seen by a red, two green and a blue
photosite across four frames, so every output pixel gets measured R, G and B values
and no demosaicing (colour guessing) is needed. Sixteen frames that add half-pixel
moves also sample the scene twice as densely, giving 2x the linear resolution.

Conventions
-----------
* A frame's offset (dy, dx) is how far the sensor moved, in sensor pixels, such that
  photosite (i, j) saw scene point (i + dy, j + dx).
* ``scale`` is 1 for 4-shot (whole-pixel offsets) and 2 for 16-shot (half-pixel
  offsets). The output grid has ``scale`` output pixels per sensor pixel.
* Mosaics are float arrays normalised so black is 0 and the white level is 1.

Command line
------------
    python pixelshift.py measure  F1 F2 ...            # report each frame's offset
    python pixelshift.py combine  F1 F2 ... -o out.tif # merge (offsets measured)
    python pixelshift.py simulate outdir --scale 1     # make synthetic test frames

Frames may be camera RAW files (needs ``pip install rawpy``), .npy mosaics, or
single-channel TIFF mosaics.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CHANNEL = {"R": 0, "G": 1, "B": 2}


# --------------------------------------------------------------------------- basics

def parse_cfa(pattern: str = "RGGB") -> np.ndarray:
    """'RGGB' -> 2x2 array of channel indices (0=R, 1=G, 2=B), row-major."""
    p = pattern.upper()
    if len(p) != 4 or sorted(p) != sorted("RGGB"):
        raise ValueError(f"CFA pattern must be a 2x2 Bayer layout such as RGGB, got {pattern!r}")
    return np.array([[CHANNEL[p[0]], CHANNEL[p[1]]], [CHANNEL[p[2]], CHANNEL[p[3]]]])


def quantise_offsets(offsets, scale: int, tol: float = 0.2):
    """Offsets in sensor pixels -> integer offsets in output units. Rejects values
    further than ``tol`` output units from the grid."""
    q = []
    for dy, dx in offsets:
        fy, fx = dy * scale, dx * scale
        ry, rx = round(fy), round(fx)
        if abs(fy - ry) > tol or abs(fx - rx) > tol:
            raise ValueError(
                f"offset ({dy:.3f}, {dx:.3f}) px is not on the 1/{scale}-pixel grid "
                f"(off by {max(abs(fy - ry), abs(fx - rx)) / scale:.3f} px)")
        q.append((int(ry), int(rx)))
    return q


def coverage(offsets_q, scale: int):
    """Which of the (2*scale)^2 required sampling phases the offsets cover."""
    period = 2 * scale
    have = {(qy % period, qx % period) for qy, qx in offsets_q}
    need = {(a, b) for a in range(period) for b in range(period)}
    return sorted(have), sorted(need - have)


# --------------------------------------------------------------------------- combine

@dataclass
class Combined:
    rgb: np.ndarray          # H x W x 3 float32, linear, normalised
    counts: np.ndarray       # H x W x 3 samples per channel
    motion: np.ndarray       # H x W, spread of the green samples (0 = consistent)
    origin: tuple            # output (0, 0) is scene point origin/scale, in sensor px * scale
    scale: int
    missing_phases: list = field(default_factory=list)


def combine(frames, offsets, scale: int, cfa: str = "RGGB", crop: bool = True) -> Combined:
    """Merge Bayer mosaics taken at the given sensor offsets.

    Each output pixel collects every sample that landed on it; colours with several
    samples (green, or repeats) are averaged. With full coverage each output pixel gets
    one R, two G and one B sample.
    """
    if scale not in (1, 2):
        raise ValueError("scale must be 1 (4-shot) or 2 (16-shot)")
    if len(frames) != len(offsets):
        raise ValueError("need one offset per frame")
    shape = frames[0].shape
    if any(f.shape != shape for f in frames):
        raise ValueError("all frames must have the same size")
    pat = parse_cfa(cfa)
    q = quantise_offsets(offsets, scale)
    _, missing = coverage(q, scale)

    min_y = min(o[0] for o in q)
    min_x = min(o[1] for o in q)
    span_y = max(o[0] for o in q) - min_y
    span_x = max(o[1] for o in q) - min_x
    H, W = shape
    out_h, out_w = scale * H + span_y, scale * W + span_x

    sums = np.zeros((out_h, out_w, 3), np.float64)
    counts = np.zeros((out_h, out_w, 3), np.int32)
    gmin = np.full((out_h, out_w), np.inf)
    gmax = np.full((out_h, out_w), -np.inf)
    step = 2 * scale

    for frame, (qy, qx) in zip(frames, q):
        oy, ox = qy - min_y, qx - min_x
        for pi in (0, 1):
            for pj in (0, 1):
                c = pat[pi, pj]
                sub = np.asarray(frame[pi::2, pj::2], np.float64)
                ys = slice(oy + scale * pi, oy + scale * pi + step * sub.shape[0], step)
                xs = slice(ox + scale * pj, ox + scale * pj + step * sub.shape[1], step)
                sums[ys, xs, c] += sub
                counts[ys, xs, c] += 1
                if c == 1:
                    gmin[ys, xs] = np.minimum(gmin[ys, xs], sub)
                    gmax[ys, xs] = np.maximum(gmax[ys, xs], sub)

    with np.errstate(invalid="ignore", divide="ignore"):
        rgb = (sums / counts).astype(np.float32)
    motion = np.where(counts[..., 1] >= 2, gmax - gmin, np.nan).astype(np.float32)

    r0 = c0 = 0
    if crop:
        r0, r1, c0, c1 = _complete_rectangle((counts > 0).all(axis=2))
        rgb, counts, motion = rgb[r0:r1, c0:c1], counts[r0:r1, c0:c1], motion[r0:r1, c0:c1]
    return Combined(rgb, counts, motion, (r0 + min_y, c0 + min_x), scale, missing)


def _complete_rectangle(full: np.ndarray):
    """Largest centred rectangle where every pixel has all three colours."""
    rows = np.flatnonzero(full.mean(axis=1) > 0.5)
    cols = np.flatnonzero(full.mean(axis=0) > 0.5)
    if rows.size == 0 or cols.size == 0:
        raise ValueError("no pixel received all three colours: check offsets and coverage")
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    while r1 > r0 and c1 > c0 and not full[r0:r1, c0:c1].all():
        if not full[r0, c0:c1].all():
            r0 += 1
        elif not full[r1 - 1, c0:c1].all():
            r1 -= 1
        elif not full[r0:r1, c0].all():
            c0 += 1
        else:
            c1 -= 1
    if r1 <= r0 or c1 <= c0:
        raise ValueError("no complete region: the offsets do not give full colour coverage")
    return r0, r1, c0, c1


# --------------------------------------------------------------------------- measure

def luminance(mosaic: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Colour-neutral full-resolution brightness from a Bayer mosaic: every 2x2 window
    holds one R, two G and one B, so a sliding 2x2 sum does not depend on CFA phase."""
    from scipy.ndimage import gaussian_filter
    m = np.asarray(mosaic, np.float64)
    lum = m[:-1, :-1] + m[1:, :-1] + m[:-1, 1:] + m[1:, 1:]
    return gaussian_filter(lum, sigma) if sigma > 0 else lum


def measure_shift(reference: np.ndarray, moving: np.ndarray, upsample: int = 100):
    """Sensor offset (dy, dx) of ``moving`` relative to ``reference``, in pixels."""
    from skimage.registration import phase_cross_correlation
    a, b = luminance(reference), luminance(moving)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    a = (a - a.mean()) * win
    b = (b - b.mean()) * win
    shift, _, _ = phase_cross_correlation(a, b, upsample_factor=upsample, normalization=None)
    return float(shift[0]), float(shift[1])


def measure_offsets(frames, upsample: int = 100):
    """Offset of every frame relative to the first."""
    return [(0.0, 0.0)] + [measure_shift(frames[0], f, upsample) for f in frames[1:]]


# --------------------------------------------------------------------------- simulate

def aperture(scene: np.ndarray, scale: int) -> np.ndarray:
    """What a photosite of pitch ``scale`` (in scene pixels) integrates: a sliding
    scale x scale mean. Entry [y, x] covers scene[y:y+scale, x:x+scale]."""
    if scale == 1:
        return scene.astype(np.float64)
    s = scene.astype(np.float64)
    h, w = s.shape[0] - scale + 1, s.shape[1] - scale + 1
    acc = np.zeros((h, w) + s.shape[2:])
    for a in range(scale):
        for b in range(scale):
            acc += s[a:a + h, b:b + w]
    return acc / (scale * scale)


def simulate_capture(scene, offsets, scale: int, cfa: str = "RGGB", noise: float = 0.0, seed: int = 0):
    """Bayer frames a sensor would record of ``scene`` (H x W x 3, sampled at ``scale``
    points per sensor pixel) after moving by each offset."""
    pat = parse_cfa(cfa)
    q = quantise_offsets(offsets, scale)
    A = aperture(scene, scale)
    max_qy = max(o[0] for o in q)
    max_qx = max(o[1] for o in q)
    hs = (A.shape[0] - max_qy) // scale
    ws = (A.shape[1] - max_qx) // scale
    hs -= hs % 2
    ws -= ws % 2
    rng = np.random.default_rng(seed)
    chan = np.tile(pat, (hs // 2, ws // 2))
    frames = []
    for qy, qx in q:
        sub = A[qy::scale, qx::scale][:hs, :ws]
        f = np.take_along_axis(sub, chan[..., None], axis=2)[..., 0]
        if noise:
            f = f + rng.normal(0, noise, f.shape)
        frames.append(f.astype(np.float32))
    return frames


def standard_offsets(scale: int):
    """A complete offset set: 4 whole-pixel positions, or 16 with half-pixel moves.
    (The order a real camera uses does not matter here; offsets are measured.)"""
    whole = [(0, 0), (0, 1), (1, 1), (1, 0)]
    if scale == 1:
        return [(float(a), float(b)) for a, b in whole]
    halves = [(0, 0), (0, 0.5), (0.5, 0.5), (0.5, 0)]
    return [(h[0] + w[0], h[1] + w[1]) for h in halves for w in whole]


def bilinear_demosaic(mosaic: np.ndarray, cfa: str = "RGGB") -> np.ndarray:
    """Plain bilinear demosaic of one frame, as a comparison baseline."""
    from scipy.ndimage import convolve
    pat = parse_cfa(cfa)
    H, W = mosaic.shape
    chan = np.tile(pat, (H // 2 + 1, W // 2 + 1))[:H, :W]
    k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float)
    out = np.zeros((H, W, 3))
    for c in range(3):
        mask = (chan == c).astype(float)
        num = convolve(mosaic * mask, k, mode="mirror")
        den = convolve(mask, k, mode="mirror")
        out[..., c] = num / den
    return out


# --------------------------------------------------------------------------- file I/O

@dataclass
class Frame:
    mosaic: np.ndarray
    cfa: str = "RGGB"
    wb: tuple = (1.0, 1.0, 1.0)
    cam_to_srgb: np.ndarray | None = None
    source: str = ""


def load_frame(path, cfa: str = "RGGB") -> Frame:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        return Frame(np.load(path).astype(np.float32), cfa, source=str(path))
    if ext in (".tif", ".tiff"):
        import tifffile
        m = tifffile.imread(path)
        if m.ndim != 2:
            raise ValueError(f"{path}: expected a single-channel Bayer mosaic TIFF")
        m = m.astype(np.float32)
        if np.issubdtype(tifffile.TiffFile(path).pages[0].dtype, np.integer):
            m /= np.iinfo(tifffile.TiffFile(path).pages[0].dtype).max
        return Frame(m, cfa, source=str(path))
    try:
        import rawpy
    except ImportError:
        raise SystemExit("Reading camera RAW files needs rawpy: pip install rawpy") from None
    with rawpy.imread(str(path)) as r:
        raw = r.raw_image_visible.astype(np.float32)
        colors = r.raw_colors_visible
        black = np.asarray(r.black_level_per_channel, np.float32)[colors]
        white = float(r.white_level)
        desc = r.color_desc.decode()
        pat = r.raw_pattern
        cfa_str = "".join(desc[pat[i, j]] for i in (0, 1) for j in (0, 1)).replace("g", "G")
        cfa_str = "".join("G" if ch not in "RB" else ch for ch in cfa_str)
        wb = r.camera_whitebalance
        g = wb[1] if wb[1] else 1.0
        wb3 = (wb[0] / g, 1.0, wb[2] / g) if wb[0] else (1.0, 1.0, 1.0)
        cm = np.asarray(r.color_matrix, np.float64)[:3, :3]
        cm = cm if np.abs(cm).sum() > 0 else None
    mosaic = np.clip((raw - black) / (white - black), 0, None)
    return Frame(mosaic, cfa_str, wb3, cm, str(path))


def to_srgb_preview(rgb: np.ndarray, wb=(1, 1, 1), cam_to_srgb=None, exposure: float = 1.0) -> np.ndarray:
    """8-bit sRGB preview: white balance, optional camera->sRGB matrix, gamma."""
    x = rgb.astype(np.float64) * np.asarray(wb)[None, None, :] * exposure
    if cam_to_srgb is not None:
        x = x @ cam_to_srgb.T
    x = np.nan_to_num(np.clip(x, 0, 1))
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (x * 255 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------- CLI

def _parse_offsets(text: str):
    pairs = []
    for item in text.split(";"):
        y, x = item.split(",")
        pairs.append((float(y), float(x)))
    return pairs


def _cmd_measure(args):
    frames = [load_frame(p, args.cfa).mosaic for p in args.files]
    offs = measure_offsets(frames)
    print(f"{'frame':<40} {'dy px':>8} {'dx px':>8}")
    for p, (dy, dx) in zip(args.files, offs):
        print(f"{Path(p).name:<40} {dy:8.3f} {dx:8.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps([{"file": str(p), "dy": dy, "dx": dx}
                                               for p, (dy, dx) in zip(args.files, offs)], indent=1))


def _cmd_combine(args):
    loaded = [load_frame(p, args.cfa) for p in args.files]
    frames = [f.mosaic for f in loaded]
    cfa = args.cfa if args.cfa_forced else loaded[0].cfa
    if args.offsets:
        offs = _parse_offsets(args.offsets)
    else:
        offs = measure_offsets(frames)
        for p, (dy, dx) in zip(args.files, offs):
            print(f"  measured {Path(p).name}: dy={dy:.3f} dx={dx:.3f} px")
    res = combine(frames, offs, args.scale, cfa)
    if res.missing_phases:
        print(f"warning: {len(res.missing_phases)} sampling phases not covered: {res.missing_phases}; "
              "some colours are interpolated from neighbours only where present", file=sys.stderr)
    import tifffile
    out = Path(args.output)
    tifffile.imwrite(out, (np.clip(np.nan_to_num(res.rgb), 0, 1) * 65535 + 0.5).astype(np.uint16),
                     photometric="rgb")
    print(f"wrote {out}  ({res.rgb.shape[1]} x {res.rgb.shape[0]}, linear camera RGB, 16-bit)")
    if args.preview:
        from PIL import Image
        Image.fromarray(to_srgb_preview(res.rgb, loaded[0].wb, loaded[0].cam_to_srgb, args.exposure)).save(args.preview)
        print(f"wrote {args.preview}  (sRGB preview)")
    if args.motion:
        from PIL import Image
        m = np.nan_to_num(res.motion)
        Image.fromarray((np.clip(m / max(np.percentile(m, 99.9), 1e-6), 0, 1) * 255).astype(np.uint8)).save(args.motion)
        print(f"wrote {args.motion}  (bright = the green samples disagree: movement)")


def _cmd_simulate(args):
    from skimage import data
    scene = data.astronaut().astype(np.float32) / 255.0
    offs = standard_offsets(args.scale)
    frames = simulate_capture(scene, offs, args.scale, noise=args.noise)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(frames):
        np.save(out / f"frame{k:02d}.npy", f)
    (out / "offsets.json").write_text(json.dumps(offs))
    print(f"wrote {len(frames)} frames ({frames[0].shape[1]} x {frames[0].shape[0]}) to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("measure", help="report each frame's sensor offset from the first")
    m.add_argument("files", nargs="+")
    m.add_argument("--cfa", default="RGGB")
    m.add_argument("--json")
    m.set_defaults(func=_cmd_measure)

    c = sub.add_parser("combine", help="merge shifted frames into one image")
    c.add_argument("files", nargs="+")
    c.add_argument("-o", "--output", required=True, help="16-bit linear TIFF")
    c.add_argument("--scale", type=int, default=1, choices=(1, 2), help="1 = 4-shot, 2 = 16-shot")
    c.add_argument("--offsets", help='skip measuring: "dy,dx;dy,dx;..." in sensor pixels')
    c.add_argument("--cfa", default="RGGB")
    c.add_argument("--preview", help="also write an 8-bit sRGB preview (png/jpg)")
    c.add_argument("--motion", help="also write a motion map (png)")
    c.add_argument("--exposure", type=float, default=1.0, help="preview brightness multiplier")
    c.set_defaults(func=_cmd_combine)

    s = sub.add_parser("simulate", help="write synthetic shifted frames for testing")
    s.add_argument("outdir")
    s.add_argument("--scale", type=int, default=1, choices=(1, 2))
    s.add_argument("--noise", type=float, default=0.002)
    s.set_defaults(func=_cmd_simulate)

    args = ap.parse_args(argv)
    if args.cmd == "combine":
        args.cfa_forced = "--cfa" in (argv if argv is not None else sys.argv)
    args.func(args)


if __name__ == "__main__":
    main()
