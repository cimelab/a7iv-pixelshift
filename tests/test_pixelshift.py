import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pixelshift as ps  # noqa: E402

from skimage import data  # noqa: E402

SCENE = data.astronaut().astype(np.float32) / 255.0


def psnr(a, b):
    mse = np.nanmean((np.asarray(a, float) - np.asarray(b, float)) ** 2)
    return 10 * np.log10(1.0 / mse)


def truth_for(res, scale):
    A = ps.aperture(SCENE, scale)
    oy, ox = res.origin
    h, w = res.rgb.shape[:2]
    return A[oy:oy + h, ox:ox + w]


@pytest.mark.parametrize("scale", [1, 2])
def test_exact_reconstruction_without_noise(scale):
    offs = ps.standard_offsets(scale)
    frames = ps.simulate_capture(SCENE, offs, scale)
    res = ps.combine(frames, offs, scale)
    assert not res.missing_phases
    np.testing.assert_allclose(res.rgb, truth_for(res, scale), atol=1e-5)


@pytest.mark.parametrize("scale", [1, 2])
def test_every_pixel_gets_one_red_two_green_one_blue(scale):
    offs = ps.standard_offsets(scale)
    res = ps.combine(ps.simulate_capture(SCENE, offs, scale), offs, scale)
    assert (res.counts[..., 0] == 1).all()
    assert (res.counts[..., 1] == 2).all()
    assert (res.counts[..., 2] == 1).all()


@pytest.mark.parametrize("scale", [1, 2])
def test_output_size(scale):
    offs = ps.standard_offsets(scale)
    frames = ps.simulate_capture(SCENE, offs, scale)
    res = ps.combine(frames, offs, scale)
    h, w = frames[0].shape
    # Only a thin border is lost; 16-shot doubles each dimension.
    assert res.rgb.shape[0] >= scale * h - 2 * scale
    assert res.rgb.shape[1] >= scale * w - 2 * scale


@pytest.mark.parametrize("scale", [1, 2])
def test_measured_offsets_match_true_offsets(scale):
    offs = ps.standard_offsets(scale)
    frames = ps.simulate_capture(SCENE, offs, scale, noise=0.002)
    measured = ps.measure_offsets(frames)
    for (ty, tx), (my, mx) in zip(offs, measured):
        assert abs(my - ty) < 0.05 and abs(mx - tx) < 0.05, (ty, tx, my, mx)


def test_frame_order_does_not_matter_with_measured_offsets():
    offs = ps.standard_offsets(2)
    frames = ps.simulate_capture(SCENE, offs, 2)
    rng = np.random.default_rng(1)
    order = rng.permutation(len(frames))
    shuffled = [frames[k] for k in order]
    measured = ps.measure_offsets(shuffled)
    res = ps.combine(shuffled, measured, 2)
    # Measured offsets are relative to the first (shuffled) frame, so the output is
    # positioned relative to that frame's true offset.
    fy, fx = offs[order[0]]
    A = ps.aperture(SCENE, 2)
    oy, ox = res.origin[0] + round(2 * fy), res.origin[1] + round(2 * fx)
    h, w = res.rgb.shape[:2]
    np.testing.assert_allclose(res.rgb, A[oy:oy + h, ox:ox + w], atol=1e-5)


def test_missing_frame_is_reported():
    offs = ps.standard_offsets(1)[:3]
    frames = ps.simulate_capture(SCENE, offs, 1)
    with pytest.raises(ValueError, match="coverage|three colours"):
        ps.combine(frames, offs, 1)
    _, missing = ps.coverage(ps.quantise_offsets(offs, 1), 1)
    assert len(missing) == 1


def test_off_grid_offset_is_rejected():
    frames = ps.simulate_capture(SCENE, ps.standard_offsets(1), 1)
    bad = [(0, 0), (0, 1), (1, 1), (1, 0.6)]
    with pytest.raises(ValueError, match="grid"):
        ps.combine(frames, bad, 1)


def test_motion_map_flags_a_moving_subject():
    offs = ps.standard_offsets(1)
    frames = ps.simulate_capture(SCENE, offs, 1)
    frames[2] = frames[2].copy()
    frames[2][100:140, 100:140] += 0.3          # something moved during frame 3
    res = ps.combine(frames, offs, 1)
    oy, ox = res.origin
    m = np.nan_to_num(res.motion)
    inside = m[100 - oy + 5:140 - oy - 5, 100 - ox + 5:140 - ox - 5]
    outside = m[300 - oy:400 - oy, 300 - ox:400 - ox]
    assert inside.mean() > 10 * (outside.mean() + 1e-6)


def test_beats_single_frame_demosaic_with_noise():
    offs = ps.standard_offsets(1)
    frames = ps.simulate_capture(SCENE, offs, 1, noise=0.002)
    res = ps.combine(frames, offs, 1)
    truth = truth_for(res, 1)
    demo = ps.bilinear_demosaic(frames[0])
    oy, ox = res.origin
    demo = demo[oy:oy + res.rgb.shape[0], ox:ox + res.rgb.shape[1]]
    assert psnr(res.rgb, truth) > psnr(demo, truth) + 5
