# a7iv-pixelshift: combiner

Phase 3 of the A7 IV pixel-shift project: the desktop tool that merges sensor-shifted RAW
frames into one image. It works today on frames from any Bayer camera. It is also how we will
check, in Phase 2, whether a modified A7 IV really moved its sensor by the right amount.

![one demosaiced frame vs 4-shot vs 16-shot](docs/comparison.png)

*Simulated captures of a grey resolution pattern. One frame needs demosaicing and shows false
colour. 4-shot measures every colour at every pixel. 16-shot also doubles the resolution.*

## What it does

- **4-shot** (`--scale 1`): four frames, with the sensor moved by one whole pixel each time. Every
  output pixel gets a measured red, two greens and a blue, so no colours are guessed. Same pixel
  count as one frame.
- **16-shot** (`--scale 2`): adds half-pixel moves, which gives twice the width and height.
- **measure**: works out how far the sensor moved between frames, to about ±0.05 px. The frames
  can be in any order, and `combine` measures the offsets itself unless you give them.
- **motion map**: shows where the two green samples disagree, meaning something moved between
  frames.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy scikit-image tifffile pillow rawpy pytest
```

`rawpy` reads camera RAW files (ARW and others). Without it, the tool still reads `.npy` and
single-channel TIFF mosaics.

## Use

```bash
# Try it on synthetic frames
python pixelshift.py simulate demo4 --scale 1
python pixelshift.py combine demo4/frame*.npy -o out.tif --preview out.png

# Real frames (tripod, uncompressed or lossless RAW, static subject)
python pixelshift.py measure DSC0*.ARW
python pixelshift.py combine DSC0*.ARW --scale 1 -o merged.tif --preview merged.jpg --motion motion.png
```

The output is a 16-bit linear TIFF in camera RGB. The `--preview` JPEG/PNG applies the camera's
white balance and colour matrix, so it's a quick look rather than a finished edit.

## For Phase 2 (camera verification)

Shoot a static, detailed subject on a tripod with the modified body, then run `measure` on the
frames. A working 4-shot capture reports offsets of exactly 0 or 1 px (for example 0.00 / 1.00).
Values like 0.7, or offsets that drift between runs, mean the stabiliser isn't holding the
positions we asked for. `combine` rejects offsets more than 0.2 output pixels from the grid and
reports any missing positions.

## Checks

```bash
python -m pytest -q tests        # 13 tests, all synthetic
python make_comparison.py        # regenerates docs/comparison.png and prints the numbers
```

The tests check that:
- noise-free 4-shot and 16-shot reconstruction is exact, and every pixel gets one R, two G and one B
- measured offsets match the true ones, and shuffled frame order doesn't matter
- missing frames and off-grid offsets are refused
- the motion map flags a moving object
- 4-shot clearly beats one demosaiced frame

## Limits (read before trusting the numbers)

- **The comparison is idealised.** The simulation assumes perfect sensor positioning and no lens
  blur, and the baseline is plain bilinear demosaicing, which is much weaker than Lightroom or
  Capture One. On real files, expect a clear gain in colour accuracy and fine detail, not the
  40 dB gap shown here.
- **4-shot removes false colour, not aliasing.** Detail finer than the pixel pitch still aliases.
  Only 16-shot reaches beyond the sensor's own resolution.
- **Motion is detected, not corrected.** Moving areas will show artefacts. Use the motion map to
  find them.
- **Handheld stacking isn't supported yet.** `combine` needs offsets on the 1 px or ½ px grid,
  which is what a stabiliser-driven capture produces.
