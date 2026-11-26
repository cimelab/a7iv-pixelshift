# A7 IV pixel-shift feasibility: firmware comparison findings

**Status:** research notes, nothing tested on a camera. Shared to get input from people
who have mapped the A7-platform co-processors.

**Question:** can Pixel Shift Multi Shooting (as on the A7R IV / A7R V / a1) be added to the
A7 IV (ILCE-7M4)?

**Short answer:** the application-side scaffolding is largely present, the capture
orchestration is absent but in principle authorable, and the make-or-break unknown is on
the stabiliser subsystem, which is not in the application binary and can only be resolved
with that firmware plus on-camera testing.

---

## Method

- Tool: `fwtool.py` (`a7iv` branch) unpacked both official updates.
- Compared: `.../nflasha15/lib/appFw.so` (main application) from
  - A7 IV (ILCE-7M4) firmware 6.02
    - A7R V (ILCE-7RM5) firmware Ver. 4.00 (released 2025-11-26), the newer same-generation body that ships pixel shift, the newer same-generation body that ships pixel shift
- Technique: `strings` inventory + diff; the capture routine located in the (stripped)
  A7R V binary by finding the ADRP/ADD reference to its own log string
  `...::pixel_shift_multi_shoot_capture_start_common_proc` (string VA `0x4b567d8`,
  referenced at `0x34dc7f4`), disassembled with `llvm-objdump --triple=aarch64`.
- All analysis is static. No camera was connected. No firmware is redistributed here.

---

## What the A7 IV firmware already contains

The full pixel-shift **UI and settings layer** is present in A7 IV 6.02:

- state enum `PIXEL_SHIFT_MULTI_SHOOTING_STATE_{INVALID,OFF,STANDBY,RUNNING}`
- backup-property settings `BKID_APP_setting_px_shift_multi_shoot` (+ `_4_images_shooting`,
  `_16_images_shooting`) and the MR-set variants
- function toggles `EVENT_FUNC_PX_SHIFT_MULTI_SHOOT_ON/OFF`
- the 4-image and 16-image modes with the full interval-timer option set
  (`..._OPTION_SHORTEST/1SEC/.../30SEC`)
- remote/tethered events `EVENT_REMOTE_PIXEL_SHIFT_SHOOTING_MODE/NUMBER`

And, importantly, the **stabiliser command substrate**:

- `PID_SET_STEADYSHOT_ADVANCED_STILL` and `PID_SET_STEADYSHOT_ADVANCED_MOVIE`,
  each taking two parameters (`InPrm1`, `InPrm2`)
- `PID_SET_IMAGER_FRAME_SIZE`, `PID_SET_IMAGE_SENSOR_BARRIER`

So the A7 IV is **not** missing the channel used to issue advanced steadyshot commands.

## What the A7 IV firmware is missing

Present in the A7R V, absent in the A7 IV — the **capture sequence**:

- `model::sequence_start_pixel_shift_multi_shoot` (full class, own `.cpp`, `run()`)
- `sequence_still_record::pixel_shift_multi_shoot_capture_start_common_proc()`
- the `..._start_proc / _measure_interval_proc / _request_cancel_proc / _end_proc` handlers
- capture states `MODEL_PIXEL_SHIFT_MULTI_SHOOT_{REQUEST_CAPTURE,READY_TO_START_CAPTURE,
  CAPTURE_NG,COMPLETE}`

In other words the A7 IV has the menu/state skeleton but not the code that would step the
sensor, fire the shutter between steps, and drive the state machine. This mirrors the
open-gate result (mode names present, execution path absent).

---

## The decisive open question (for the community)

On the A7R V, pixel shift must move the sensor to discrete sub-pixel offsets. The actuator
positioning happens on the **stabiliser subsystem**, reached from `appFw` via a PID command
(candidate: `PID_SET_STEADYSHOT_ADVANCED_STILL`, two parameters). The application binary
cannot tell us whether those parameters encode a discrete-offset / hold-position mode.

**The question that decides feasibility:**

> Does the A7 IV's stabiliser-subsystem firmware accept a pixel-shift positioning command
> (discrete 1 px / 0.5 px offsets, held per frame), or only continuous shake-correction?

This cannot be answered from `appFw.so`. It needs:
1. disassembly of the A7R V capture sequence to read exactly what it sends to the
   stabiliser, and
2. analysis of the **stabiliser co-processor firmware** (not in `nflasha15`), and
3. ultimately an on-camera test.

If anyone has already mapped the A7-platform steadyshot/imager co-processor interface, that
is the missing piece.

---

## Safety note

This write-up deliberately stops at *understanding the mechanism*. It does not include, and
should not be extended into, ready-to-run parameter values for driving the sensor-shift
actuators. Sending untested positioning commands to the IBIS can mechanically damage the
stabiliser unit, and that is not reversible by a power cycle. Anyone taking this toward a
prototype should treat the actuator-drive step as the high-risk part, use a body they can
afford to lose, and have recovery (Fastboot) tooling ready.

## Related

- A desktop **pixel-shift combiner** (merges shifted RAW frames; also measures the real
  inter-frame offset, which is how you would verify a capture prototype actually moved the
  sensor by the intended amount) is available alongside these notes.
- Appendix string lists (`ps_a7iv.txt`, `ps_a7rv.txt`) can be regenerated with
  `strings -n5 appFw.so | grep -iE 'px_shift|pixel_shift'`.
