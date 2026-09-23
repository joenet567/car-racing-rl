# Tracks

Every circuit in this folder is a JSON file holding a handful of **coarse
centreline waypoints**. `car_racing/env/track.py` turns those into the smooth
ribbon the simulation actually drives on: a periodic centripetal Catmull-Rom
spline through the waypoints, resampled at a uniform arclength spacing
(`track.resample_spacing` in `config.yaml`, 2 m by default), plus tangents,
left-normals, both edges, checkpoints and the arclength table.

Load one by name:

```python
from car_racing.env import Track

track = Track.load("grand_prix")          # -> car_racing/tracks/grand_prix.json
track = Track.load("oval", resample_spacing=1.0)
track = Track.load(Path("some/other.json"))
print(Track.available())                  # ['chicane', 'grand_prix', 'oval']
print(track.summary())
```

## Shipped circuits

| file | lap | width | checkpoints | character |
|------|-----|-------|-------------|-----------|
| `oval.json` | 759.8 m | 15.0 m | 24 | Two 160 m straights, two constant-radius 70 m horseshoes. One corner speed to learn. |
| `chicane.json` | 851.1 m | 13.0 m | 28 | The oval plus a 46 m-radius left-right-left esse in the back straight. |
| `grand_prix.json` | 1895.3 m | 13.5 m | 36 | 356 m start/finish straight, tight 60 m turn 1, a 130 m flat-out sweeper, a 44 m right-left-right chicane, and a 26 m hairpin on its own spur. |

Tightest radius of curvature after smoothing: oval 61.1 m, chicane 36.4 m,
grand_prix 24.4 m — comfortably more than each track's half-width, which is the
condition for the two edges not to fold through themselves in a corner.

## Schema

```json
{
  "name": "oval",
  "description": "free text, shown in banners and the renderer",
  "width": 15.0,
  "closed": true,
  "start_index": 0,
  "n_checkpoints": 24,
  "waypoints": [[-80.0, -70.0], [-66.667, -70.0], ...]
}
```

| key | type | meaning |
|-----|------|---------|
| `name` | str | Usually the file stem. Reported in `info["track_name"]`. |
| `description` | str | Free text. Optional, defaults to `""`. |
| `width` | float | **Full** track width in metres, i.e. ±`width/2` from the centreline. |
| `closed` | bool | Must be `true`. Open circuits are not supported and are rejected on load. |
| `start_index` | int | Which waypoint the start/finish line sits on. The resampled centreline is rotated so `s = 0` lands there. |
| `n_checkpoints` | int | Number of evenly spaced checkpoints. Checkpoint 0 is the start/finish line itself. A lap only counts when all of them are passed in order, so more checkpoints = stricter lap validation. |
| `waypoints` | list[[x, y]] | Coarse centreline control points in metres. |
| `widths` | list[float] | *Optional.* Per-waypoint width overriding the scalar `width`; must have exactly as many entries as `waypoints`. Interpolated along the spline. |
| `smooth` | bool | *Optional*, default `true`. `false` uses the raw waypoint polygon with no spline — sharp corners, only useful for debugging. |

Rules the loader relies on:

* **Do not repeat the first waypoint at the end.** `closed: true` closes the
  loop implicitly; a repeated point is dropped as a duplicate.
* Waypoint order may be clockwise or counter-clockwise — `Track.__init__`
  reverses it if needed so the stored centreline always has a **positive signed
  area (counter-clockwise)**. Everything downstream depends on that, because it
  is what makes the left-normal consistent.
* Spacing between waypoints should be roughly even and small enough to describe
  the corner you want: a Catmull-Rom spline passes *through* every waypoint, so
  a 26 m hairpin needs points every few metres while a straight is happy with
  one every 13 m. The shipped tracks use `min(10, R*0.22)` m in corners.
* At least three waypoints, no two consecutive ones identical.

## Conventions worth knowing before you add a track

* `outer = centerline + normals * width/2` is the **left** edge and
  `inner = centerline - normals * width/2` the **right** edge, where left/right
  are from the driver's seat. On a counter-clockwise loop the driver's left is
  the geometric *inside* of the circuit, so "outer" does not mean "outside of
  the loop" — do not rename these, other modules use them.
* `project(x, y) -> (s, lateral_offset, index)` returns a **signed** lateral
  offset, positive towards `outer` (the driver's left).
* `s` runs from 0 at the start/finish line to `total_length`; use
  `progress_delta(s_prev, s_now)` rather than subtracting, so a lap wrap reads
  as a small positive number instead of a full lap backwards.
* Checkpoint 0 sits exactly on the start/finish line (`checkpoint_s[0] == 0`),
  and the environment times laps from one crossing of it to the next. A car
  spawned elsewhere (random starts) drives an untimed out-lap to the line
  first, so every recorded lap time is a full lap and `start_index` decides
  where laps are measured from.

## Adding your own

1. Write the waypoints into a new `car_racing/tracks/<name>.json` following the
   schema above. The loop must not cross itself, and no part of the ribbon may
   come closer to another part than `width` (otherwise the edges overlap and a
   lidar ray will "see" through the wall between them).
2. Sanity-check it:

   ```
   python -c "from car_racing.env import Track; t=Track.load('<name>'); print(t.summary())"
   python car_racing/scripts/plot_track.py          # renders every track to PNG
   ```

   `summary()` prints the lap length, the point count, the width and the
   **tightest radius of curvature**. If that radius is not comfortably larger
   than `width/2`, the inside edge folds through itself in that corner — widen
   the corner or narrow the track.
3. Drive it before training on it: `python -m car_racing.viz.manual_drive --track <name>`.

`Track.to_json(path)` writes a loaded track back out in this schema, which is
the easy way to dump a procedurally generated circuit into a committed file.
