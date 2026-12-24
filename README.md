# skyc-check

An independent second look at a `.skyc` drone show file, the format
[Skybrush](https://skybrush.io) uses. It works out where every drone is throughout the show, as
the file says they fly, and reports what breaks the limits saved in the file.

It's meant for the end of the chain: after a script has edited a file, or before you load it, to
check the file itself rather than the design it came from.

> **It can't tell you a show is safe.** It reads a file. It knows nothing about wind, GPS error,
> batteries, people or your site. Use it as well as Skybrush's own validation and your own
> safety process, never instead of them.

## Install

Python 3.10 or newer.

```bash
pip install skyc-check
```

## Use

```bash
skyc-check show.skyc
```

```
show.skyc: 2 drones, 55.0 s
  closest two drones      2.00 m   limit 3 m
  horizontal speed      0.00 m/s   limit 5 m/s
  vertical speed        2.00 m/s   limit 3 m/s
  highest point          40.00 m   limit 100 m
  PROBLEM  spacing: Drone 1 and Drone 2 come within 2.00 m at 27.1 s, 40.0 m up (limit 3 m)
```

It exits with 0 if it found nothing, 1 if it found a problem and 2 if it couldn't read a file.
`--json` prints the same for a script. `--min-distance`, `--max-speed-xy`, `--max-speed-z`,
`--max-altitude` and `--airborne-above` replace the limits saved in the file.

If your drones come closer together on purpose just above the pads, raise `--airborne-above` to
where your spacing rule starts.

From Python:

```python
from skyc_check import check

report = check("show.skyc")
print(report.ok, report.min_distance, report.problems)
```

## What it checks

| | How |
|---|---|
| **Timing** | Each drone leaves the ground at its `takeoffTime` and is done by its `landingTime` |
| **Spacing** | The closest any two drones come while both are above the file's `minNavAltitude` (2.5 m if it has none) |
| **Speed** | The fastest any drone goes, sideways and up or down |
| **Height** | The highest any drone goes |

The timing check is why this exists. In a `.skyc`, a trajectory's point times count from *that
drone's* `takeoffTime`, while the lights run on the show clock. A script that rewrites
trajectories with show times makes every drone fly late by its own takeoff delay: the lights slip
against the movement, and drones that were apart in the design no longer have to be. The file
still loads, and still looks right if you check it with the same mistake.

## What it doesn't

- It looks 10 times a second (`--rate` changes that), so a closer pass between two looks can be
  missed by a little.
- Acceleration, yaw, lights, geofences and spacing near the ground aren't checked.
- Only version 1 trajectories are read. Anything else is refused, not guessed at.

## Development

```bash
pip install -e . pytest
pytest
```

The tests build their own small shows. Please don't attach a client's show file to an issue.

To release: change `__version__`, then push a tag such as `v0.1.1`. The Publish workflow does the
rest.

## License

[MIT](LICENSE). An independent project, not made or endorsed by Skybrush or CollMot Robotics.
It contains no Skybrush code.
