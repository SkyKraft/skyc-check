"""An independent second look at a .skyc drone show file.

    from skyc_check import check
    report = check("show.skyc")
    print(report.ok, report.problems)

A .skyc is a zip: show.json lists the drones, and each drone's trajectory is a list of points
[time, [x, y, z], control points], the control points making the segment that ends there a
Bezier curve. The times count from that drone's own takeoffTime, not from the start of the
show; the lights run on the show clock. Everything here is measured on the show clock, with
each drone's takeoffTime added, which is how the drones fly it.
"""
import argparse
import json
import posixpath
import sys
import zipfile
from dataclasses import asdict, dataclass, field

import numpy as np

__version__ = "0.1.0"
__all__ = ["Drone", "Limits", "Report", "check", "load", "positions"]

MOVED = 0.05       # m: a drone this far from its first point has left the ground
LATE_START = 2.0   # s: still on the ground this long after its takeoffTime
OVERRUN = 1.0      # s: still flying this long after its landingTime
ROUNDING = 0.01    # m and m/s: files store three decimals, so allow a hair past a limit


@dataclass
class Drone:
    name: str
    takeoff: float         # s on the show clock
    landing: float | None  # s on the show clock, if the file says
    times: np.ndarray      # (points,) s since takeoff
    points: np.ndarray     # (points, 3) m
    controls: np.ndarray   # (points - 1, 2, 3) m: each segment's two inner cubic control points


@dataclass
class Limits:
    """What to check against, in metres and seconds. None isn't checked."""
    min_distance: float | None = None
    max_speed_xy: float | None = None
    max_speed_z: float | None = None
    max_altitude: float | None = None
    airborne_above: float = 2.5  # spacing counts between drones that are both above this


@dataclass
class Report:
    drones: int
    duration: float
    limits: Limits
    min_distance: float | None  # None if two drones are never airborne together
    min_distance_at: float | None
    min_distance_between: tuple | None
    max_speed_xy: float
    max_speed_z: float
    max_altitude: float
    problems: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.problems


def _cubic(start, end, controls):
    """The inner control points of a segment, as a cubic curve whatever its degree."""
    if not controls:
        return start + (end - start) / 3, start + (end - start) * 2 / 3
    if len(controls) == 1:
        middle = np.array(controls[0], float)
        return start + (middle - start) * 2 / 3, end + (middle - end) * 2 / 3
    if len(controls) == 2:
        return np.array(controls[0], float), np.array(controls[1], float)
    raise ValueError(f"a segment has {len(controls)} control points; only up to 2 are supported")


def _follow(archive, value, base="show.json"):
    """A value from the show, which may be a {"$ref": "./file.json#"} to another file in it."""
    if isinstance(value, dict) and "$ref" in value:
        name = value["$ref"].split("#")[0]
        return json.loads(archive.read(posixpath.normpath(posixpath.join(posixpath.dirname(base), name))))
    return value


def load(path):
    """The drones and the limits in a .skyc file: (list of Drone, Limits)."""
    with zipfile.ZipFile(path) as archive:
        show = json.loads(archive.read("show.json"))
        drones = []
        for number, entry in enumerate(show["swarm"]["drones"], start=1):
            settings = entry.get("settings", {})
            name = settings.get("name") or f"Drone {number}"
            trajectory = _follow(archive, settings.get("trajectory"))
            if not trajectory or not trajectory.get("points"):
                raise ValueError(f"{name} has no trajectory")
            if trajectory.get("version") != 1:
                raise ValueError(f"{name}'s trajectory is version {trajectory.get('version')}; only 1 is supported")
            raw = trajectory["points"]
            times = np.array([p[0] for p in raw], float)
            points = np.array([p[1] for p in raw], float)
            if not (np.isfinite(times).all() and np.isfinite(points).all()):
                raise ValueError(f"{name}'s trajectory has a time or position that isn't a number")
            if (np.diff(times) < 0).any():
                raise ValueError(f"{name}'s trajectory goes back in time")
            controls = np.array([_cubic(a, b, p[2]) for a, b, p in zip(points, points[1:], raw[1:])], float)
            landing = trajectory.get("landingTime")
            drones.append(Drone(name, float(trajectory.get("takeoffTime") or 0),
                                None if landing is None else float(landing),
                                times, points, controls.reshape(-1, 2, 3)))
        if not drones:
            raise ValueError("the show has no drones")
        rules = _follow(archive, show.get("settings", {}).get("validation")) or {}
    limits = Limits(rules.get("minDistance"), rules.get("maxVelocityXY"), rules.get("maxVelocityZ"),
                    rules.get("maxAltitude"))
    if rules.get("minNavAltitude") is not None:
        limits.airborne_above = rules["minNavAltitude"]
    return drones, limits


def positions(drone, clock):
    """Where a drone is at each time on the show clock: an array (times, 3)."""
    since = np.asarray(clock, float) - drone.takeoff
    if len(drone.times) == 1:
        return np.repeat(drone.points, len(since), axis=0)
    since = np.clip(since, drone.times[0], drone.times[-1])
    i = np.clip(np.searchsorted(drone.times, since, side="right") - 1, 0, len(drone.times) - 2)
    length = drone.times[i + 1] - drone.times[i]
    u = np.divide(since - drone.times[i], length, out=np.ones_like(since), where=length > 0)[:, None]
    a, d, (b, c) = drone.points[i], drone.points[i + 1], drone.controls[i].swapaxes(0, 1)
    return (1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * b + 3 * (1 - u) * u ** 2 * c + u ** 3 * d


def _timing_problems(drones):
    """Point times written on the show clock instead of since takeoff make every drone fly late
    by its own takeoff delay. It shows as waiting on the ground after takeoffTime, and as still
    flying after landingTime."""
    late, over = [], []
    for drone in drones:
        away = np.flatnonzero(np.linalg.norm(drone.points - drone.points[0], axis=1) > MOVED)
        if not len(away):
            continue  # never flies
        waited = drone.times[away[0] - 1]
        if drone.takeoff > LATE_START and waited > LATE_START:
            late.append((waited, drone.name))
        if drone.landing is not None:
            extra = drone.takeoff + drone.times[-1] - drone.landing
            if extra > OVERRUN:
                over.append((extra, drone.name))
    problems = []
    if late:
        problems.append(f"timing: {len(late)} drones stay on the ground after their takeoffTime, "
                        f"up to {max(late)[0]:.1f} s ({max(late)[1]})")
    if over:
        problems.append(f"timing: {len(over)} drones are still flying after their landingTime, "
                        f"up to {max(over)[0]:.1f} s ({max(over)[1]})")
    if late or over:
        problems.append("timing: point times may have been written on the show clock; they should "
                        "count from each drone's takeoffTime")
    return problems


def check(path, limits=None, rate=10.0):
    """Check a .skyc file against `limits` (default: the ones saved in it), looking `rate` times
    a second. Raises ValueError, KeyError or zipfile.BadZipFile if it can't be read."""
    if rate <= 0:
        raise ValueError("rate must be more than 0")
    drones, saved = load(path)
    limits = limits or saved
    end = max(d.takeoff + d.times[-1] for d in drones)
    clock = np.append(np.arange(0, end, 1 / rate), end)
    flown = np.stack([positions(d, clock) for d in drones], axis=1)  # (times, drones, 3)

    closest, where, pair, height = np.inf, None, None, None
    for t, at in enumerate(flown):
        up = np.flatnonzero(at[:, 2] > limits.airborne_above)
        if len(up) < 2:
            continue
        apart = np.linalg.norm(at[up, None] - at[None, up], axis=2)
        np.fill_diagonal(apart, np.inf)
        nearest = apart.min()
        if nearest < closest:
            a, b = np.unravel_index(apart.argmin(), apart.shape)
            closest, where, pair = nearest, clock[t], (drones[up[a]].name, drones[up[b]].name)
            height = at[up[[a, b]], 2].min()

    step = np.diff(clock)
    keep = step > 0.5 / rate  # the last step can be tiny, which blows rounding up into speed
    moved = np.diff(flown, axis=0)[keep] / step[keep, None, None]
    speed_xy = float(np.linalg.norm(moved[..., :2], axis=2).max(initial=0))
    speed_z = float(np.abs(moved[..., 2]).max(initial=0))
    top = float(flown[..., 2].max())

    problems = _timing_problems(drones)
    if limits.min_distance is not None and closest < limits.min_distance - ROUNDING:
        problems.append(f"spacing: {pair[0]} and {pair[1]} come within {closest:.2f} m at {where:.1f} s, "
                        f"{height:.1f} m up (limit {limits.min_distance:g} m)")
    for what, value, limit, unit in (("horizontal speed", speed_xy, limits.max_speed_xy, "m/s"),
                                     ("vertical speed", speed_z, limits.max_speed_z, "m/s"),
                                     ("altitude", top, limits.max_altitude, "m")):
        if limit is not None and value > limit + ROUNDING:
            problems.append(f"{what}: reaches {value:.2f} {unit} (limit {limit:g} {unit})")
    found = pair is not None
    return Report(len(drones), float(end), limits, float(closest) if found else None,
                  float(where) if found else None, pair, speed_xy, speed_z, top, problems)


def _print(path, report):
    def limit(value, unit):
        return "not checked: no limit" if value is None else f"limit {value:g} {unit}"

    print(f"{path}: {report.drones} drones, {report.duration:.1f} s")
    nearest = "never two in the air" if report.min_distance is None else f"{report.min_distance:.2f} m"
    print(f"  closest two drones  {nearest:>10}   {limit(report.limits.min_distance, 'm')}")
    print(f"  horizontal speed    {report.max_speed_xy:6.2f} m/s   {limit(report.limits.max_speed_xy, 'm/s')}")
    print(f"  vertical speed      {report.max_speed_z:6.2f} m/s   {limit(report.limits.max_speed_z, 'm/s')}")
    print(f"  highest point       {report.max_altitude:8.2f} m   {limit(report.limits.max_altitude, 'm')}")
    for problem in report.problems:
        print(f"  PROBLEM  {problem}")
    if report.ok:
        print("  Nothing found by these checks. That doesn't make the show safe to fly.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="skyc-check", description="Check .skyc drone show files as they would fly.")
    parser.add_argument("files", nargs="+", metavar="show.skyc")
    parser.add_argument("--min-distance", type=float, metavar="M", help="instead of the limit saved in the file")
    parser.add_argument("--max-speed-xy", type=float, metavar="M/S")
    parser.add_argument("--max-speed-z", type=float, metavar="M/S")
    parser.add_argument("--max-altitude", type=float, metavar="M")
    parser.add_argument("--airborne-above", type=float, metavar="M",
                        help="only check spacing between drones that are both above this")
    parser.add_argument("--rate", type=float, default=10.0, help="times a second to look (default 10)")
    parser.add_argument("--json", action="store_true", help="print one JSON object per file")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    if args.rate <= 0:
        parser.error("--rate must be more than 0")
    status = 0
    for path in args.files:
        try:
            limits = load(path)[1]
            for name in ("min_distance", "max_speed_xy", "max_speed_z", "max_altitude", "airborne_above"):
                if getattr(args, name) is not None:
                    setattr(limits, name, getattr(args, name))
            report = check(path, limits, args.rate)
        except (OSError, ValueError, KeyError, TypeError, IndexError, zipfile.BadZipFile) as e:
            status = 2
            print(json.dumps({"file": path, "ok": False, "error": str(e)}) if args.json
                  else f"{path}: can't be checked: {e}", file=sys.stdout if args.json else sys.stderr)
            continue
        if not report.ok:
            status = max(status, 1)
        if args.json:
            print(json.dumps({"file": path, "ok": report.ok, **asdict(report)}))
        else:
            _print(path, report)
    return status


if __name__ == "__main__":
    sys.exit(main())
