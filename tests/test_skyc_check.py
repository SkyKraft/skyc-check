import json
import zipfile

import numpy as np
import pytest

from skyc_check import Limits, check, load, main, positions

RULES = {"minDistance": 3, "maxVelocityXY": 5, "maxVelocityZ": 3, "maxAltitude": 100, "minNavAltitude": 2.5}


def hop(x, takeoff, height=40.0, late=0.0):
    """Up at 2 m/s, 10 s there, and down again. `late` shifts the point times."""
    up = height / 2
    points = [[0, [x, 0, 0], []]] + ([[late, [x, 0, 0], []]] if late else [])
    points += [[late + up, [x, 0, height], []], [late + up + 10, [x, 0, height], []], [late + 2 * up + 10, [x, 0, 0], []]]
    return {"version": 1, "takeoffTime": takeoff, "landingTime": takeoff + 2 * up + 10, "points": points}


def write(path, trajectories, rules=RULES, inline=False):
    with zipfile.ZipFile(path, "w") as z:
        drones = []
        for n, t in enumerate(trajectories, start=1):
            name = f"drones/Drone {n}/trajectory.json"
            if not inline:
                z.writestr(name, json.dumps(t))
            drones.append({"settings": {"name": f"Drone {n}", "trajectory": t if inline else {"$ref": f"./{name}#"}}})
        z.writestr("show.json", json.dumps({"version": 1, "swarm": {"drones": drones},
                                            "settings": {"validation": rules} if rules else {}}))
    return str(path)


@pytest.fixture
def skyc(tmp_path):
    return lambda *trajectories, **options: write(tmp_path / "show.skyc", trajectories, **options)


def test_a_good_show(skyc):
    report = check(skyc(hop(0, 0), hop(4, 5)))
    assert report.ok, report.problems
    assert (report.drones, report.duration) == (2, 55)
    assert report.min_distance == pytest.approx(4)
    assert report.max_speed_z == pytest.approx(2)
    assert report.max_speed_xy == pytest.approx(0)
    assert report.max_altitude == pytest.approx(40)


def test_too_close(skyc):
    report = check(skyc(hop(0, 0), hop(2, 0)))
    assert report.min_distance == pytest.approx(2)
    assert report.min_distance_between == ("Drone 1", "Drone 2")
    assert [p.split(":")[0] for p in report.problems] == ["spacing"]


def test_spacing_uses_the_show_clock(skyc):
    """On the same pad 60 s apart they never meet; without takeoffTime they'd be in one place."""
    report = check(skyc(hop(0, 0), hop(0, 60)))
    assert report.ok
    assert report.min_distance is None


def test_drones_near_the_ground_dont_count(skyc):
    assert check(skyc(hop(0, 0, height=2), hop(1, 0, height=2))).min_distance is None


@pytest.mark.parametrize("rule, value, word", [("maxVelocityZ", 1, "vertical speed"), ("maxAltitude", 30, "altitude")])
def test_limits_in_the_file(skyc, rule, value, word):
    problems = check(skyc(hop(0, 0), rules={**RULES, rule: value})).problems
    assert len(problems) == 1 and problems[0].startswith(word)


def test_horizontal_speed(skyc):
    dash = {"version": 1, "points": [[0, [0, 0, 10], []], [10, [60, 80, 10], []]]}
    report = check(skyc(dash))
    assert report.max_speed_xy == pytest.approx(10)
    assert [p.split(":")[0] for p in report.problems] == ["horizontal speed"]


def test_a_file_without_limits_is_measured_only(skyc):
    report = check(skyc(hop(0, 0), hop(1, 0), rules=None))
    assert report.ok
    assert report.min_distance == pytest.approx(1)


def test_limits_can_be_given(skyc):
    assert not check(skyc(hop(0, 0), hop(4, 0)), Limits(min_distance=5)).ok


def test_show_clock_times_are_found(skyc):
    """The fault this was written for: point times that include the takeoff delay."""
    problems = check(skyc(hop(0, 0), hop(10, 30, late=30))).problems
    assert len(problems) == 3 and all(p.startswith("timing") for p in problems)
    assert "1 drones stay on the ground" in problems[0] and "30.0 s (Drone 2)" in problems[0]
    assert "after their landingTime, up to 30.0 s" in problems[1]


def test_a_drone_that_never_flies_is_not_late(skyc):
    parked = {"version": 1, "takeoffTime": 30, "points": [[0, [9, 0, 0], []], [40, [9, 0, 0], []]]}
    assert check(skyc(hop(0, 0), parked)).ok


def test_curves(skyc):
    """Bezier segments of every degree, against the formula."""
    a, b, c, d = map(np.array, ([0.0, 0, 0], [0.0, 10, 0], [10.0, 10, 5], [10.0, 0, 5]))
    quarter = 0.25
    for inner, expected in (
        ([], a + (d - a) * quarter),
        ([b], (1 - quarter) ** 2 * a + 2 * (1 - quarter) * quarter * b + quarter ** 2 * d),
        ([b, c], (1 - quarter) ** 3 * a + 3 * (1 - quarter) ** 2 * quarter * b
         + 3 * (1 - quarter) * quarter ** 2 * c + quarter ** 3 * d),
    ):
        path = skyc({"version": 1, "takeoffTime": 5,
                     "points": [[0, a.tolist(), []], [8, d.tolist(), [p.tolist() for p in inner]]]})
        drone = load(path)[0][0]
        got = positions(drone, [0, 5, 7, 13, 99])
        np.testing.assert_allclose(got, [a, a, expected, d, d], atol=1e-12)


def test_a_jump_is_speed_not_a_crash(skyc):
    jump = {"version": 1, "points": [[0, [0, 0, 10], []], [5, [0, 0, 10], []], [5, [50, 0, 10], []], [9, [50, 0, 10], []]]}
    assert check(skyc(jump)).max_speed_xy > 100


def test_inline_trajectories(skyc):
    assert check(skyc(hop(0, 0), hop(4, 0), inline=True)).ok


@pytest.mark.parametrize("change", [{"version": 2}, {"points": []},
                                    {"points": [[5, [0, 0, 0], []], [1, [0, 0, 9], []]]},
                                    {"points": [[0, [0, 0, 0], []], [1, [0, 0, float("nan")], []]]}])
def test_what_it_cant_read_is_refused(skyc, change):
    with pytest.raises(ValueError):
        check(skyc({**hop(0, 0), **change}))


def test_command_line(skyc, tmp_path, capsys):
    good = skyc(hop(0, 0), hop(4, 0))
    assert main([good]) == 0
    assert "doesn't make the show safe" in capsys.readouterr().out
    assert main([good, "--min-distance", "5"]) == 1
    assert "PROBLEM  spacing" in capsys.readouterr().out
    assert main(["--json", good]) == 0
    assert json.loads(capsys.readouterr().out)["min_distance"] == pytest.approx(4)
    broken = tmp_path / "broken.skyc"
    broken.write_text("not a zip")
    assert main([str(broken), good]) == 2
    assert "can't be checked" in capsys.readouterr().err
