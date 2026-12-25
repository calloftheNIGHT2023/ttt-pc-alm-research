"""Independent, post-prediction checks of STAR-loc rows and paired intervals."""
import csv

import numpy as np


_STATIONS = frozenset((4, 5, 6, 7, 9, 10, 11, 12))


def _read(path):
    fields = ("time_s", "to_id", "range", "tag_pos_x", "tag_pos_y", "tag_pos_z", "gt_range")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [[float(row[field]) for field in fields]
                for row in csv.DictReader(f) if float(row["from_id"]) == 1]
    t = np.asarray(rows, dtype=np.float64)
    assert len(t) and np.all(np.diff(t[:, 0]) >= 0), path
    return t


def _calibration(path):
    data = _read(path)
    stations, biases = {}, {}
    for station in sorted(_STATIONS):
        rows = data[data[:, 1] == station]
        x, distance = rows[:, 3:6], rows[:, 6]
        # Center the squared-distance equations to cancel ||anchor||^2.
        rhs = np.sum(x*x, axis=1) - distance**2
        design = 2 * (x - x.mean(axis=0))
        v, _, rank, _ = np.linalg.lstsq(design, rhs - rhs.mean(), rcond=None)
        assert rank == 3, (path, station)
        stations[station] = v
        biases[station] = np.median(rows[:, 2] - distance)
    return stations, biases


def _windows(data):
    # Sequential scan on indices in the tag-1 stream, not original file indices.
    start, end, selected = 0, -1, []
    for t in np.arange(0, data[-1, 0] - 0.1, 0.1):
        while start < len(data) and data[start, 0] < t:
            start += 1
        if start + 8 > len(data):
            break
        batch = data[start:start+8]
        if start <= end or batch[-1, 0] - batch[0, 0] >= 0.06:
            continue
        if set(batch[:, 1]) == _STATIONS:
            selected.append(np.arange(start, start+8))
            end = start + 7
    indices = np.stack(selected)
    assert np.unique(indices).size == indices.size
    return indices


def rebuild(a, y, paths, cal, tests):
    """Reconstruct coordinates, supports and scored queries without solver imports."""
    assert len(tests) == len(set(tests)) == 4
    assert set(cal.values()).isdisjoint(tests)
    assert not ({paths[n].resolve() for n in cal.values()} &
                {paths[n].resolve() for n in tests})
    assert np.array_equal(np.unique(a["route"]), np.arange(4))
    assert y.shape == (len(a["route"]), 3)
    counts, gaps = [], dict(inputs_gap=0.0, ref_gap=0.0, query_gap=0.0)

    def check(field, value, ref, tol):
        assert value.shape == ref.shape
        error = float(np.max(np.abs(value - ref)))
        assert error < tol, (field, error)
        gaps[field] = max(gaps[field], error)

    for j, name in enumerate(tests):
        scene = int(name.rsplit("_s", 1)[-1])
        v, bias = _calibration(paths[cal[scene]])
        data = _read(paths[name])
        ix = _windows(data)
        rows = data[ix]
        mask = a["route"] == j
        counts.append(len(ix))
        assert np.array_equal(ix, a["row"][mask]), name
        assert np.array_equal(rows[:, :, 1], a["ids"][mask]), name
        assert np.array_equal(rows[:, :, 0], a["time"][mask]), name
        positions = np.array([[v[i] for i in ids] for ids in rows[:, :, 1]])
        corrected = np.array([[val - bias[i] for i, val in window[:5, 1:3]]
                              for window in rows])
        check("inputs_gap", positions[:, :5], a["A"][mask], 1e-7)
        check("inputs_gap", positions[:, 5:], a["Q"][mask], 1e-7)
        check("inputs_gap", np.maximum(0.05, corrected), a["Y"][mask], 1e-10)
        check("ref_gap", np.linalg.norm(positions - rows[:, :, 3:6], axis=2),
              rows[:, :, 6], 1e-7)
        check("query_gap", rows[:, 5:, 6], y[mask], 1e-10)
    return dict(n=sum(counts), routes=counts, **gaps)


def resample(a, delta):
    """Return equal-route paired mean and marginal 95% block bootstrap interval."""
    delta = np.asarray(delta, dtype=np.float64)
    assert delta.shape == a["route"].shape and np.isfinite(delta).all()
    assert np.array_equal(np.unique(a["route"]), np.arange(4))
    rng = np.random.default_rng(1222334)
    points, draws = [], []
    for j in range(4):
        take = a["route"] == j
        v = delta[take]
        blocks = a["time"][take, 0] // 5
        sums = np.array([v[blocks == b].sum() for b in np.unique(blocks)])
        counts = np.unique(blocks, return_counts=True)[1]
        n = len(counts)
        selection = rng.integers(0, n, size=(5000, n))
        points.append(v.mean())
        draws.append(sums[selection].sum(axis=1) / counts[selection].sum(axis=1))
    lo, hi = np.percentile(np.mean(draws, axis=0), [2.5, 97.5])
    return [float(np.mean(points)), float(lo), float(hi)]
