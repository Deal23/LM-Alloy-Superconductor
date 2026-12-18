"""Check the phase-job payload against the inferred CSV rows and the saved PNG."""
import base64
import csv
import io
from queue import Queue

import matplotlib as mpl
import numpy as np
import pytest
from flask import Flask
from PIL import Image

from ml.visualization import phase_jobs
from ml.visualization.visualization_api import visualization_bp


@pytest.fixture
def make_job(monkeypatch, tmp_path):
    app = Flask(__name__)
    app.register_blueprint(visualization_bp)
    client = app.test_client()
    monkeypatch.setattr(phase_jobs.config, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(phase_jobs.config, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(phase_jobs, "JOBS", {})
    key = "ET_hover_test"
    monkeypatch.setattr(phase_jobs.ModelService, "list_available", lambda root: [{"key": key}])
    # Hand the real worker back to the test, so running/completed checks need no polling.
    pending = Queue()
    run = phase_jobs.run
    monkeypatch.setattr(phase_jobs, "run", lambda *args: pending.put(args))

    def generate(elements, steps, dpi, fixed=()):
        inferred = []

        class Model:
            def predict(self, frame):
                values = frame[elements].to_numpy()
                assert np.allclose(values.sum(axis=1), 1)
                tc = 2.345 + values ** 2 @ np.arange(1, len(elements) + 1)
                inferred.extend((*row, value) for row, value in zip(values, tc))
                return tc

        entry = {"model": Model(), "features": list(reversed(elements))}
        monkeypatch.setattr(phase_jobs.ModelService, "select", lambda key, root: entry)
        response = client.post("/api/visualize/phase/jobs", json={
            "elements": elements, "steps": steps, "dpi": dpi, "model_key": key, "fixed_percentages": list(fixed),
        })
        assert response.status_code == 202, response.json
        url = "/api/visualize/phase/jobs/" + response.json["job_id"]
        running = client.get(url).json
        assert running["status"] == "running" and "hover" not in running
        assert client.get(url + "/download").status_code == 404
        run(*pending.get(timeout=5))
        result = client.get(url).json
        assert result["status"] == "completed", result.get("error")
        assert result["elements"] == elements and "path" not in result

        download = client.get(url + "/download")
        assert download.status_code == 200
        reader = csv.reader(io.StringIO(download.get_data(as_text=True)))
        assert next(reader) == [*(f"{e}_atomic_fraction" for e in elements), "predicted_tc_K"]
        rows = [tuple(map(float, row)) for row in reader]
        assert rows == inferred  # Also excludes extra inference for the image or hover.
        expected = steps + 1 if len(elements) == 2 else (steps + 1) * (steps + 2) // 2
        assert len(rows) == result["total"] == result["completed"] == expected
        csv_tc = {r[:-1]: r[-1] for r in rows}
        points = result["hover"]["points"]
        assert len({tuple(p["fractions"]) for p in points}) == len(points)
        for p in points:
            assert 0 <= p["x"] <= 1 and 0 <= p["y"] <= 1
            assert p["tc"] == csv_tc[tuple(p["fractions"])]
        with Image.open(io.BytesIO(base64.b64decode(result["image"]))) as image:
            assert image.format == "PNG"
            assert image.info["dpi"] == pytest.approx((dpi, dpi), abs=.02)
            return result, np.array(image.convert("RGB"))

    return generate


def assert_ink_at(pixels, point, rgb):
    """Look in a few-pixel neighborhood to allow antialiasing and subpixel strokes."""
    height, width = pixels.shape[:2]
    x, y = np.round(np.asarray(point) * [width, height]).astype(int)
    patch = pixels[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].astype(int)
    assert np.any(np.all(np.abs(patch - rgb) < 36, axis=2)), (point, x, y, rgb)


@pytest.mark.parametrize(("steps", "dpi"), [(7, 72), (113, 211)])
def test_binary_line_and_axes_match_the_final_png(make_job, steps, dpi):
    # Non-default padding makes an uncropped transData noticeably wrong.
    with mpl.rc_context({"savefig.pad_inches": .47, "axes.edgecolor": "#901fbc", "axes.linewidth": 1.0}):
        result, pixels = make_job(["In", "Ga"], steps, dpi)
    points = result["hover"]["points"]
    assert len(points) == steps + 1  # Binary is not capped by the ternary hover density.
    xs = [p["x"] for p in points]
    assert xs == sorted(xs)
    left, right, upper_right, upper_left = domain = np.asarray(result["hover"]["domain"])
    assert left[0] < right[0] and left[1] > upper_left[1]
    assert [left[0], right[0], left[1], upper_left[1]] == pytest.approx(
        [upper_left[0], upper_right[0], right[1], upper_right[1]])
    for start, end in zip(domain, np.roll(domain, -1, axis=0)):
        assert_ink_at(pixels, (start + end) / 2, [144, 31, 188])  # actual axes spines
    for p in points:
        assert p["x"] == pytest.approx(left[0] + (right[0] - left[0]) * p["fractions"][0])
        assert_ink_at(pixels, (p["x"], p["y"]), [7, 139, 145])  # plotted Tc curve


@pytest.mark.parametrize(("extra", "fixed", "dpi"), [([], [], 89), (["Bi", "Ag"], [17.5, 8], 193)])
def test_ternary_and_fixed_slice_use_real_png_vertices_and_whole_fractions(make_job, extra, fixed, dpi):
    with mpl.rc_context({"savefig.pad_inches": .38, "font.size": 13}):
        result, pixels = make_job(["Sn", "In", "Ga", *extra], 7, dpi, fixed)
    a, b, c = domain = np.asarray(result["hover"]["domain"])
    assert a[0] < c[0] < b[0] and c[1] < a[1]
    assert a[1] == pytest.approx(b[1])
    # The colored scale is still present to the right, outside the triangular hit domain.
    right_strip = pixels[:, int(np.ceil(b[0] * pixels.shape[1])) + 2:]
    assert (np.ptp(right_strip, axis=2) > 80).sum(axis=0).max() > pixels.shape[0] / 5
    for start, end in zip(domain, np.roll(domain, -1, axis=0)):
        for t in (0, .25, .5, .75):
            assert_ink_at(pixels, start * (1 - t) + end * t, [55, 71, 79])  # triangle outline
    points = result["hover"]["points"]
    assert len(points) == result["total"]
    for p in points:
        fractions = p["fractions"]
        assert fractions[3:] == [percent / 100 for percent in fixed]
        variable = np.asarray(fractions[:3])
        assert variable.sum() == pytest.approx(1 - sum(fixed) / 100)
        assert [p["x"], p["y"]] == pytest.approx((variable / variable.sum()) @ domain)


def test_hover_subsamples_the_rendered_grid_and_all_three_edges(make_job, monkeypatch):
    # Exercise both levels of sampling plus multiple streamed chunks without a 50M-row job.
    monkeypatch.setattr(phase_jobs, "PREVIEW_STEPS", 99)
    plotted = set()
    render = phase_jobs.render

    def capture(elements, fixed, preview, *args):
        plotted.update((a, b) for a, b, tc in preview)
        return render(elements, fixed, preview, *args)

    monkeypatch.setattr(phase_jobs, "render", capture)
    result, _ = make_job(["Ga", "In", "Sn"], 161, 72)
    fractions = [p["fractions"] for p in result["hover"]["points"]]
    assert len(fractions) <= 2210 < len(plotted) < result["total"]
    assert {(a, b) for a, b, c in fractions} <= plotted
    for k in range(3):
        edge = sorted(row[(k + 1) % 3] for row in fractions if row[k] == 0)
        assert edge[0] == 0 and edge[-1] == 1  # both corners and representative points along the edge
        assert max(np.diff(edge)) < .04
