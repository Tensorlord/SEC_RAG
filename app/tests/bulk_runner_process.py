"""Separate-process fake adapters; scenario/provider data comes from JSON."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_bulk_runner import Dependencies

case = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
root = Path(case["config"]["root"])
state_path = root / case["process"]["state_file"]
deps = Dependencies(case, "success")
if state_path.exists():
    saved = json.loads(state_path.read_text())
    deps.points = saved["points"]
    deps.downloads = saved["downloads"]


def boundary(name, accession):
    state_path.write_text(json.dumps({"points": deps.points, "downloads": deps.downloads}))
    if sys.argv[2] == "interrupt" and name == case["process"]["stop_boundary"]:
        os._exit(case["process"]["exit_code"])


print(json.dumps(deps.runner(boundary).run(case["manifest"])))
