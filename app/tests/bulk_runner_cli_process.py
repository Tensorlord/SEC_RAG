"""Runs the real runner CLI (``runner_cli.main``) over fake adapters in its own process.

``argv[1]`` is a JSON file with the runner case and a persisted fake-store path; the
rest are the CLI arguments. Fake store state survives process death because it is
written after every adapter mutation.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_bulk_runner import Dependencies  # noqa: E402

import sec_rag.bulk.runner_cli as cli  # noqa: E402
from sec_rag.bulk import sec_http  # noqa: E402
from sec_rag.bulk.runner import atomic_write  # noqa: E402

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
state_path = Path(spec["state_file"])


class PersistentDependencies(Dependencies):
    def save_state(self):
        atomic_write(state_path, json.dumps(
            {"points": self.points, "downloads": self.downloads}).encode())

    def get(self, url):
        response = super().get(url)
        self.save_state()
        return response

    def upsert(self, points):
        super().upsert(points)
        self.save_state()

    def delete_accession(self, accession):
        result = super().delete_accession(accession)
        self.save_state()
        return result


class Client:
    def __init__(self, access):
        self.access = access

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


deps = PersistentDependencies(spec["case"], "success")
if state_path.exists():
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    deps.points, deps.downloads = saved["points"], saved["downloads"]
cli.assemble = lambda config, base: (config, deps, deps.parse)
cli.QdrantStore = lambda config: deps
cli.SecSource = lambda client, template: deps
sec_http.SecHttpClient = Client
sec_http.load_access_config = lambda path: {}
raise SystemExit(cli.main(sys.argv[2:]))
