"""Write the request contract of every command to the file the agent client ships.

Regenerate from the repository root (or anywhere) with:

    python app/scripts/export_request_contract.py

The output is client/src/sec_rag_client/contract.json. A test fails when the file differs
from ``request_contract()``, so rerun this command after changing the request tables in
``sec_rag/pipeline/application.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
CONTRACT_PATH = (Path(__file__).resolve().parents[2]
                 / "client" / "src" / "sec_rag_client" / "contract.json")


def render_contract() -> str:
    # The package beside this script, not another installed checkout of it.
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from sec_rag.pipeline.application import request_contract

    return json.dumps(request_contract(), indent=2, ensure_ascii=False) + "\n"


def main() -> None:
    CONTRACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONTRACT_PATH.write_text(render_contract(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
