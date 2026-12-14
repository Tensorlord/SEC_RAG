"""Create and revoke HTTP caller credentials without storing bearer tokens."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import secrets
import sys
import tempfile
from pathlib import Path
from typing import TextIO

from sec_rag.pipeline.application import ConfigurationError
from sec_rag.pipeline.http_transport import _parse_registry, load_http_config


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="operator pipeline configuration path")
    actions = parser.add_subparsers(dest="action", required=True)
    create = actions.add_parser("create", help="create a caller token and print it once")
    create.add_argument("--name", required=True)
    create.add_argument("--read-per-minute", required=True, type=_positive_int)
    create.add_argument("--read-per-day", required=True, type=_positive_int)
    create.add_argument("--filings-index-per-minute", required=True, type=_positive_int)
    create.add_argument("--filings-index-per-day", required=True, type=_positive_int)
    revoke = actions.add_parser("revoke", help="revoke a caller by name")
    revoke.add_argument("--name", required=True)
    return parser


def _write_registry(path: Path, callers: list[dict]) -> None:
    content = json.dumps({"schema_version": 1, "callers": callers}, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".callers-", dir=path.parent, text=True)
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
        if os.name == "posix":
            os.chmod(path, 0o600)
    except Exception:
        with contextlib.suppress(OSError):
            os.close(fd)
        Path(temporary_name).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None, *, stdout: TextIO | None = None,
         stderr: TextIO | None = None) -> int:
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    try:
        args = _parser().parse_args(argv)
        config = load_http_config(args.config)
        path = config.caller_registry_path
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
            entries = _parse_registry(document)
        except FileNotFoundError:
            document = {"schema_version": 1, "callers": []}
            entries = ()
        existing = [
            {"token_sha256": token_hash, "caller": caller.name, "limits": caller.limits}
            for token_hash, caller in entries
        ]
        if args.action == "create":
            from sec_rag.pipeline.http_transport import _CALLER_NAME

            if not _CALLER_NAME.fullmatch(args.name) or any(
                caller["caller"] == args.name for caller in existing
            ):
                raise ConfigurationError("Caller registry is unavailable or invalid")
            token = secrets.token_urlsafe(32)
            limits = {
                "read": {"per_minute": args.read_per_minute, "per_day": args.read_per_day},
                "filings_index": {
                    "per_minute": args.filings_index_per_minute,
                    "per_day": args.filings_index_per_day,
                },
            }
            existing.append({
                "token_sha256": hashlib.sha256(token.encode("ascii")).hexdigest(),
                "caller": args.name,
                "limits": limits,
            })
            _write_registry(path, existing)
            stdout.write(token + "\n")
            return 0

        retained = [caller for caller in existing if caller["caller"] != args.name]
        if len(retained) == len(existing):
            raise ConfigurationError("Caller registry is unavailable or invalid")
        _write_registry(path, retained)
        return 0
    except SystemExit as exc:
        return int(exc.code)
    except (ConfigurationError, OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        stderr.write("sec-rag-caller: configuration_error\n")
        return 3
    except Exception:
        stderr.write("sec-rag-caller: internal_error\n")
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
