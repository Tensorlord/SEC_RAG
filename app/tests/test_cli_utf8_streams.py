"""The server CLI reads and writes UTF-8 on its process streams whatever the platform's default
encoding is (a Windows pipe uses the ANSI code page, cp1250 here)."""

import io
import json
import sys

from sec_rag.pipeline.application import RESPONSE_ENVELOPE_VERSION
from sec_rag.pipeline.transports import cli_main

ARGUMENTS = ["facts", "search", "--output", "json", "--request-json", "-"]
BALLOT_BOX_WITH_X = "\u2612"  # not in cp1250
POLISH_COMPANY = "Za\u017c\u00f3\u0142\u0107 S.A."  # in cp1250 and in UTF-8, with other bytes


class EchoApplication:
    """Answers every request with a passage that holds a character outside cp1250."""

    foreground_timeout_seconds = 5
    index = None
    embedder = None

    async def execute(self, command, request, context):
        return {"version": RESPONSE_ENVELOPE_VERSION, "status": "ok",
                "body": {"company": request["company"],
                         "passage": f"{BALLOT_BOX_WITH_X} Large accelerated filer"}}


def run_with_process_streams(monkeypatch, request):
    """cli_main on its default streams, which are cp1250 text wrappers over byte buffers."""
    raw_out = io.BytesIO()
    stdin = io.TextIOWrapper(io.BytesIO(json.dumps(request, ensure_ascii=False).encode("utf-8")),
                             encoding="cp1250")
    stdout = io.TextIOWrapper(raw_out, encoding="cp1250", write_through=True)
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    code = cli_main(ARGUMENTS, application_factory=EchoApplication)
    stdout.flush()
    return code, raw_out.getvalue()


def test_passage_outside_the_platform_code_page_is_written_as_utf8(monkeypatch):
    code, written = run_with_process_streams(
        monkeypatch, {"company": "X", "period": "FY2025", "concept": "Revenues"})

    assert code == 0
    assert json.loads(written.decode("utf-8"))["body"]["passage"].startswith(BALLOT_BOX_WITH_X)


def test_request_sent_as_utf8_is_read_as_utf8(monkeypatch):
    code, written = run_with_process_streams(
        monkeypatch, {"company": POLISH_COMPANY, "period": "FY2025", "concept": "Revenues"})

    assert code == 0
    assert json.loads(written.decode("utf-8"))["body"]["company"] == POLISH_COMPANY


def test_streams_passed_by_the_caller_are_left_alone():
    out = io.StringIO()
    code = cli_main(ARGUMENTS, stdin=io.StringIO('{"company":"X","period":"FY2025","concept":"R"}'),
                    stdout=out, application_factory=EchoApplication)

    assert code == 0
    assert json.loads(out.getvalue())["body"]["passage"].startswith(BALLOT_BOX_WITH_X)
