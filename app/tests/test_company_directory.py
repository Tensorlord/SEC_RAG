"""The company directory: matching, limits, freshness, failure and its configuration loader.

Every expectation is derived by hand from the directory's rules (matching as described in the
"Company lookup" section of ON_DEMAND_CLI.md) and written next to the small catalog it is
derived for; none comes from the real SEC file.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import pytest

from sec_rag.errors import CompanyDirectoryUnavailable, ConfigurationError
from sec_rag.pipeline.company_directory import CompanyDirectory, CompanyDirectoryConfig

APP_ROOT = Path(__file__).resolve().parents[1]
CHECKED_IN_CONFIG = APP_ROOT / "config" / "on_demand.v1.json"
FETCHED_AT = 1_700_000_000.0  # 2023-11-14T22:13:20Z
FETCHED_AT_TEXT = "2023-11-14T22:13:20Z"
PAUSE = 60  # no new download for 60 seconds after a failed attempt


def member(cik, ticker, title):
    return {"cik_str": cik, "ticker": ticker, "title": title}


def catalog(*members):
    """The parsed file: an object whose members are named "0", "1", ... as the SEC's are."""
    return {str(index): value for index, value in enumerate(members)}


def config(**changes):
    values = {"max_matches": 25, "max_response_bytes": 16384, "ttl_seconds": 86400,
              "download_wait_seconds": 20}
    return CompanyDirectoryConfig(**{**values, **changes})


class Clock:
    def __init__(self, now=FETCHED_AT):
        self.now = now

    def __call__(self):
        return self.now


class Download:
    """A counting fake download that returns the file it holds, or raises what it was given."""

    def __init__(self, file=None, error=None):
        self.file, self.error, self.calls = file, error, 0

    async def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.file


def directory(file, clock=None, **changes):
    clock = clock or Clock()
    download = Download(file)
    return CompanyDirectory(config(**changes), download, clock), download, clock


async def ciks(file, query, **changes):
    found, _, _ = directory(file, **changes)
    body = await found.search(query)
    return [row["cik"] for row in body["matches"]]


# --- matching ----------------------------------------------------------------------------------

async def test_a_word_is_a_substring_of_a_name():
    file = catalog(member(1, "HVE", "Harborview Education"), member(2, "ABC", "Abacus Corp"))
    assert await ciks(file, "harbor") == ["0000000001"]


async def test_every_word_is_required():
    file = catalog(member(1, "ACMW", "ACMEWORKS INC"), member(2, "ACMH", "Acme Harbor Inc."))
    assert await ciks(file, "acme") == ["0000000001", "0000000002"]
    assert await ciks(file, "acme harbor") == ["0000000002"]


async def test_the_query_is_normalized_like_the_name():
    file = catalog(member(1, "ACMH", "Acme Harbor Inc."), member(2, "T", "AT&T Inc."))
    assert await ciks(file, "Acme,  HARBOR!") == ["0000000001"]
    assert await ciks(file, "AT&T") == ["0000000002"]
    assert await ciks(file, "at t") == ["0000000002"]


async def test_the_normalized_name_collapses_runs_of_punctuation_and_blanks():
    file = catalog(member(1, "ABC", "Alpha  --  Beta"))
    assert await ciks(file, "alpha beta") == ["0000000001"]


async def test_a_word_found_only_in_a_ticker_matches():
    file = catalog(member(1, "ACMH", "Alpha Corp"), member(2, "XYZ", "Beta Corp"))
    assert await ciks(file, "acmh") == ["0000000001"]


async def test_a_word_is_looked_for_in_every_ticker_of_the_entry():
    file = catalog(member(1, "AAA", "Alpha"), member(2, "BBB", "Beta"), member(1, "AIQD", "Alpha"))
    assert await ciks(file, "ai") == ["0000000001"]


async def test_a_hyphenated_ticker_is_found_by_the_part_before_its_hyphen():
    file = catalog(member(1, "BRK-B", "Berkshire Hathaway"), member(2, "XYZ", "Beta"))
    assert await ciks(file, "brk") == ["0000000001"]


async def test_a_hyphen_in_the_query_separates_words_it_is_not_matched_against_the_ticker():
    # abc-d is the words abc and d; ABCXD holds both as substrings although it has no hyphen.
    file = catalog(member(1, "ABCXD", "Zeta Corp"), member(2, "ABC-D", "Eta Corp"),
                   member(3, "XYZ", "Theta"))
    assert await ciks(file, "abc-d") == ["0000000001", "0000000002"]
    assert await ciks(file, "brk-b") == []


async def test_a_ticker_word_and_a_name_word_in_one_query():
    file = catalog(member(1, "ACMH", "Alpha Corp"), member(2, "ACMH", "Beta Corp"))
    assert await ciks(file, "acmh beta") == ["0000000002"]


async def test_a_repeated_word_counts_once():
    file = catalog(member(1, "ABC", "Alpha"))
    assert await ciks(file, "alpha alpha ALPHA") == ["0000000001"]


async def test_matches_keep_the_order_of_the_file_and_are_not_sorted():
    file = catalog(member(30, "C", "Zed Corp"), member(5, "A", "Zed Inc"), member(17, "B", "Zed Ltd"))
    assert await ciks(file, "zed") == ["0000000030", "0000000005", "0000000017"]


async def test_one_entry_per_cik_with_tickers_merged_in_order_and_upper_cased():
    file = catalog(member(7, "bb", "Alpha Corp"), member(9, "ZZ", "Other"),
                   member(7, "AA", "Alpha Corp"), member(7, "Bb", "Alpha Corp"))
    body = await directory(file)[0].search("alpha")
    assert body["matches"] == [{"cik": "0000000007", "name": "Alpha Corp", "tickers": ["BB", "AA"]}]
    assert body["total_matches"] == 1


async def test_the_entry_of_a_cik_sits_where_that_cik_first_appears():
    file = catalog(member(1, "AA", "Zed One"), member(2, "BB", "Zed Two"), member(1, "CC", "Zed One"))
    assert await ciks(file, "zed") == ["0000000001", "0000000002"]


async def test_a_cik_with_two_titles_keeps_the_first():
    file = catalog(member(7, "AA", "First Name Inc"), member(7, "BB", "Second Name Inc"))
    found = directory(file)[0]
    assert (await found.search("first"))["matches"][0]["name"] == "First Name Inc"
    assert (await found.search("second"))["matches"] == []


async def test_the_name_is_the_original_title_and_the_cik_is_padded_to_ten_digits():
    file = catalog(member(320193, "AAPL", "Apple Inc."))
    body = await directory(file)[0].search("apple")
    assert body["matches"] == [{"cik": "0000320193", "name": "Apple Inc.", "tickers": ["AAPL"]}]


async def test_a_ticker_under_two_ciks_appears_in_both_entries():
    file = catalog(member(1, "MOD", "Modine"), member(2, "MOD", "Modexus"))
    body = await directory(file)[0].search("mod")
    assert [(row["cik"], row["tickers"]) for row in body["matches"]] == [
        ("0000000001", ["MOD"]), ("0000000002", ["MOD"])]


async def test_two_entries_with_one_name_and_two_ciks_are_two_rows():
    file = catalog(member(1, "WQEY", "WISeQey Corp."), member(2, "WSKEF", "WISeQey Corp."))
    body = await directory(file)[0].search("wiseqey")
    assert [(row["cik"], row["tickers"]) for row in body["matches"]] == [
        ("0000000001", ["WQEY"]), ("0000000002", ["WSKEF"])]


async def test_no_match_is_an_ok_body_with_an_empty_list():
    body = await directory(catalog(member(1, "AA", "Alpha")))[0].search("nothing")
    assert body == {"matches": [], "total_matches": 0, "truncated": False,
                    "catalog_fetched_at": FETCHED_AT_TEXT}


async def test_the_body_holds_exactly_the_four_fields_in_the_documented_order():
    body = await directory(catalog(member(1, "AA", "Alpha")))[0].search("alpha")
    assert list(body) == ["matches", "total_matches", "truncated", "catalog_fetched_at"]
    assert list(body["matches"][0]) == ["cik", "name", "tickers"]


async def test_a_body_handed_out_cannot_change_the_form():
    found = directory(catalog(member(1, "AA", "Alpha")))[0]
    (await found.search("alpha"))["matches"][0]["tickers"].append("HACKED")
    assert (await found.search("alpha"))["matches"][0]["tickers"] == ["AA"]


async def test_a_query_without_a_word_is_refused_and_does_not_match_everything():
    # The application refuses such a query first; the directory must not answer it
    # with the whole catalog.
    with pytest.raises(ValueError):
        await directory(catalog(member(1, "AA", "Alpha")))[0].search("&&&")


# Mutation-style cases on small catalogs.

async def test_words_are_not_joined():
    file = catalog(member(1, "ORLY", "O'Reilly Automotive"))
    assert await ciks(file, "oreilly") == []
    assert await ciks(file, "o'reilly") == ["0000000001"]
    assert await ciks(file, "o reilly") == ["0000000001"]


async def test_words_are_not_split():
    file = catalog(member(1, "DAL", "DELTA AIR LINES"), member(2, "XYZ", "Sky Airlines"))
    assert await ciks(file, "airlines") == ["0000000002"]
    # air and lines are both substrings of "delta air lines" and of "sky airlines"
    assert await ciks(file, "air lines") == ["0000000001", "0000000002"]


async def test_at_t_is_two_words_and_att_is_not_at_t():
    file = catalog(member(1, "T", "AT&T INC."), member(2, "HY", "Hyatt Hotels"),
                   member(3, "ZZ", "Zed"))
    # at and t are both substrings of "at t inc" and of "hyatt hotels". The one word att is a
    # substring of "hyatt hotels" only: the normalized name of AT&T is "at t inc", with a blank.
    assert await ciks(file, "at&t") == ["0000000001", "0000000002"]
    assert await ciks(file, "att") == ["0000000002"]


async def test_a_cik_typed_as_the_query_finds_nothing():
    file = catalog(member(1234567, "ACMH", "Acme Harbor Inc."))
    assert await ciks(file, "1234567") == []
    assert await ciks(file, "0001234567") == []


async def test_a_full_width_word_does_not_match_and_a_dotted_capital_i_is_two_words():
    file = catalog(member(1, "AA", "Alpha Inc"), member(2, "BB", "Beta Corp"))
    assert await ciks(file, "ｉｎｃ") == []
    # İ lower-cases to i and a combining dot, which becomes a blank: the words i and nc.
    # "alpha inc" holds both (i in alpha, nc in inc); "beta corp" holds no nc.
    assert await ciks(file, "İNC") == ["0000000001"]


async def test_an_emoji_is_a_silent_blank():
    file = catalog(member(1, "AA", "Apple Inc"))
    assert await ciks(file, "apple🚀") == ["0000000001"]
    assert await ciks(file, "🚀apple🚀 inc") == ["0000000001"]


async def test_a_title_without_letter_or_digit_is_kept_found_by_its_ticker_and_never_by_a_name_word():
    file = catalog(member(1, "XYZ", "!!"), member(2, "AA", "Alpha"))
    body = await directory(file)[0].search("xyz")
    assert body["matches"] == [{"cik": "0000000001", "name": "!!", "tickers": ["XYZ"]}]
    # The name has no word at all, so a word of the query that is no part of the ticker finds nothing.
    assert await ciks(file, "xyz alpha") == []
    assert await ciks(file, "alpha") == ["0000000002"]


# --- limits ------------------------------------------------------------------------------------

def numbered(count, title="Zed Corp"):
    return catalog(*(member(index + 1, f"T{index}", f"{title} {index}") for index in range(count)))


async def test_exactly_max_matches_is_not_truncated_and_one_more_is():
    body = await directory(numbered(3), max_matches=3)[0].search("zed")
    assert (len(body["matches"]), body["total_matches"], body["truncated"]) == (3, 3, False)
    body = await directory(numbered(4), max_matches=3)[0].search("zed")
    assert (len(body["matches"]), body["total_matches"], body["truncated"]) == (3, 4, True)
    assert [row["cik"] for row in body["matches"]] == ["0000000001", "0000000002", "0000000003"]


async def test_total_matches_counts_every_matching_entry():
    body = await directory(numbered(12), max_matches=2)[0].search("zed")
    assert body["total_matches"] == 12 and len(body["matches"]) == 2


async def test_the_byte_cap_binds_and_cuts_at_the_first_entry_that_does_not_fit():
    long_name = "Z" * 400
    file = catalog(*(member(index, f"T{index}", f"{long_name}{index}") for index in range(1, 6)))
    body = await directory(file, max_response_bytes=1024, max_matches=25)[0].search("zzz")
    # A row is about 450 bytes and the empty body about 100: two rows fit in 1024, three do not.
    assert [row["cik"] for row in body["matches"]] == ["0000000001", "0000000002"]
    assert body["total_matches"] == 5 and body["truncated"] is True
    assert len(json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")) <= 1024


async def test_the_size_counted_is_the_default_separators_and_utf8_bytes():
    # Each name holds "ë": 2 bytes in UTF-8, 6 as a \u escape. The body below is written by hand
    # with the default separators; a compact count is shorter and an escaped count longer, so
    # either one would cut the answer at the wrong place.
    padding = "x" * 300
    names = [f"Zoë {padding} {label}" for label in ("One", "Two", "Three")]
    file = catalog(member(1, "AB", names[0]), member(2, "CD", names[1]), member(3, "EF", names[2]))
    expected = (
        '{"matches": ['
        f'{{"cik": "0000000001", "name": "{names[0]}", "tickers": ["AB"]}}, '
        f'{{"cik": "0000000002", "name": "{names[1]}", "tickers": ["CD"]}}, '
        f'{{"cik": "0000000003", "name": "{names[2]}", "tickers": ["EF"]}}], '
        '"total_matches": 3, "truncated": false, "catalog_fetched_at": "2023-11-14T22:13:20Z"}'
    )
    exact = len(expected.encode("utf-8"))
    assert exact > 1024  # the cap is a value the loader accepts

    body = await directory(file, max_response_bytes=exact)[0].search("zo")
    assert json.dumps(body, ensure_ascii=False, allow_nan=False) == expected

    body = await directory(file, max_response_bytes=exact - 1)[0].search("zo")
    assert [row["cik"] for row in body["matches"]] == ["0000000001", "0000000002"]
    assert body["truncated"] is True and body["total_matches"] == 3


# --- freshness ---------------------------------------------------------------------------------

FILE = catalog(member(1, "AA", "Alpha Corp"))


async def test_nothing_is_downloaded_before_the_first_lookup():
    _, download, _ = directory(FILE)
    assert download.calls == 0


async def test_the_first_lookup_downloads_once_and_one_inside_the_ttl_does_not():
    found, download, clock = directory(FILE, ttl_seconds=100)
    await found.search("alpha")
    clock.now += 99
    await found.search("alpha")
    assert download.calls == 1


async def test_a_lookup_after_the_ttl_downloads_again():
    found, download, clock = directory(FILE, ttl_seconds=100)
    await found.search("alpha")
    clock.now += 100
    await found.search("alpha")
    assert download.calls == 2


async def test_catalog_fetched_at_is_the_download_time_and_does_not_move_on_a_cached_lookup():
    found, _, clock = directory(FILE, ttl_seconds=100)
    first = await found.search("alpha")
    clock.now += 50
    second = await found.search("alpha")
    assert first["catalog_fetched_at"] == second["catalog_fetched_at"] == FETCHED_AT_TEXT
    clock.now += 50  # 2023-11-14T22:15:00Z is 100 seconds after the first download
    third = await found.search("alpha")
    assert third["catalog_fetched_at"] == "2023-11-14T22:15:00Z"


async def _start(found, query, steps=3):
    task = asyncio.create_task(found.search(query))
    for _ in range(steps):
        await asyncio.sleep(0)
    return task


class Gate:
    """A download that waits until released and counts its calls."""

    def __init__(self, file=FILE):
        self.release, self.calls, self.file = asyncio.Event(), 0, file

    async def __call__(self):
        self.calls += 1
        await self.release.wait()
        return self.file


async def test_two_concurrent_lookups_share_one_download():
    gate = Gate()
    found = CompanyDirectory(config(), gate, Clock())
    first, second = await _start(found, "alpha"), await _start(found, "corp")
    gate.release.set()
    bodies = await asyncio.gather(first, second)
    assert gate.calls == 1
    assert all(len(body["matches"]) == 1 for body in bodies)


async def test_a_cancelled_waiter_does_not_cancel_the_download_for_the_others():
    gate = Gate()
    found = CompanyDirectory(config(), gate, Clock())
    cancelled, survivor = await _start(found, "alpha"), await _start(found, "alpha")
    cancelled.cancel()
    await asyncio.sleep(0)
    gate.release.set()
    body = await survivor
    assert len(body["matches"]) == 1 and gate.calls == 1
    with pytest.raises(asyncio.CancelledError):
        await cancelled


async def test_the_waiter_that_started_the_download_can_be_cancelled_without_harm():
    gate = Gate()
    found = CompanyDirectory(config(), gate, Clock())
    starter, other = await _start(found, "alpha"), await _start(found, "alpha")
    starter.cancel()
    await asyncio.sleep(0)
    gate.release.set()
    assert len((await other)["matches"]) == 1 and gate.calls == 1


async def test_when_every_waiter_is_cancelled_the_download_still_finishes_for_the_next_lookup():
    gate = Gate()
    found = CompanyDirectory(config(), gate, Clock())
    lone = await _start(found, "alpha")
    lone.cancel()
    gate.release.set()
    await asyncio.sleep(0.01)
    body = await found.search("alpha")
    assert len(body["matches"]) == 1 and gate.calls == 1


async def test_a_cancelled_download_releases_the_single_flight_slot():
    attempts = []

    async def download():
        attempts.append(1)
        if len(attempts) == 1:
            raise asyncio.CancelledError
        return FILE

    found = CompanyDirectory(config(), download, Clock())
    # The lookup that waited for the cancelled download is not itself cancelled: it finds no form.
    with pytest.raises(CompanyDirectoryUnavailable):
        await found.search("alpha")
    # The cancelled attempt does not hold the slot: the next lookup downloads again.
    body = await found.search("alpha")
    assert len(attempts) == 2 and len(body["matches"]) == 1


async def test_a_fetch_that_outlasts_download_wait_seconds_counts_as_failed():
    async def download():
        await asyncio.sleep(10)
        return FILE

    found = CompanyDirectory(config(download_wait_seconds=0.05), download, Clock())
    with pytest.raises(CompanyDirectoryUnavailable):
        await found.search("alpha")


async def test_a_failed_download_with_an_older_form_serves_it_with_the_old_time():
    found, download, clock = directory(FILE, ttl_seconds=100)
    await found.search("alpha")
    download.error = RuntimeError("sec down")
    clock.now += 500
    body = await found.search("alpha")
    assert download.calls == 2
    assert [row["cik"] for row in body["matches"]] == ["0000000001"]
    assert body["catalog_fetched_at"] == FETCHED_AT_TEXT


async def test_a_failed_download_without_an_older_form_is_unavailable():
    found = CompanyDirectory(config(), Download(error=RuntimeError("sec down")), Clock())
    with pytest.raises(CompanyDirectoryUnavailable):
        await found.search("alpha")


async def test_no_new_attempt_inside_sixty_seconds_of_a_failure_and_one_after():
    found, download, clock = directory(FILE, ttl_seconds=100)
    await found.search("alpha")
    download.error = RuntimeError("sec down")
    clock.now += 500
    await found.search("alpha")
    assert download.calls == 2
    clock.now += PAUSE - 1
    await found.search("alpha")
    assert download.calls == 2
    clock.now += 1
    await found.search("alpha")
    assert download.calls == 3


async def test_inside_the_pause_without_a_form_the_answer_is_unavailable_at_once():
    download = Download(error=RuntimeError("sec down"))
    clock = Clock()
    found = CompanyDirectory(config(), download, clock)
    for _ in range(2):
        with pytest.raises(CompanyDirectoryUnavailable):
            await found.search("alpha")
    assert download.calls == 1
    clock.now += PAUSE
    download.error, download.file = None, FILE
    assert len((await found.search("alpha"))["matches"]) == 1


async def test_a_success_after_a_failure_serves_the_new_form():
    found, download, clock = directory(FILE, ttl_seconds=100)
    await found.search("alpha")
    download.error = RuntimeError("sec down")
    clock.now += 200
    await found.search("alpha")
    download.error, download.file = None, catalog(member(2, "BB", "Beta Corp"))
    clock.now += PAUSE
    body = await found.search("beta")
    assert [row["cik"] for row in body["matches"]] == ["0000000002"]
    assert body["catalog_fetched_at"] == "2023-11-14T22:17:40Z"  # 260 seconds after the first download


UNREADABLE = {
    "not an object": [member(1, "AA", "Alpha")],
    "empty": {},
    "a member that is not an object": {"0": "text"},
    "a member that is null": {"0": None},
    "cik zero": catalog(member(0, "AA", "Alpha")),
    "cik a string": catalog(member("1", "AA", "Alpha")),
    "cik a boolean": catalog(member(True, "AA", "Alpha")),
    "cik negative": catalog(member(-3, "AA", "Alpha")),
    "ticker blank": catalog(member(1, "  ", "Alpha")),
    "ticker not a string": catalog(member(1, 5, "Alpha")),
    "title blank": catalog(member(1, "AA", " ")),
    "title not a string": catalog(member(1, "AA", None)),
    "ticker missing": {"0": {"cik_str": 1, "title": "Alpha"}},
    "one bad member among good ones": catalog(member(1, "AA", "Alpha"), member(2, "BB", "")),
}


@pytest.mark.parametrize("file", UNREADABLE.values(), ids=UNREADABLE.keys())
async def test_an_unreadable_file_is_a_failed_download(file):
    found = CompanyDirectory(config(), Download(file), Clock())
    with pytest.raises(CompanyDirectoryUnavailable):
        await found.search("alpha")


async def test_an_unreadable_file_does_not_replace_the_older_form():
    found, download, clock = directory(FILE, ttl_seconds=100)
    await found.search("alpha")
    download.file = {}
    clock.now += 500
    body = await found.search("alpha")
    assert [row["cik"] for row in body["matches"]] == ["0000000001"]
    assert body["catalog_fetched_at"] == FETCHED_AT_TEXT


# --- the query never reaches the log -----------------------------------------------------------

QUERY = "Zq7Marker Needle"


async def test_the_query_is_absent_from_the_log_on_every_path(caplog):
    caplog.set_level(logging.DEBUG)
    found, download, clock = directory(FILE, ttl_seconds=100)
    await found.search(QUERY)  # a download and no match
    await found.search("alpha " + QUERY)  # served from memory
    download.error = RuntimeError("sec down")
    clock.now += 500
    await found.search(QUERY)  # failed download, older form
    empty = CompanyDirectory(config(), Download(error=RuntimeError("sec down")), Clock())
    with pytest.raises(CompanyDirectoryUnavailable):
        await empty.search(QUERY)  # failed download, no form
    with pytest.raises(CompanyDirectoryUnavailable):
        await empty.search(QUERY)  # inside the pause
    assert caplog.records, "a failed download is logged for the operator"
    for record in caplog.records:
        assert QUERY not in record.getMessage()
        assert QUERY not in repr(record.args)
        assert QUERY not in repr(record.exc_info)


# --- configuration -----------------------------------------------------------------------------

VALID = {"max_matches": 25, "max_response_bytes": 16384, "ttl_seconds": 86400, "download_wait_seconds": 20}


def test_the_loader_builds_the_config_from_exactly_the_four_keys():
    loaded = CompanyDirectoryConfig.from_mapping(dict(VALID))
    assert (loaded.max_matches, loaded.max_response_bytes, loaded.ttl_seconds,
            loaded.download_wait_seconds) == (25, 16384, 86400, 20)


def test_the_checked_in_file_loads():
    section = json.loads(CHECKED_IN_CONFIG.read_text(encoding="utf-8"))["company_directory"]
    assert section == VALID
    assert CompanyDirectoryConfig.from_mapping(section).max_matches == 25


@pytest.mark.parametrize("key", sorted(VALID))
def test_the_loader_refuses_a_missing_key(key):
    values = dict(VALID)
    del values[key]
    with pytest.raises(ConfigurationError):
        CompanyDirectoryConfig.from_mapping(values)


def test_the_loader_refuses_an_unknown_key():
    with pytest.raises(ConfigurationError):
        CompanyDirectoryConfig.from_mapping({**VALID, "fifth": 1})


@pytest.mark.parametrize("not_a_mapping", [None, [], "x", 5])
def test_the_loader_refuses_a_section_that_is_not_an_object(not_a_mapping):
    with pytest.raises(ConfigurationError):
        CompanyDirectoryConfig.from_mapping(not_a_mapping)


OUT_OF_RANGE = [
    ("max_matches", 0), ("max_matches", -1), ("max_matches", 2.5), ("max_matches", True),
    ("max_matches", "25"), ("max_matches", None),
    ("max_response_bytes", 1023), ("max_response_bytes", 1048577), ("max_response_bytes", 0),
    ("max_response_bytes", 2048.0), ("max_response_bytes", True), ("max_response_bytes", "2048"),
    ("ttl_seconds", 0), ("ttl_seconds", -1), ("ttl_seconds", float("inf")),
    ("ttl_seconds", float("nan")), ("ttl_seconds", True), ("ttl_seconds", "60"),
    ("download_wait_seconds", 0), ("download_wait_seconds", -0.5),
    ("download_wait_seconds", float("inf")), ("download_wait_seconds", float("nan")),
    ("download_wait_seconds", True), ("download_wait_seconds", None),
]


@pytest.mark.parametrize(("key", "value"), OUT_OF_RANGE)
def test_the_loader_refuses_an_out_of_range_value(key, value):
    with pytest.raises(ConfigurationError):
        CompanyDirectoryConfig.from_mapping({**VALID, key: value})


@pytest.mark.parametrize(("key", "value"), [
    ("max_matches", 1), ("max_response_bytes", 1024), ("max_response_bytes", 1048576),
    ("ttl_seconds", 0.5), ("download_wait_seconds", 0.5),
])
def test_the_loader_accepts_the_edges_of_the_ranges(key, value):
    assert getattr(CompanyDirectoryConfig.from_mapping({**VALID, key: value}), key) == value


def test_the_runtime_declares_the_section_the_loader_reads():
    from dataclasses import fields

    from sec_rag.pipeline.runtime import configuration_keys

    assert configuration_keys()["company_directory"] == {f.name for f in fields(CompanyDirectoryConfig)}


# --- the entries that list a whole value ----------------------------------------------------------

LOOKUP_FILE = catalog(member(1, "AAA", "Alpha Corp"), member(2, "BRK-B", "Beta Holdings"),
                      member(2, "BRK-A", "Beta Holdings"), member(3, "ABC", "Gamma & Co"),
                      member(5, "TWN", "Twin Corp"), member(4, "TWM", "TWIN CORP"),
                      member(6, "ALPHA CORP", "Delta Inc"), member(7, "EPS", "Epsilon Old Name"),
                      member(7, "EPS-P", "Epsilon New Name"))


@pytest.mark.parametrize(("value", "cik"), [
    ("AAA", "0000000001"), ("aaa", "0000000001"), ("  Aaa ", "0000000001"),
    ("BRK-B", "0000000002"), ("brk-a", "0000000002"), ("beta holdings", "0000000002"),
    ("Gamma & Co", "0000000003"),
    ("Epsilon Old Name", "0000000007"), ("epsilon new name", "0000000007"),
])
async def test_a_whole_ticker_or_full_name_finds_the_one_entry_that_lists_it(value, cik):
    found, _, _ = directory(LOOKUP_FILE)
    assert [entry["cik"] for entry in await found.listed_as(value)] == [cik]


@pytest.mark.parametrize("value", [
    "A", "AA", "AAAA", "BRK", "BRK B", "BRK.B", "alpha", "beta", "Gamma", "Gamma Co", "Gamma &",
    "AAA ABC", "Beta Holdings BRK-B", "",
])
async def test_a_part_of_a_ticker_or_name_or_a_text_around_one_finds_nothing(value):
    found, _, _ = directory(LOOKUP_FILE)
    assert await found.listed_as(value) == []


async def test_several_entries_that_list_a_value_are_all_given_in_the_order_of_their_ciks():
    found, _, _ = directory(LOOKUP_FILE)

    assert await found.listed_as("twin corp") == [
        {"cik": "0000000004", "name": "TWIN CORP", "tickers": ["TWM"]},
        {"cik": "0000000005", "name": "Twin Corp", "tickers": ["TWN"]}]
    # A value that is one company's name and another's ticker lists both.
    assert [entry["cik"] for entry in await found.listed_as("alpha corp")] == [
        "0000000001", "0000000006"]


async def test_a_lookup_uses_the_list_a_search_downloaded():
    found, download, _ = directory(LOOKUP_FILE)
    await found.search("alpha")
    await found.listed_as("AAA")
    assert download.calls == 1


async def test_a_lookup_without_a_catalog_is_unavailable():
    found = CompanyDirectory(config(), Download(error=RuntimeError("sec down")), Clock())
    with pytest.raises(CompanyDirectoryUnavailable):
        await found.listed_as("AAA")
