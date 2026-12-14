"""Manifest-driven ingestion with durable, accession-scoped recovery.

Dependencies are injected; the SEC adapter is the sole acquisition path.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from string import Formatter
from urllib.parse import urlparse

# Protocol tokens: every point at which the runner invokes its boundary hook.
BOUNDARIES = (
    "raw_written", "downloaded", "parsed_written", "parsed", "embed_batch",
    "embedded_written", "embedded", "upsert_batch", "upserted", "verified", "ready",
)
# Schema field names every manifest row must carry.
MANIFEST_FIELDS = (
    "accession", "cik", "form", "filed_date", "source_url", "index_source",
    "primary_document_url", "report_period", "amendment_relationship",
)
# Stage -> (metric key, adapter attribute) for optional adapter-side telemetry.
ADAPTER_TELEMETRY = {"pending": ("sec", "sec"), "downloaded": ("parser", "parser")}


class RetryableError(Exception):
    """An adapter operation can be replayed safely within the retry budget."""


class UnavailablePrimary(Exception):
    """The accession has no available complete primary document."""


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_config(path: str | Path) -> dict:
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))


def validate_config(config: dict) -> dict:
    if config["schema_version"] != 1:
        raise ValueError("unsupported runner configuration schema")
    if PureWindowsPath(config["root"]).drive.upper() != config["required_drive"].upper():
        raise ValueError("runner archive/checkpoint/temp root must use required drive")
    if not Path(config["root"]).is_absolute():
        raise ValueError("runner root must be absolute")
    for key in ("max_attempts", "upsert_batch_size", "max_accessions", "dimensions"):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if len(config["retry_seconds"]) < config["max_attempts"] or any(
        not isinstance(delay, (float, int)) or not math.isfinite(delay) or delay < 0
        for delay in config["retry_seconds"]
    ):
        raise ValueError("retry schedule must cover the attempt budget")
    if not config["collection"] or not config["index_fingerprint"]:
        raise ValueError("collection and index fingerprint are required")
    template = config["filing_index_url_template"]
    if not isinstance(template, str):
        raise ValueError("filing index URL template must be a string")
    fields = [field for _, field, _, _ in Formatter().parse(template) if field is not None]
    if sorted(fields) != ["accession", "accession_compact", "cik"]:
        raise ValueError("filing index URL template must use the three SEC filing fields exactly once")
    try:
        sample_url = template.format(
            cik="1", accession="0000000000-00-000000", accession_compact="00000000000000000000"
        )
    except (KeyError, ValueError, IndexError) as error:
        raise ValueError("invalid filing index URL template") from error
    parsed_template = urlparse(sample_url)
    if (parsed_template.scheme != "https" or parsed_template.hostname != "www.sec.gov"
            or not parsed_template.path.startswith("/Archives/edgar/data/")):
        raise ValueError("filing index URL template must target SEC Archives")
    if Path(config["readiness_filename"]).name != config["readiness_filename"]:
        raise ValueError("readiness filename must be a filename within the run root")
    batch = config.get("embed_batch_size")
    if batch is not None and (not isinstance(batch, int) or isinstance(batch, bool) or batch <= 0):
        raise ValueError("embed_batch_size must be null or a positive integer")
    counter = config.get("embedding_token_counter")
    if counter is not None and (not isinstance(counter, str) or not counter):
        raise ValueError("embedding_token_counter must be null or a nonempty counter name")
    telemetry = config.get("telemetry")
    if telemetry is not None:
        if telemetry.get("schema_version") != 1:
            raise ValueError("unsupported runner telemetry schema")
        limit = telemetry.get("max_reason_chars")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("telemetry max_reason_chars must be a positive integer")
        if not isinstance(telemetry.get("record_memory"), bool):
            raise ValueError("telemetry record_memory must be a boolean")
    return config


def validate_manifest(manifest, config: dict) -> list:
    """Reject an unusable manifest before any store, model or SEC side effect.

    Returns the rows as a list. ``run`` applies this same check, and operator
    entry points call it first so a refusal never leaves a created collection.
    """
    rows = list(manifest)
    if len(rows) > config["max_accessions"]:
        raise ValueError("manifest exceeds explicitly authorized bounded run size")
    for row in rows:
        for key in MANIFEST_FIELDS:
            if key not in row:
                raise ValueError(f"manifest field missing: {key}")
    if not rows or len({row["accession"] for row in rows}) != len(rows):
        raise ValueError("manifest must be nonempty with unique accessions")
    return rows


def atomic_write(path: Path, data: bytes) -> None:
    """Temp and destination share the data volume directory and atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


@contextmanager
def exclusive_writer(root: Path):
    """OS-owned lock releases on process termination, including hard exits."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "writer.lock").open("a+b") as stream:
        stream.seek(0)
        stream.write(b"\0")
        stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class _Finish:
    """Captured end-of-attempt telemetry; ``metrics`` stays open until written."""

    def __init__(self, run_id, values, metrics):
        self.run_id = run_id
        self.values = values
        self.metrics = metrics

    def __call__(self, db):
        db.execute(
            "UPDATE stage_runs SET end_wall=?,end_monotonic=?,duration_seconds=?,result=?,"
            "error_class=?,error_category=?,cause_class=?,reason=?,metrics=? WHERE id=?",
            (*self.values, canonical(self.metrics).decode(), self.run_id),
        )


class BulkRunner:
    """Single local writer; concurrency never multiplies SEC's shared budget.

    ``parser(raw, manifest_row)`` returns JSON-serializable ``(document, chunks)``.
    Store upserts must be idempotent by ID; verification checks the exact point
    set and content rather than only a successful write acknowledgement.

    Optional ``clock`` (``wall``/``monotonic``/``sleep``), ``memory_probe`` and
    ``session_info`` (JSON stored with each session, e.g. model-load seconds)
    serve deterministic tests and process sampling. With a
    ``telemetry`` config block, every attempt gets a durable ``stage_runs`` row
    (see ``stage_table``); SEC and parser adapters may expose ``drain_telemetry()``.
    """

    def __init__(self, config, *, sec, parser, embedder, store, boundary=None, clock=None,
                 memory_probe=None, session_info=None):
        self.config = validate_config(config)
        self.root = Path(config["root"])
        self.sec = sec
        self.parser = parser
        self.embedder = embedder
        self.store = store
        self.boundary = boundary
        self.telemetry = self.config.get("telemetry")
        self._wall = clock.wall if clock else time.time
        self._mono = clock.monotonic if clock else time.perf_counter
        self._sleep = clock.sleep if clock else time.sleep
        self._memory = memory_probe if self.telemetry and self.telemetry["record_memory"] else None
        self._metrics = None
        self._attempt = None
        self._session = None
        self.session_info = session_info or {}

    def _boundary(self, name, accession):
        if self.boundary is not None:
            self.boundary(name, accession)

    def _connect(self):
        connection = sqlite3.connect(self.root / "checkpoints.sqlite3")
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS run (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS accessions (
                accession TEXT PRIMARY KEY, manifest TEXT NOT NULL,
                stage TEXT NOT NULL, outcome TEXT, reason TEXT,
                artifacts TEXT NOT NULL, attempts TEXT NOT NULL,
                chunk_count INTEGER NOT NULL, updated REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                sequence INTEGER PRIMARY KEY, accession TEXT NOT NULL,
                stage TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL,
                elapsed_seconds REAL NOT NULL, timestamp REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY, pid INTEGER NOT NULL,
                started_wall REAL NOT NULL, started_monotonic REAL NOT NULL,
                ended_wall REAL, ended_monotonic REAL, exit_state TEXT,
                start_state TEXT NOT NULL, info TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS stage_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, accession TEXT NOT NULL,
                stage TEXT NOT NULL, attempt INTEGER NOT NULL, session_id TEXT NOT NULL,
                start_wall REAL NOT NULL, start_monotonic REAL NOT NULL,
                end_wall REAL, end_monotonic REAL, duration_seconds REAL, result TEXT,
                error_class TEXT, error_category TEXT, cause_class TEXT, reason TEXT,
                backoff_seconds REAL, metrics TEXT NOT NULL
            );
        """)
        return connection

    def _save(self, db, row, kind, detail, elapsed=0.0, *, telemetry=None):
        with db:
            db.execute(
                "UPDATE accessions SET stage=?,outcome=?,reason=?,artifacts=?,attempts=?,"
                "chunk_count=?,updated=? WHERE accession=?",
                (row["stage"], row["outcome"], row["reason"],
                 canonical(row["artifacts"]).decode(), canonical(row["attempts"]).decode(),
                 row["chunk_count"], self._wall(), row["accession"]),
            )
            db.execute(
                "INSERT INTO events(accession,stage,kind,detail,elapsed_seconds,timestamp) "
                "VALUES(?,?,?,?,?,?)",
                (row["accession"], row["stage"], kind, detail, elapsed, self._wall()),
            )
            if telemetry is not None:
                telemetry(db)

    # -- telemetry ---------------------------------------------------------

    def _add(self, key, seconds):
        if self._metrics is not None:
            self._metrics[key] = self._metrics.get(key, 0.0) + seconds

    def _set(self, key, value):
        if self._metrics is not None:
            self._metrics[key] = value

    @contextmanager
    def _timed(self, key):
        if self._metrics is None:
            yield
            return
        start = self._mono()
        try:
            yield
        finally:
            self._add(key, self._mono() - start)

    def _sample_memory(self, label):
        if self._memory is not None and self._metrics is not None:
            self._metrics.setdefault("memory", {})[label] = self._memory()

    def _drain(self, stage):
        mapping = ADAPTER_TELEMETRY.get(stage)
        if mapping is None:
            return None, None
        drain = getattr(getattr(self, mapping[1]), "drain_telemetry", None)
        return mapping[0], drain() if drain else None

    def _begin_attempt(self, accession, stage, number):
        """Return the insert callback persisted with the attempt checkpoint."""
        if self.telemetry is None:
            return None
        self._metrics = {}
        self._drain(stage)  # discard anything an interrupted attempt left behind
        self._sample_memory("start")
        self._attempt = {"stage": stage, "start_mono": self._mono(), "work_start": None}
        wall = self._wall()
        attempt = self._attempt
        session = self._session

        def insert(db):
            cursor = db.execute(
                "INSERT INTO stage_runs(accession,stage,attempt,session_id,start_wall,"
                "start_monotonic,metrics) VALUES(?,?,?,?,?,?,?)",
                (accession, stage, number, session, wall, attempt["start_mono"], "{}"),
            )
            attempt["id"] = cursor.lastrowid

        return insert

    def _mark_work_start(self):
        if self._attempt is not None:
            self._attempt["work_start"] = self._mono()
            self._metrics["begin_commit_seconds"] = (
                self._attempt["work_start"] - self._attempt["start_mono"]
            )

    def _finish(self, result, error=None, category=None, reason=None, collect=True):
        """Capture end stamps and adapter/memory telemetry for the open attempt."""
        if self._attempt is None:
            return None
        attempt, metrics = self._attempt, self._metrics
        end_mono, end_wall = self._mono(), self._wall()
        key, drained = self._drain(attempt["stage"]) if collect else (None, None)
        if drained:
            metrics[key] = drained
        self._sample_memory("end")
        if error is not None:
            reason = str(error)
        cause = getattr(error, "__cause__", None)
        values = (
            end_wall, end_mono, end_mono - attempt["work_start"], result,
            type(error).__name__ if error is not None else None, category,
            type(cause).__name__ if cause is not None else None,
            reason[:self.telemetry["max_reason_chars"]] if reason is not None else None,
        )
        self._attempt = self._metrics = None
        return _Finish(attempt["id"], values, metrics)

    def _instant_terminal(self, db, row, stage, number, category, reason):
        """Persist a zero-duration terminal record that has no adapter attempt."""
        if self.telemetry is None:
            return None
        with db:
            self._begin_attempt(row["accession"], stage, number)(db)
        self._mark_work_start()
        return self._finish("terminal", category=category, reason=reason, collect=False)

    def _backoff(self, db, finish, delay):
        start = self._mono()
        self._sleep(delay)
        if finish is not None:
            with db:
                db.execute("UPDATE stage_runs SET backoff_seconds=? WHERE id=?",
                           (self._mono() - start, finish.run_id))

    # -- archive -----------------------------------------------------------

    def _artifact(self, row, name, content):
        directory = self.root / "archive" / digest(row["accession"].encode())
        path = directory / name
        with self._timed("archive_write_seconds"):
            atomic_write(path, content)
        row["artifacts"][name] = {"path": str(path), "sha256": digest(content), "bytes": len(content)}

    def _read(self, row, name):
        record = row["artifacts"][name]
        path = Path(record["path"])
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("artifact escaped configured archive root")
        with self._timed("archive_read_seconds"):
            content = path.read_bytes()
        if digest(content) != record["sha256"]:
            raise ValueError(f"archive hash mismatch: {name}")
        return content

    def _points(self, row):
        return json.loads(self._read(row, "vectors.json"))

    def _upsert(self, points, accession, key):
        """Upsert in configured batches; record per-batch timings under ``key``."""
        size = self.config["upsert_batch_size"]
        batches = []
        for index, offset in enumerate(range(0, len(points), size)):
            part = points[offset:offset + size]
            start = self._mono()
            self.store.upsert(part)
            batches.append({"index": index, "points": len(part), "seconds": self._mono() - start})
            self._boundary("upsert_batch", accession)
        if self._metrics is not None:
            self._metrics[f"{key}_batch_count"] = len(batches)
            self._metrics[f"{key}_seconds"] = sum(batch["seconds"] for batch in batches)
            if key == "upsert":
                self._metrics["upsert_batches"] = batches

    @staticmethod
    def _token_totals(chunks):
        totals = {}
        for chunk in chunks:
            for name, count in chunk.get("token_counts", {}).items():
                entry = totals.setdefault(name, {"sum": 0, "max": 0})
                entry["sum"] += count
                entry["max"] = max(entry["max"], count)
        return totals

    def _advance(self, row):
        stage = row["stage"]
        accession = row["accession"]
        manifest = row["manifest"]
        if stage == "pending":
            url = manifest["primary_document_url"]
            if not url:
                with self._timed("resolve_seconds"):
                    url = self.sec.resolve_primary(manifest)
            if not url:
                raise UnavailablePrimary("no primary document location")
            with self._timed("fetch_seconds"):
                response = self.sec.get(url)
            raw = response.content
            self._set("http_status", response.status_code)
            self._set("bytes_fetched", len(raw))
            if not raw:
                raise UnavailablePrimary("empty primary document")
            if response.sha256 != digest(raw):
                raise ValueError("SEC adapter source hash mismatch")
            self._artifact(row, "primary.raw", raw)
            self._artifact(row, "source.json", canonical({
                "url": response.url, "sha256": digest(raw),
                "retrieved_at": response.retrieved_at, "status_code": response.status_code,
                "manifest": manifest,
            }))
            self._boundary("raw_written", accession)
            row["stage"] = "downloaded"
        elif stage == "downloaded":
            raw = self._read(row, "primary.raw")
            source = json.loads(self._read(row, "source.json"))
            metadata = {**manifest, "source_url": source["url"]}
            with self._timed("parse_seconds"):
                document, chunks = self.parser(raw, metadata)
            if not document["text"].strip() or not chunks:
                raise UnavailablePrimary("no complete primary text/chunks")
            identities = [chunk["chunk_id"] for chunk in chunks]
            if len(set(identities)) != len(identities):
                raise ValueError("duplicate parser chunk identity")
            self._artifact(row, "document.json", canonical(document))
            self._artifact(row, "chunks.json", canonical(chunks))
            row["chunk_count"] = len(chunks)
            if self._metrics is not None:
                self._metrics.update({
                    "input_bytes": len(raw), "text_chars": len(document["text"]),
                    "chunk_count": len(chunks),
                    "chunk_chars": sum(len(chunk["text"]) for chunk in chunks),
                    "tokens": self._token_totals(chunks),
                })
            self._boundary("parsed_written", accession)
            row["stage"] = "parsed"
        elif stage == "parsed":
            chunks = json.loads(self._read(row, "chunks.json"))
            texts = [chunk["text"] for chunk in chunks]
            size = self.config.get("embed_batch_size") or len(texts)
            counter = self.config.get("embedding_token_counter")
            vectors, batches = [], []
            for index, offset in enumerate(range(0, len(texts), size)):
                part_texts = texts[offset:offset + size]
                start = self._mono()
                part = self.embedder.embed_documents(part_texts)
                seconds = self._mono() - start
                if hasattr(part, "tolist"):
                    part = part.tolist()
                if len(part) != len(part_texts):
                    raise ValueError("embedding count mismatch")
                vectors.extend(part)
                if self._metrics is not None:
                    counts = [chunk.get("token_counts", {}).get(counter)
                              for chunk in chunks[offset:offset + size]]
                    batches.append({
                        "index": index, "texts": len(part_texts),
                        "chars": sum(map(len, part_texts)), "seconds": seconds,
                        "tokens": None if counter is None or None in counts else sum(counts),
                    })
                self._boundary("embed_batch", accession)
            if self._metrics is not None:
                self._metrics["embed_batches"] = batches
                self._metrics["embed_batch_count"] = len(batches)
                self._metrics["embed_seconds"] = sum(batch["seconds"] for batch in batches)
            build_start = self._mono()
            if len(vectors) != len(chunks):
                raise ValueError("embedding count mismatch")
            points = []
            for chunk, vector in zip(chunks, vectors, strict=True):
                if len(vector) != self.config["dimensions"] or not all(
                    isinstance(value, (int, float)) and math.isfinite(value) for value in vector
                ):
                    raise ValueError("invalid embedding dimension or nonfinite vector")
                payload = {**manifest, **chunk, "accession": accession, "form_type": manifest["form"],
                           "index_fingerprint": self.config["index_fingerprint"]}
                identity = canonical([self.config["index_fingerprint"], accession, chunk["chunk_id"]])
                points.append({"id": str(uuid.uuid5(uuid.NAMESPACE_URL, identity.decode())),
                               "vector": vector, "payload": payload})
            self._add("point_build_seconds", self._mono() - build_start)
            self._set("points", len(points))
            self._artifact(row, "vectors.json", canonical(points))
            self._boundary("embedded_written", accession)
            row["stage"] = "embedded"
        elif stage == "embedded":
            points = self._points(row)
            self._set("points", len(points))
            self._upsert(points, accession, "upsert")
            row["stage"] = "upserted"
        elif stage == "upserted":
            points = self._points(row)
            start = self._mono()
            verified = self.store.verify(accession, points)
            self._add("verify_seconds", self._mono() - start)
            self._set("verify_passed", bool(verified))
            if not verified:
                self._upsert(points, accession, "reupsert")
                start = self._mono()
                verified = self.store.verify(accession, points)
                self._add("reverify_seconds", self._mono() - start)
                if not verified:
                    raise RetryableError("full accession index verification failed")
            self._boundary("verified", accession)
            row["stage"] = "ready"
            row["outcome"] = "ready"
        else:
            raise ValueError(f"unknown checkpoint stage: {stage}")

    # -- run ---------------------------------------------------------------

    def _start_session(self, db):
        if self.telemetry is None:
            return
        start_state = {
            record["accession"]: {"stage": record["stage"], "outcome": record["outcome"]}
            for record in db.execute("SELECT accession,stage,outcome FROM accessions")
        }
        self._session = uuid.uuid4().hex
        with db:
            db.execute(
                "INSERT INTO sessions(session_id,pid,started_wall,started_monotonic,start_state,"
                "info) VALUES(?,?,?,?,?,?)",
                (self._session, os.getpid(), self._wall(), self._mono(),
                 canonical(start_state).decode(), canonical(self.session_info).decode()),
            )

    def _end_session(self, db, state):
        if self._session is None:
            return
        try:
            with db:
                db.execute(
                    "UPDATE sessions SET ended_wall=?,ended_monotonic=?,exit_state=? "
                    "WHERE session_id=?", (self._wall(), self._mono(), state, self._session),
                )
        except sqlite3.Error:
            pass

    def run(self, manifest):
        rows = validate_manifest(manifest, self.config)
        identities = [row["accession"] for row in rows]
        identity = digest(canonical({"manifest": sorted(rows, key=lambda row: row["accession"]),
                                     "config": self.config}))
        with exclusive_writer(self.root):
            db = self._connect()
            try:
                existing = db.execute("SELECT value FROM run WHERE key='identity'").fetchone()
                if existing and existing["value"] != identity:
                    raise ValueError("manifest/config/fingerprint differs from checkpoint identity")
                with db:
                    db.execute("INSERT OR IGNORE INTO run VALUES('identity',?)", (identity,))
                    for item in rows:
                        db.execute("INSERT OR IGNORE INTO accessions VALUES(?,?,?,?,?,?,?,?,?)",
                                   (item["accession"], canonical(item).decode(), "pending", None,
                                    None, "{}", "{}", 0, self._wall()))
                self._start_session(db)
                try:
                    self._process(db, identities)
                except BaseException:
                    self._end_session(db, "aborted")
                    raise
                self._end_session(db, "completed")
            finally:
                db.close()
        return self.status()

    def _process(self, db, identities):
        # Invalidate any previous marker before writes or re-verification.
        # A process exit keeps this explicitly unresolved marker durable.
        atomic_write(self.root / self.config["readiness_filename"], canonical({
            "schema_version": 1, "collection_name": self.config["collection"],
            "index_fingerprint": self.config["index_fingerprint"],
            "ready_accessions": {}, "point_count": 0,
            "unresolved_accessions": sorted(identities),
            "failed_accessions": [], "unavailable_accessions": [],
        }))
        for record in db.execute("SELECT * FROM accessions ORDER BY accession").fetchall():
            row = dict(record)
            for key in ("manifest", "artifacts", "attempts"):
                row[key] = json.loads(row[key])
            if row["outcome"] in ("failed", "unavailable"):
                continue
            try:
                for name in row["artifacts"]:
                    self._read(row, name)
            except (OSError, ValueError) as error:
                finish = self._instant_terminal(
                    db, row, row["stage"], row["attempts"].get(row["stage"], 0),
                    "archive_integrity", str(error),
                )
                # Points of earlier stages may already be live: remove them too.
                self._fail_accession(row, db, str(error), finish=finish)
                continue
            if row["outcome"] == "ready":
                row.update(stage="upserted", outcome=None)
                # Recheck live storage on an explicit resume. A previous
                # readiness marker cannot prove current service state.
                row["attempts"]["upserted"] = 0
                self._save(db, row, "reverify", "explicit resume")
            while row["outcome"] is None:
                stage = row["stage"]
                attempts = row["attempts"].get(stage, 0)
                if attempts >= self.config["max_attempts"]:
                    reason = f"attempt budget exhausted: {stage}"
                    finish = self._instant_terminal(
                        db, row, stage, attempts, "attempt_budget_exhausted", reason
                    )
                    self._fail_accession(row, db, reason, finish=finish)
                    break
                row["attempts"][stage] = attempts + 1
                begin = self._begin_attempt(row["accession"], stage, attempts + 1)
                self._save(db, row, "attempt", str(attempts + 1), telemetry=begin)
                self._mark_work_start()
                start = self._mono()
                try:
                    self._advance(row)
                except UnavailablePrimary as error:
                    finish = self._finish("terminal", error, "unavailable")
                    row.update(outcome="unavailable", reason=str(error))
                    self._save(db, row, "terminal", str(error), self._mono() - start,
                               telemetry=finish)
                except RetryableError as error:
                    finish = self._finish("retry", error, "retryable")
                    self._save(db, row, "retry", str(error), self._mono() - start,
                               telemetry=finish)
                    self._backoff(db, finish, self.config["retry_seconds"][attempts])
                except Exception as error:
                    finish = self._finish("terminal", error, "permanent")
                    self._fail_accession(
                        row, db, f"{type(error).__name__}: {error}", finish=finish
                    )
                else:
                    finish = self._finish("ok")
                    self._save(db, row, "checkpoint", "", self._mono() - start, telemetry=finish)
                    self._boundary(row["stage"], row["accession"])
        self._publish_readiness(db)

    def _fail_accession(self, row, db, reason, finish=None):
        """Remove any partial live points before publishing a terminal failure."""
        cleanup_start = self._mono()
        complete = True
        try:
            if not self.store.delete_accession(row["accession"]):
                raise RuntimeError("store still contains points for failed accession")
        except Exception as cleanup_error:
            complete = False
            reason = f"{reason}; partial-index cleanup failed: {type(cleanup_error).__name__}: {cleanup_error}"
        if finish is not None:
            finish.metrics["cleanup_seconds"] = self._mono() - cleanup_start
            finish.metrics["cleanup_complete"] = complete
        row.update(outcome="failed", reason=reason)
        self._save(db, row, "terminal", reason, telemetry=finish)

    def _publish_readiness(self, db):
        ready = {}
        failed = []
        unavailable = []
        unresolved = []
        for record in db.execute("SELECT * FROM accessions ORDER BY accession"):
            row = dict(record)
            if row["outcome"] == "ready":
                row["artifacts"] = json.loads(row["artifacts"])
                ready[row["accession"]] = [point["payload"]["chunk_id"] for point in self._points(row)]
            elif row["outcome"] == "failed":
                failed.append(row["accession"])
            elif row["outcome"] == "unavailable":
                unavailable.append(row["accession"])
            else:
                unresolved.append(row["accession"])
        atomic_write(self.root / self.config["readiness_filename"], canonical({
            "schema_version": 1, "collection_name": self.config["collection"],
            "index_fingerprint": self.config["index_fingerprint"],
            "ready_accessions": ready, "point_count": sum(map(len, ready.values())),
            "unresolved_accessions": unresolved, "failed_accessions": failed,
            "unavailable_accessions": unavailable,
        }))

    def _open_readonly(self):
        db = sqlite3.connect((self.root / "checkpoints.sqlite3").as_uri() + "?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _tables(db):
        return {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def status(self):
        """Read-only status never creates a missing database or loads a model."""
        db = self._open_readonly()
        try:
            rows = [dict(row) for row in db.execute(
                "SELECT accession,stage,outcome,reason,chunk_count,attempts FROM accessions ORDER BY accession"
            )]
            for row in rows:
                row["attempts"] = json.loads(row["attempts"])
            outcomes = {name: sum(row["outcome"] == name for row in rows)
                        for name in ("ready", "failed", "unavailable")}
            unresolved = sum(row["outcome"] is None for row in rows)
            telemetry = {"enabled": self.telemetry is not None, "stage_runs": 0,
                         "unfinished_attempts": 0}
            if "stage_runs" in self._tables(db):
                telemetry["stage_runs"], telemetry["unfinished_attempts"] = tuple(db.execute(
                    "SELECT COUNT(*),COALESCE(SUM(end_monotonic IS NULL),0) FROM stage_runs"
                ).fetchone())
            return {"schema_version": 1, "complete": bool(rows) and unresolved == 0,
                    "all_indexed": bool(rows) and outcomes["ready"] == len(rows),
                    "total": len(rows), "unresolved": unresolved, "outcomes": outcomes,
                    "collection": self.config["collection"],
                    "index_fingerprint": self.config["index_fingerprint"], "accessions": rows,
                    "telemetry": telemetry,
                    "timings": [dict(row) for row in db.execute(
                        "SELECT stage,kind,COUNT(*) AS operations,SUM(elapsed_seconds) AS seconds "
                        "FROM events GROUP BY stage,kind ORDER BY stage,kind"
                    )]}
        finally:
            db.close()

    def stage_table(self):
        """Raw per-accession, per-stage attempt table for external aggregation.

        Rows are chronological. ``result`` is ok/retry/terminal, or ``interrupted``
        when an attempt never finished (process stopped inside it). Monotonic
        stamps are comparable only within one ``session_id`` of one boot.
        """
        db = self._open_readonly()
        try:
            tables = self._tables(db)
            runs = sessions = []
            if "stage_runs" in tables:
                runs = [dict(row) for row in db.execute("SELECT * FROM stage_runs ORDER BY id")]
                sessions = [dict(row) for row in db.execute(
                    "SELECT * FROM sessions ORDER BY started_wall,rowid")]
            for run in runs:
                run["metrics"] = json.loads(run["metrics"])
                run["result"] = run["result"] or "interrupted"
                del run["id"]
            for session in sessions:
                session["start_state"] = json.loads(session["start_state"])
                session["info"] = json.loads(session["info"])
            accessions = []
            for row in db.execute("SELECT * FROM accessions ORDER BY accession"):
                artifacts = json.loads(row["artifacts"])
                accessions.append({
                    "accession": row["accession"], "stage": row["stage"],
                    "outcome": row["outcome"], "reason": row["reason"],
                    "chunk_count": row["chunk_count"], "attempts": json.loads(row["attempts"]),
                    "artifact_bytes": {name: item["bytes"] for name, item in artifacts.items()},
                })
            return {"schema_version": 1, "kind": "bulk_runner_stage_table",
                    "telemetry_enabled": self.telemetry is not None,
                    "collection": self.config["collection"],
                    "index_fingerprint": self.config["index_fingerprint"],
                    "sessions": sessions, "rows": runs, "accessions": accessions}
        finally:
            db.close()

    def report(self, destination, table_destination=None):
        path = Path(destination)
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("reports must remain within configured data root")
        table_path = Path(table_destination) if table_destination is not None else None
        if table_path is not None and not table_path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("reports must remain within configured data root")
        report = self.status()
        atomic_write(path, canonical(report))
        if table_path is not None:
            atomic_write(table_path, canonical(self.stage_table()))
        return report
