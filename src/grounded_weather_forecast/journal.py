"""Versioned SQLite journals for a single station and one owning application."""

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal, Self
from uuid import uuid4

from filelock import FileLock

type Owner = Literal["runtime", "lab"]
SCHEMA = 1
_BUSY_TIMEOUT = 2.0
_SCHEMA = """
BEGIN EXCLUSIVE;
CREATE TABLE identity(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    owner TEXT NOT NULL CHECK(owner IN ('runtime','lab')),
    station TEXT NOT NULL CHECK(length(station)>0),
    database_id TEXT NOT NULL UNIQUE,
    generation INTEGER NOT NULL CHECK(generation>0)
) STRICT;
CREATE TABLE migrations(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL) STRICT;
CREATE TABLE facts(
    seq INTEGER PRIMARY KEY,
    token TEXT NOT NULL UNIQUE CHECK(length(token)>0),
    stream TEXT NOT NULL CHECK(length(stream)>0),
    kind TEXT NOT NULL CHECK(length(kind)>0),
    body BLOB NOT NULL,
    digest TEXT NOT NULL,
    lineage TEXT NOT NULL,
    observed TEXT NOT NULL,
    generation INTEGER NOT NULL CHECK(generation>0)
) STRICT;
CREATE INDEX by_stream ON facts(stream,seq);
CREATE TABLE heads(stream TEXT PRIMARY KEY,seq INTEGER UNIQUE NOT NULL REFERENCES facts(seq)) STRICT;
CREATE TRIGGER immutable_update BEFORE UPDATE ON facts BEGIN SELECT RAISE(ABORT, 'immutable fact'); END;
CREATE TRIGGER immutable_delete BEFORE DELETE ON facts BEGIN SELECT RAISE(ABORT, 'immutable fact'); END;
PRAGMA user_version=1;
"""


class JournalError(ValueError):
    """A store does not match the expected contract."""


class ConflictError(JournalError):
    """A stale writer or conflicting retry must reconcile before proceeding."""


class BusyError(ConflictError):
    """Transient SQLite contention may retry without changing the request."""


def utc(value: datetime) -> str:
    if value.utcoffset() is None:
        raise JournalError("expected an aware instant")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def encode(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Fact:
    token: str
    stream: str
    kind: str
    body: bytes

    @classmethod
    def json(cls, token: str, stream: str, kind: str, data: object) -> Self:
        return cls(token, stream, kind, encode(data))


@dataclass(frozen=True)
class Event:
    seq: int
    fact: Fact
    observed: datetime
    generation: int
    lineage: str

    def data(self) -> dict[str, Any]:
        value = json.loads(self.fact.body)
        if not isinstance(value, dict):
            raise JournalError("expected an object")
        return value


def _event(row: sqlite3.Row) -> Event:
    if digest(row["body"]) != row["digest"]:
        raise JournalError("changed journal payload")
    fact = Fact(row["token"], row["stream"], row["kind"], row["body"])
    return Event(
        row["seq"],
        fact,
        datetime.fromisoformat(row["observed"]),
        row["generation"],
        row["lineage"],
    )


def _sync_directory(directory: Path) -> None:
    if os.name != "posix":
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _lineage(
    previous: str,
    fact: Fact,
    at: datetime,
    generation: int,
    *,
    body_digest: str | None = None,
) -> str:
    """Identify the exact prefix, including metadata, across restored copies."""
    return digest(
        encode(
            [
                previous,
                fact.token,
                fact.stream,
                fact.kind,
                body_digest if body_digest is not None else digest(fact.body),
                utc(at),
                generation,
            ]
        )
    )


def _append(db: sqlite3.Connection, fact: Fact, at: datetime, generation: int) -> Event:
    old = db.execute("SELECT * FROM facts WHERE token=?", (fact.token,)).fetchone()
    if old is not None:
        event = _event(old)
        if event.fact != fact:
            raise ConflictError(f"conflicting retry of {fact.token}")
        return event
    last = db.execute("SELECT lineage FROM facts ORDER BY seq DESC LIMIT 1").fetchone()
    body_digest = digest(fact.body)
    lineage = _lineage(
        last[0] if last else "", fact, at, generation, body_digest=body_digest
    )
    position = db.execute(
        "INSERT INTO facts(token,stream,kind,body,digest,lineage,observed,generation) VALUES(?,?,?,?,?,?,?,?) RETURNING seq",
        (
            fact.token,
            fact.stream,
            fact.kind,
            fact.body,
            body_digest,
            lineage,
            utc(at),
            generation,
        ),
    ).fetchone()[0]
    db.execute(
        "INSERT INTO heads VALUES(?,?) ON CONFLICT(stream) DO UPDATE SET seq=excluded.seq",
        (fact.stream, position),
    )
    return Event(position, fact, at.astimezone(UTC), generation, lineage)


def _guarded_retry(
    db: sqlite3.Connection, facts: Sequence[Fact], expected: dict[str, int]
) -> tuple[Event, ...] | None:
    """Only replay a fully committed contiguous batch. Never extend a partial retry."""
    if not expected or not facts:
        return None
    if len({fact.token for fact in facts}) != len(facts):
        raise ConflictError("duplicate token in guarded batch")
    existing = tuple(
        _event(row)
        for fact in facts
        if (
            row := db.execute(
                "SELECT * FROM facts WHERE token=?", (fact.token,)
            ).fetchone()
        )
        is not None
    )
    if not existing:
        return None
    if (
        tuple(event.fact for event in existing) != tuple(facts)
        or [event.seq for event in existing]
        != list(range(existing[0].seq, existing[0].seq + len(existing)))
        or len({event.generation for event in existing}) != 1
    ):
        raise ConflictError("partial or conflicting guarded retry")
    return existing


@dataclass(frozen=True)
class Journal:
    path: Path
    owner: Owner
    station: str
    database_id: str
    generation: int

    def binding(self, purpose: str) -> dict[str, str | int]:
        """Export an explicitly opened identity, never auto-discover a replacement."""
        return {
            "path": str(self.path),
            "station": self.station,
            "database_id": self.database_id,
            "generation": self.generation,
            "purpose": purpose,
        }

    @classmethod
    def bound(cls, path: Path, owner: Owner, purpose: str) -> Self:
        if path.is_symlink():
            raise JournalError("redirected database binding")
        try:
            fields = json.loads(path.read_bytes())
        except (OSError, ValueError) as exc:
            raise JournalError("invalid database binding") from exc
        if not isinstance(fields, dict):
            raise JournalError("invalid database binding")
        raw_path = fields.get("path")
        station = fields.get("station")
        database_id = fields.get("database_id")
        generation = fields.get("generation")
        if (
            not isinstance(raw_path, str)
            or not isinstance(station, str)
            or not station.strip()
            or not isinstance(database_id, str)
            or not database_id
            or fields.get("purpose") != purpose
            or type(generation) is not int
            or generation < 1
        ):
            raise JournalError("invalid database binding")
        database = Path(raw_path)
        if not database.is_absolute() or database.resolve() != database:
            raise JournalError("invalid database binding")
        store = cls(database, owner, station, database_id, generation)
        store.position()
        return store

    @classmethod
    def create(cls, path: Path, owner: Owner, station: str) -> Self:
        """Explicit bootstrap only. An interrupted initialization stays unavailable."""
        if owner not in ("runtime", "lab") or not station.strip():
            raise JournalError("invalid journal owner or station")
        path = path.absolute()
        if path.resolve() != path:
            raise JournalError("redirected journal destination")
        path.touch(mode=0o600, exist_ok=False)
        store = cls(path, owner, station, uuid4().hex, 1)
        try:
            with (
                closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db,
                db,
            ):
                db.executescript(_SCHEMA)
                db.execute(
                    "INSERT INTO identity VALUES(1,?,?,?,1)",
                    (owner, station, store.database_id),
                )
                db.execute(
                    "INSERT INTO migrations VALUES(?,?)",
                    (SCHEMA, utc(datetime.now(UTC))),
                )
        except (Exception,):  # noqa: B013 -- project style requires tuple clauses
            path.unlink(missing_ok=True)
            raise
        _sync_directory(path.parent)
        return store

    def require(self, owner: Owner) -> None:
        if self.owner != owner:
            raise JournalError(f"expected {owner} store")

    @contextmanager
    def connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """Retry only the initial read open when SQLite needs crash recovery."""
        try:
            with ExitStack() as stack:
                try:
                    db = stack.enter_context(self._transaction(write=write))
                except (sqlite3.OperationalError,) as error:  # noqa: B013
                    if (
                        write
                        or getattr(error, "sqlite_errorcode", None)
                        != sqlite3.SQLITE_READONLY_ROLLBACK
                    ):
                        raise
                    # SQLite must undo a hot journal before the identity can be
                    # read. Validate the recovered store and reopen read-only.
                    with self._transaction(write=True):
                        pass
                    db = stack.enter_context(self._transaction(write=False))
                yield db
        except (sqlite3.OperationalError,) as error:  # noqa: B013
            if getattr(error, "sqlite_errorcode", 0) & 0xFF in (
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            ):
                raise BusyError("journal busy, retry the transaction") from error
            raise

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        if self.path.resolve() != self.path or not self.path.is_file():
            raise JournalError("missing or redirected store")
        uri = self.path.absolute().as_uri() + ("?mode=rw" if write else "?mode=ro")
        with closing(sqlite3.connect(uri, uri=True, timeout=_BUSY_TIMEOUT)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA:
                raise JournalError("unsupported journal schema")
            if [
                row[0]
                for row in db.execute("SELECT version FROM migrations ORDER BY version")
            ] != list(range(1, SCHEMA + 1)):
                raise JournalError("incomplete schema migration")
            row = db.execute(
                "SELECT owner,station,database_id,generation FROM identity WHERE singleton=1"
            ).fetchone()
            if row is None or tuple(row) != (
                self.owner,
                self.station,
                self.database_id,
                self.generation,
            ):
                raise ConflictError("wrong store or stale generation")
            yield db

    def lock(self) -> FileLock:
        lock_path = Path(str(self.path) + ".writer.lock")
        if lock_path.is_symlink():
            raise JournalError("redirected lock path")
        return FileLock(str(lock_path), timeout=3)

    def advance(self) -> Self:
        """Fence existing bindings while holding the same lock as external effects."""
        with self.lock(), self.connection(write=True) as db:
            db.execute("UPDATE identity SET generation=generation+1")
        return replace(self, generation=self.generation + 1)

    def commit(
        self,
        facts: Sequence[Fact],
        *,
        expected: dict[str, int] | None = None,
        at: datetime | None = None,
    ) -> tuple[Event, ...]:
        """Fence new writes by expected heads, and replay an exact token retry.

        A guarded request must consist entirely of new facts or entirely of
        previously committed identical facts. The latter is a read of those
        original events, even if another commit has advanced the heads.
        """
        if at is not None:
            utc(at)
        with self.connection(write=True) as db:
            if retry := _guarded_retry(db, facts, expected or {}):
                return retry
            for stream, seq in (expected or {}).items():
                row = db.execute(
                    "SELECT seq FROM heads WHERE stream=?", (stream,)
                ).fetchone()
                if seq != (0 if row is None else row[0]):
                    raise ConflictError(f"stale head for {stream}")
            now = at or datetime.now(UTC)
            return tuple(_append(db, fact, now, self.generation) for fact in facts)

    def get(self, token: str) -> Event | None:
        with self.connection() as db:
            row = db.execute("SELECT * FROM facts WHERE token=?", (token,)).fetchone()
            return _event(row) if row is not None else None

    def head(self, stream: str) -> Event | None:
        with self.connection() as db:
            row = db.execute(
                "SELECT facts.* FROM facts JOIN heads USING(seq,stream) WHERE stream=?",
                (stream,),
            ).fetchone()
            return _event(row) if row is not None else None

    def events(
        self,
        *,
        after: int = 0,
        through: int | None = None,
        stream: str | None = None,
        limit: int = 1024,
    ) -> tuple[Event, ...]:
        if limit < 1 or after < 0 or (through is not None and through > 2**63 - 1):
            raise JournalError("invalid snapshot bounds")
        upper = through if through is not None else 2**63 - 1
        with self.connection() as db:
            if stream is None:
                rows = db.execute(
                    "SELECT * FROM facts WHERE seq>? AND seq<=? ORDER BY seq LIMIT ?",
                    (after, upper, limit),
                )
            else:
                rows = db.execute(
                    "SELECT * FROM facts WHERE stream=? AND seq>? AND seq<=? ORDER BY seq LIMIT ?",
                    (stream, after, upper, limit),
                )
            return tuple(_event(row) for row in rows)

    def at(self, seq: int) -> Event:
        if type(seq) is not int or seq < 1 or seq > 2**63 - 1:
            raise JournalError("unknown journal position")
        rows = self.events(after=seq - 1, through=seq)
        if not rows:
            raise JournalError("unknown journal position")
        return rows[0]

    def heads(self, streams: Sequence[str]) -> dict[str, int]:
        """Read all optimistic concurrency guards at a single snapshot."""
        return self.snapshot_heads(streams)[1]

    def snapshot_heads(self, streams: Sequence[str]) -> tuple[int, dict[str, int]]:
        """Read journal position and stream heads from one SQLite snapshot."""
        with self.connection() as db:
            position = int(
                db.execute("SELECT coalesce(max(seq),0) FROM facts").fetchone()[0]
            )
            heads = {
                stream: db.execute(
                    "SELECT coalesce(max(seq),0) FROM heads WHERE stream=?", (stream,)
                ).fetchone()[0]
                for stream in streams
            }
            return position, heads

    def position(self) -> int:
        with self.connection() as db:
            return int(
                db.execute("SELECT coalesce(max(seq),0) FROM facts").fetchone()[0]
            )

    def scan(
        self, *, through: int | None = None, stream: str | None = None
    ) -> Iterator[Event]:
        end = self.position() if through is None else through
        cursor = 0
        while batch := self.events(after=cursor, through=end, stream=stream, limit=128):
            yield from batch
            cursor = batch[-1].seq

    def verify_status(self) -> tuple[int, str]:
        """Verify integrity, monotonic generations, lineage, and heads in one snapshot."""
        with self.connection() as db:
            if [r[0] for r in db.execute("PRAGMA integrity_check")] != [
                "ok"
            ] or db.execute("PRAGMA foreign_key_check").fetchone():
                raise JournalError("failed integrity check")
            heads: dict[str, int] = {}
            position = 0
            last_generation = 1
            previous = ""
            for row in db.execute("SELECT * FROM facts ORDER BY seq"):
                event = _event(row)
                if (
                    event.seq != position + 1
                    or event.generation < last_generation
                    or event.generation > self.generation
                ):
                    raise JournalError("invalid journal sequence")
                if event.lineage != _lineage(
                    previous,
                    event.fact,
                    event.observed,
                    event.generation,
                    body_digest=row["digest"],
                ):
                    raise JournalError("divergent journal history")
                previous = event.lineage
                last_generation = event.generation
                heads[event.fact.stream] = position = event.seq
            if heads != dict(db.execute("SELECT stream,seq FROM heads")):
                raise JournalError("invalid journal heads")
            return position, previous

    def verify(self) -> int:
        return self.verify_status()[0]

    def backup(self, destination: Path) -> Self:
        destination = destination.absolute()
        if destination.resolve() != destination:
            raise JournalError("redirected backup destination")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        stage: Path | None = None
        try:
            with NamedTemporaryFile(
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                stage = Path(tmp.name)
            stage.chmod(0o600)
            with self.connection() as db, closing(sqlite3.connect(stage)) as target:
                position = db.execute(
                    "SELECT coalesce(max(seq),0) FROM facts"
                ).fetchone()[0]
                db.backup(target)
            with stage.open("rb") as handle:
                os.fsync(handle.fileno())
            os.link(stage, destination)
            _sync_directory(destination.parent)
        finally:
            if stage is not None:
                stage.unlink(missing_ok=True)
        copy = replace(self, path=destination)
        if copy.verify() != position:
            raise JournalError("incomplete backup")
        return copy
