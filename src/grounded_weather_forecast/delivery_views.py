"""Project confirmed observations independently of attempts and public receipts."""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import polars as pl

from grounded_weather_forecast.evaluation import serving_identity
from grounded_weather_forecast.journal import (
    Event,
    Fact,
    Journal,
    JournalError,
    digest,
    utc,
)
from grounded_weather_forecast.reports.verification import scored_history
from grounded_weather_forecast.serve.history import (
    HISTORY_SCHEMA,
    _same_rows,
    collapse_repeated_rows,
    forecast_to_rows,
    validate_forecast_values,
)
from grounded_weather_forecast.serve.publications import validate_publisher_receipt
from grounded_weather_forecast.serve.schema import Forecast
from grounded_weather_forecast.shadow_artifacts import required_string

_LOG = logging.getLogger(__name__)


def binding(path: Path, purpose: str) -> Journal:
    return Journal.bound(path, "runtime", purpose)


def delivery(token: str, raw: bytes, build: str, *, shadow: bool = False) -> Fact:
    doc = Forecast.from_json(raw.decode())
    validate_forecast_values(doc)
    issue = utc(datetime.fromisoformat(doc.issued_at))
    return Fact.json(
        token,
        "shadow" if shadow else "local",
        "emitted",
        {
            "issue": issue,
            "document": raw.decode(),
            "build": build,
            "sha256": digest(raw),
        },
    )


def observe(path: Path | None, candidate: Forecast, target: Path, action: str) -> None:
    """Best effort only, after the original writer has returned."""
    if path is None:
        return
    try:
        store = binding(path, "shadow")
        if any(store.heads(["local", "activations", "calibration"]).values()):
            raise JournalError("shadow capture requires a dedicated shadow journal")
        token = uuid4().hex
        raw = target.read_bytes()
        if action == "held_last_good":
            record = Fact.json(
                token,
                "shadow",
                "held",
                {"candidate": candidate.to_json(), "visible": digest(raw)},
            )
        elif raw == candidate.to_json().encode():
            record = delivery(token, raw, serving_identity(), shadow=True)
        else:
            record = Fact.json(
                token,
                "shadow",
                "unconfirmed",
                {"candidate": candidate.to_json(), "visible": digest(raw)},
            )
        store.commit([record])
    except (Exception,) as exc:  # noqa: B013 -- a shadow cannot fail the authoritative publisher
        _LOG.warning("Shadow capture failed for %s: %s", target, exc)


def confirm_public(
    store: Journal,
    remote: str,
    branch: str,
    receipt: dict[str, Any],
    *,
    source: bytes | None = None,
) -> int:
    """Use the existing exact-push validator without writing the actual public archive."""
    store.require("runtime")
    validate_publisher_receipt(remote, branch, receipt)
    if source is not None and (
        digest(source) != receipt["source_sha256"]
        or utc(datetime.fromisoformat(Forecast.from_json(source.decode()).issued_at))
        != utc(datetime.fromisoformat(receipt["issued_at"]))
    ):
        raise JournalError("receipt does not bind to this local output")
    token = "receipt/" + digest(
        json.dumps([remote, branch, receipt["commit"]]).encode()
    )
    return store.commit([Fact.json(token, "public", "receipt", receipt)])[0].seq


@dataclass(frozen=True)
class Revision:
    number: int
    build: str
    sha256: str
    document: bytes
    first_event: int


@dataclass(frozen=True)
class Views:
    through: int
    documents: dict[str, bytes]
    local: pl.DataFrame
    station: pl.DataFrame
    public: dict[str, bytes]
    protected: frozenset[str]

    revisions: dict[str, tuple[Revision, ...]]
    byte_versions: dict[str, tuple[bytes, ...]]
    credited: dict[str, Revision]
    pending: tuple[Event, ...]
    shadow: bool
    history: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=HISTORY_SCHEMA)
    )

    def replay(self, issue: datetime, *, revision: int | None = None) -> bytes:
        """Replay an exact byte version, including metadata-only reissues."""
        key = utc(issue)
        if key not in self.documents:
            raise JournalError("unknown issue")
        if revision is None:
            return self.documents[key]
        if type(revision) is not int or not 1 <= revision <= len(
            self.byte_versions[key]
        ):
            raise JournalError("unknown revision")
        return self.byte_versions[key][revision - 1]

    def attribution(self, issue: datetime) -> Revision:
        """Return the scoring revision that first recorded the current rows."""
        key = utc(issue)
        if key not in self.credited:
            raise JournalError("unknown issue")
        return self.credited[key]

    def verify(
        self,
        view: Literal["local", "station"],
        truth_hourly: pl.DataFrame,
        truth_minute: pl.DataFrame | None = None,
        truth_daily: pl.DataFrame | None = None,
        *,
        timezone: str | None = None,
    ) -> pl.DataFrame:
        if self.shadow or view not in ("local", "station"):
            raise JournalError("expected an authoritative local or station view")
        history = self.station if view == "station" else self.local
        return scored_history(
            Path("detached"),
            truth_hourly,
            truth_minute,
            truth_daily,
            timezone=timezone,
            history=history,
        )

    def differences(
        self, local: pl.DataFrame, station: pl.DataFrame, public: dict[str, bytes]
    ) -> tuple[str, ...]:
        return tuple(
            name
            for name, match in (
                ("local", _same_history(self.local, local)),
                ("station", _same_history(self.station, station)),
                ("public", _same_public(self.public, public)),
            )
            if not match
        )


def _same_history(left: pl.DataFrame, right: pl.DataFrame) -> bool:
    """Ignore grouping order, preserving types, recording metadata and multiplicity."""
    return (
        left.schema == right.schema
        and left.height == right.height
        and (
            left.equals(right)
            or left.sort(left.columns).equals(right.sort(right.columns))
        )
    )


def _same_public(expected: dict[str, bytes], received: dict[str, bytes]) -> bool:
    try:
        canonical = {
            utc(datetime.fromisoformat(key)): raw for key, raw in received.items()
        }
    except (ValueError, TypeError, OverflowError):
        return False
    return len(canonical) == len(received) and expected == canonical


def _join(frames: list[pl.DataFrame]) -> pl.DataFrame:
    return pl.concat(frames) if frames else pl.DataFrame(schema=HISTORY_SCHEMA)


def _public(
    store: Journal,
    end: int,
    protected: set[str],
    *,
    destination: tuple[str, str] | None,
    as_of: datetime | None,
    local_only: bool,
) -> dict[str, bytes]:
    """Protect every validated reference, scoring the first eligible push per issue."""
    public: dict[str, bytes] = {}
    order: dict[str, tuple[str, str]] = {}
    destinations = set()
    cutoff = utc(as_of) if as_of is not None else None
    for event in store.scan(through=end, stream="public"):
        try:
            receipt = event.data()
            scope = (
                required_string(receipt.get("remote"), "public remote"),
                required_string(receipt.get("branch"), "public branch"),
            )
            publication = validate_publisher_receipt(*scope, receipt)
        except (ValueError,) as exc:  # noqa: B013 -- try the next valid publication
            _LOG.warning("Rejected public receipt at position %s: %s", event.seq, exc)
            continue
        protected.update(publication.document["release_ids"])
        if local_only or (destination is not None and scope != destination):
            continue
        published = utc(publication.published_at)
        if cutoff is not None and published > cutoff:
            continue
        destinations.add(scope)
        if len(destinations) > 1:
            raise JournalError("select one public destination")
        issue = utc(publication.issued_at)
        key = (published, publication.commit)
        if issue not in order or key < order[issue]:
            order[issue] = key
            public[issue] = publication.payload
    return public


def views(
    store: Journal,
    *,
    through: int | None = None,
    shadow: bool = False,
    destination: tuple[str, str] | None = None,
    as_of: datetime | None = None,
    local_only: bool = False,
) -> Views:
    store.require("runtime")
    last = store.position()
    end = last if through is None else through
    if not 0 <= end <= last:
        raise JournalError("snapshot outside the journal")
    documents: dict[str, bytes] = {}
    history: dict[str, pl.DataFrame] = {}
    active: dict[str, pl.DataFrame] = {}
    revisions: dict[str, list[Revision]] = {}
    versions: dict[str, list[bytes]] = {}
    recorded: dict[str, Revision] = {}
    credited: dict[str, Revision] = {}
    excluded: set[str] = set()
    protected: set[str] = set()
    for event in store.scan(through=end, stream="shadow" if shadow else "local"):
        if event.fact.kind != "emitted":
            continue
        record = event.data()
        issue = record["issue"]
        sha = record["sha256"]
        raw = record["document"].encode()
        if digest(raw) != sha:
            raise JournalError("invalid emission digest")
        doc = Forecast.from_json(raw.decode())
        if utc(datetime.fromisoformat(doc.issued_at)) != issue:
            raise JournalError("inconsistent emission issue time")
        protected.update(doc.release_ids)
        rows = forecast_to_rows(doc, serving_build=record["build"])
        if rows.is_empty():
            if sha not in recorded:
                versions.setdefault(issue, []).append(raw)
            documents[issue] = raw
            continue
        if doc.observation_source is not None:
            excluded.add(issue)
        if sha not in recorded:
            versions.setdefault(issue, []).append(raw)
            prior = revisions.setdefault(issue, [])
            match = next(
                (r for r in prior if _same_rows(history[r.sha256], rows)), None
            )
            if match is None:
                match = Revision(len(prior) + 1, record["build"], sha, raw, event.seq)
                prior.append(match)
                history[sha] = rows.with_columns(
                    pl.lit(match.number, dtype=pl.Int64).alias("revision"),
                    pl.lit(sha).alias("document_sha256"),
                )
            recorded[sha] = match
        credited[issue] = recorded[sha]
        active[issue] = history[recorded[sha].sha256]
        documents[issue] = raw
    public = _public(
        store,
        end,
        protected,
        destination=destination,
        as_of=as_of,
        local_only=local_only,
    )
    raw_history = _join(list(history.values()))
    return Views(
        through=end,
        documents=documents,
        local=collapse_repeated_rows(raw_history),
        station=_join(
            [frame for issue, frame in active.items() if issue not in excluded]
        ),
        public=public,
        protected=frozenset(protected),
        revisions={key: tuple(values) for key, values in revisions.items()},
        byte_versions={key: tuple(values) for key, values in versions.items()},
        credited=credited,
        pending=unresolved(store, end, shadow=shadow),
        shadow=shadow,
        history=raw_history,
    )


def unresolved(
    store: Journal, through: int, *, shadow: bool = False
) -> tuple[Event, ...]:
    """Operator alerts from an explicit position, keeping unknown effects visible."""
    pending: dict[str, Event] = {}
    for event in store.scan(through=through):
        stream = event.fact.stream
        if shadow:
            if stream == "shadow" and event.fact.kind == "unconfirmed":
                pending[event.fact.token] = event
        elif stream.startswith("delivery/"):
            if event.fact.kind in {"prepared", "started", "dispatch", "uncertain"}:
                pending[stream] = event
            elif event.fact.kind in {
                "confirmed",
                "held",
                "acknowledged",
                "superseded",
                "abandoned",
                "refused",
            }:
                pending.pop(stream, None)
    return tuple(pending.values())
