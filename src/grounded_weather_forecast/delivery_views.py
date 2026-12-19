"""Project confirmed observations independently of attempts and public receipts."""

import base64
import json
import logging
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import polars as pl

from grounded_weather_forecast.config import PublicationArchiveConfig
from grounded_weather_forecast.evaluation import serving_identity
from grounded_weather_forecast.journal import Fact, Journal, JournalError, digest, utc
from grounded_weather_forecast.serve.history import (
    HISTORY_SCHEMA,
    collapse_repeated_rows,
    forecast_to_rows,
    validate_forecast_values,
)
from grounded_weather_forecast.serve.publications import archive_publisher_receipt
from grounded_weather_forecast.serve.schema import Forecast

_LOG = logging.getLogger(__name__)


def binding(path: Path, purpose: str) -> Journal:
    settings = json.loads(path.read_bytes())
    database = Path(settings["path"])
    if (
        not database.is_absolute()
        or settings["purpose"] != purpose
        or database.resolve() != database
        or not settings["station"]
    ):
        raise JournalError("invalid runtime binding")
    return Journal(
        database,
        "runtime",
        settings["station"],
        settings["database_id"],
        settings["generation"],
    )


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
    with tempfile.TemporaryDirectory() as root:
        archive_publisher_receipt(
            PublicationArchiveConfig(Path(root), remote, branch), receipt
        )
    if source is not None and (
        digest(source) != receipt["source_sha256"]
        or Forecast.from_json(source.decode()).issued_at != receipt["issued_at"]
    ):
        raise JournalError("receipt does not bind to this local output")
    token = "receipt/" + digest(
        json.dumps([remote, branch, receipt["commit"]]).encode()
    )
    return store.commit([Fact.json(token, "public", "receipt", receipt)])[0].seq


@dataclass(frozen=True)
class Views:
    through: int
    documents: dict[str, bytes]
    local: pl.DataFrame
    station: pl.DataFrame
    public: dict[str, bytes]
    protected: frozenset[str]

    def replay(self, issue: datetime) -> bytes:
        return self.documents[utc(issue)]

    def differences(
        self, local: pl.DataFrame, station: pl.DataFrame, public: dict[str, bytes]
    ) -> tuple[str, ...]:
        return tuple(
            name
            for name, match in (
                ("local", self.local.equals(local)),
                ("station", self.station.equals(station)),
                ("public", self.public == public),
            )
            if not match
        )


def _rows(doc: Forecast, build: str, revision: int, sha: str) -> pl.DataFrame:
    return forecast_to_rows(doc, serving_build=build).with_columns(
        pl.lit(revision, dtype=pl.Int64).alias("revision"),
        pl.lit(sha).alias("document_sha256"),
    )


def _join(frames: list[pl.DataFrame]) -> pl.DataFrame:
    return pl.concat(frames) if frames else pl.DataFrame(schema=HISTORY_SCHEMA)


def views(store: Journal, *, through: int | None = None, shadow: bool = False) -> Views:
    store.require("runtime")
    last = store.position()
    end = last if through is None else through
    if not 0 <= end <= last:
        raise JournalError("snapshot outside the journal")
    documents: dict[str, bytes] = {}
    history: dict[str, pl.DataFrame] = {}
    active: dict[str, pl.DataFrame] = {}
    ordinals: dict[str, int] = {}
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
        protected.update(doc.release_ids)
        if doc.observation_source is not None:
            excluded.add(issue)
        if sha not in history:
            ordinals[issue] = ordinals.get(issue, 0) + 1
            history[sha] = _rows(doc, record["build"], ordinals[issue], sha)
        active[issue] = history[sha]
        documents[issue] = raw
    public: dict[str, bytes] = {}
    order: dict[str, tuple[str, str]] = {}
    for event in store.scan(through=end, stream="public"):
        receipt = event.data()
        issue = utc(datetime.fromisoformat(receipt["issued_at"]))
        key = (utc(datetime.fromisoformat(receipt["published_at"])), receipt["commit"])
        raw = base64.b64decode(receipt["forecast_base64"], validate=True)
        protected.update(json.loads(raw)["release_ids"])
        if issue not in order or order[issue] < key:
            order[issue] = key
            public[issue] = raw
    return Views(
        end,
        documents,
        collapse_repeated_rows(_join(list(history.values()))),
        _join([frame for issue, frame in active.items() if issue not in excluded]),
        public,
        frozenset(protected),
    )
