"""Operate private Option B rehearsal stores. No scheduler or remote publisher."""

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from grounded_weather_forecast.config import load_config
from grounded_weather_forecast.delivery import (
    check_projection,
    rebuild,
    reconcile,
    refuse_dispatch,
    resolve_local,
)
from grounded_weather_forecast.delivery_views import confirm_public, unresolved, views
from grounded_weather_forecast.journal import Event, Journal, JournalError, digest, utc
from grounded_weather_forecast.journal_recovery import Stores, export_dataset
from grounded_weather_forecast.lab_decisions import replay_decision
from grounded_weather_forecast.legacy_inventory import inventory, read_legacy
from grounded_weather_forecast.serve.history import (
    collapse_repeated_rows,
    load_history,
    read_station_history,
)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--root", required=True, type=Path)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("init").add_argument("--station", required=True)
    commands.add_parser("shadow-init").add_argument("--station", required=True)
    observe = commands.add_parser("shadow-receipt")
    observe.add_argument("--receipt", required=True, type=Path)
    compare = commands.add_parser("shadow-compare")
    compare.add_argument("--history", type=Path, required=True)
    compare.add_argument("--public", type=Path, required=True)
    compare.add_argument("--through", type=int)
    for action in (observe, compare):
        action.add_argument("--remote", required=True)
        action.add_argument("--branch", required=True)
    commands.add_parser("audit")
    commands.add_parser("pending")
    commands.add_parser("resume-local")
    for command in ("retire-local", "resolve-local"):
        local = commands.add_parser(command)
        local.add_argument("--position", required=True, type=int)
        local.add_argument("--reason", required=True)
    refused = commands.add_parser("refuse-dispatch")
    refused.add_argument("--position", required=True, type=int)
    refused.add_argument("--evidence", required=True, type=Path)
    verify = commands.add_parser("decision")
    verify.add_argument("--position", type=int, required=True)
    verify.add_argument("--config", type=Path, required=True)
    commands.add_parser("rebuild")
    commands.add_parser("inventory").add_argument("--source", required=True, type=Path)
    for action in ("backup", "restore"):
        commands.add_parser(action).add_argument("--output", required=True, type=Path)
    dataset = commands.add_parser("dataset")
    dataset.add_argument("--fingerprint", required=True)
    dataset.add_argument("--output", required=True, type=Path)
    replay = commands.add_parser("replay")
    replay.add_argument("--issue", type=datetime.fromisoformat, required=True)
    replay.add_argument("--revision", type=int)
    replay.add_argument("--source", type=Path)
    receipt = commands.add_parser("reconcile")
    receipt.add_argument("--request-id", required=True)
    receipt.add_argument("--receipt", required=True, type=Path)
    return root


def _shadow(args: argparse.Namespace) -> object:
    root = args.root.resolve()
    binding = root / "shadow.json"
    if args.command == "shadow-init":
        if not args.station.strip() or args.root.is_symlink():
            raise JournalError("invalid station or shadow root")
        root.mkdir(mode=0o700)
        shadow = Journal.create(root / "shadow.sqlite", "runtime", args.station)
        with binding.open("x") as output:
            json.dump(shadow.binding("shadow"), output)
        return {"binding": str(binding)}
    shadow = Journal.bound(binding, "runtime", "shadow")
    if (
        binding.is_symlink()
        or shadow.path != root / "shadow.sqlite"
        or shadow.head("local")
    ):
        raise JournalError("expected a separate shadow installation")
    if args.command == "shadow-receipt":
        receipt = json.loads(args.receipt.read_bytes())
        return {"receipt": confirm_public(shadow, args.remote, args.branch, receipt)}
    if not args.history.is_file() or not args.public.is_dir():
        raise JournalError("supply frozen history and public payloads")
    snapshot = views(
        shadow,
        shadow=True,
        through=args.through,
        destination=(args.remote, args.branch),
    )
    public = {}
    for path in args.public.glob("*.json"):
        raw = path.read_bytes()
        issue = utc(datetime.fromisoformat(json.loads(raw)["issued_at"]))
        if issue in public:
            raise JournalError("ambiguous expected public issue")
        public[issue] = raw
    local = collapse_repeated_rows(load_history(args.history))
    station = read_station_history(args.history)
    differences = snapshot.differences(local, station, public)
    if differences or snapshot.pending or not snapshot.documents:
        raise JournalError(
            f"shadow differences {differences}, unconfirmed {len(snapshot.pending)}, issues {len(snapshot.documents)}"
        )
    return {
        "through": snapshot.through,
        "local": local.height,
        "station": station.height,
        "public": len(public),
        "issues": len(snapshot.documents),
    }


def _pending(runtime: Journal, event: Event) -> dict[str, object]:
    record: dict[str, object] = {
        "seq": event.seq,
        "generation": event.generation,
        "kind": event.fact.kind,
        "stream": event.fact.stream,
        "at": event.observed.isoformat(),
    }
    if event.fact.kind == "dispatch":
        push = event.data()
        record.update(
            request=push["request"],
            remote=push["remote"],
            branch=push["branch"],
            source_sha256=runtime.at(push["source"]).data()["sha256"],
        )
    elif intent := runtime.get(event.fact.stream + "/intent"):
        data = intent.data()
        record.update(
            request=data["request"],
            prior_sha256=data["prior"],
            candidate_sha256=digest(data["document"].encode()),
        )
    return record


def execute(args: argparse.Namespace) -> object:
    if args.command.startswith("shadow-"):
        return _shadow(args)
    if args.command == "init":
        return Stores.create(args.root, args.station).audit()
    if args.command == "restore":
        return Stores.restore(args.root, args.output).audit()
    stores = Stores.open(args.root)
    runtime = stores.runtime
    match args.command:
        case "pending":
            through = runtime.position()
            events = unresolved(runtime, through)
            return {
                "station": runtime.station,
                "database_id": runtime.database_id,
                "through": through,
                "pending": [_pending(runtime, event) for event in events],
            }
        case "resolve-local":
            return {"resolved": resolve_local(runtime, args.position, args.reason)}
        case "refuse-dispatch":
            evidence = json.loads(args.evidence.read_bytes())
            if not isinstance(evidence, dict):
                raise JournalError("expected a non-delivery record")
            return {"refused": refuse_dispatch(runtime, args.position, evidence)}
        case "retire-local":
            return {"retired": stores.retire_local(args.position, args.reason)}
        case "resume-local":
            return {"restored_local": stores.resume_local()}
        case "audit":
            result = stores.audit()
            if runtime.head("local"):
                result["projection"] = check_projection(runtime)
            return result
        case "decision":
            verified = replay_decision(
                stores.lab, load_config(args.config), args.position
            )
            return {"verified": verified.seq, "approval": verified.data()["approval"]}
        case "inventory":
            return asdict(inventory(args.source, runtime))
        case "backup":
            stores.backup(args.output)
            return {"snapshot": str(args.output)}
        case "dataset":
            export_dataset(stores.lab, args.fingerprint, args.output)
            return {"dataset": args.fingerprint}
        case "rebuild":
            rebuild(runtime)
            return {"projection": check_projection(runtime)}
        case "replay":
            if args.source:
                if args.revision is not None:
                    raise JournalError("legacy sources do not carry revision order")
                return read_legacy(args.source, runtime).replay(args.issue)
            return views(runtime, local_only=True).replay(
                args.issue, revision=args.revision
            )
        case "reconcile":
            data = json.loads(args.receipt.read_bytes())
            position = reconcile(
                runtime, args.request_id, data["remote"], data["branch"], data
            )
            return {"acknowledged": position}
        case _:
            raise JournalError("invalid action")


def main() -> int:
    args = parser().parse_args()
    try:
        result = execute(args)
        if isinstance(result, bytes):
            sys.stdout.buffer.write(result)
        else:
            print(json.dumps(result, indent=2))
    except (Exception,) as exc:  # noqa: B013 -- leave incomplete evidence in place
        print("Operation failed", exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
