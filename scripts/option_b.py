"""Operate private Option B rehearsal stores. No scheduler or remote publisher."""

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from grounded_weather_forecast.config import load_config
from grounded_weather_forecast.delivery import check_projection, rebuild, reconcile
from grounded_weather_forecast.delivery_views import views
from grounded_weather_forecast.journal import JournalError
from grounded_weather_forecast.journal_recovery import Stores, export_dataset
from grounded_weather_forecast.lab_decisions import replay_decision
from grounded_weather_forecast.legacy_inventory import inventory, read_legacy


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--root", required=True, type=Path)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("init").add_argument("--station", required=True)
    commands.add_parser("audit")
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


def execute(args: argparse.Namespace) -> object:
    if args.command == "init":
        return Stores.create(args.root, args.station).audit()
    if args.command == "restore":
        return Stores.restore(args.root, args.output).audit()
    stores = Stores.open(args.root)
    runtime = stores.runtime
    match args.command:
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
            return views(runtime).replay(args.issue, revision=args.revision)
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
