"""Command-line interface: thin wrappers over library functions."""

import argparse
import errno
import json
import os
import secrets
import shutil
import sqlite3
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path
from tempfile import gettempdir
from typing import TYPE_CHECKING

import polars as pl

from grounded_weather_forecast import __version__
from grounded_weather_forecast.artifact_labels import (
    artifact_label,
    audit_label,
    issue_label,
)
from grounded_weather_forecast.backtest.outcomes import (
    BacktestDiagnostics,
    BacktestResult,
    ProductBacktestOutcome,
)
from grounded_weather_forecast.config import Config, ConfigError, load_config
from grounded_weather_forecast.contracts import (
    HOURLY_VARIABLES,
    TruthSemantics,
    VariableSpec,
)
from grounded_weather_forecast.diagnostic_values import actual_string
from grounded_weather_forecast.serve.schema import Forecast
from grounded_weather_forecast.status import (
    COMMAND_OUTCOME_PATH,
    EXIT_NO_FOLDS,
    MANAGED_BACKTEST,
    PROMOTION_ONLY_FAILURE_KINDS,
    CommandOutcome,
    ComponentDiagnostic,
    diagnostic_damage,
    diagnostic_progress,
    failure_details_json,
    invalid_metadata,
    merge_diagnostics,
    record_progress,
    write_outcome_hint,
)
from grounded_weather_forecast.status import (
    EXIT_CONTENTION as EXIT_CONTENTION,  # noqa: PLC0414 -- compatibility export
)

if TYPE_CHECKING:
    from grounded_weather_forecast.backtest.score_storage import ScoreTempCleanup
    from grounded_weather_forecast.backtest.skip import SkipRecord, UndecidedEntry
    from grounded_weather_forecast.journal_pipeline import Scope
    from grounded_weather_forecast.reports.approval_report import ApprovalReport
    from grounded_weather_forecast.reports.eprocess import EProcessStore
    from grounded_weather_forecast.reports.served_comparison import (
        ServedComparisonCatalog,
    )
    from grounded_weather_forecast.storage import FileSignature

HOURLY_DEFAULT_VARIABLES = (
    "temp_c,humidity_pct,dew_point_c,wind_speed_ms,wind_gust_ms,"
    "pressure_sea_hpa,precip_mm,pop"
)
DAILY_DEFAULT_VARIABLES = "temp_max_c,temp_min_c,pop,precip_sum_mm"


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _recovery_methods(value: str) -> str:
    """Refuse a list naming no method, which the detached backtest rejects."""
    if not _split_csv(value):
        raise argparse.ArgumentTypeError("must name at least one method, or 'all'")
    return value


def _add_backtest_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_source: bool,
) -> None:
    parser.add_argument(
        "--methods",
        default="all",
        help="comma-separated method ids, or 'all' registered (default)",
    )
    parser.add_argument(
        "--hourly-variables",
        default=HOURLY_DEFAULT_VARIABLES,
        help="comma-separated hourly variables",
    )
    parser.add_argument(
        "--daily-variables",
        default=DAILY_DEFAULT_VARIABLES,
        help="comma-separated daily variables",
    )
    parser.add_argument(
        "--products",
        default="hourly,daily,minutely",
        help="comma-separated products to backtest (hourly,daily,minutely;"
        " minutely scores the nowcast path constructions and is live-only)",
    )
    parser.add_argument(
        "--window",
        choices=("expanding", "rolling"),
        default="expanding",
        help="training window mode",
    )
    parser.add_argument(
        "--skip-if-truth-unchanged",
        action="store_true",
        help="skip a live backtest with unchanged scoring inputs, intact prior"
        " scores and compatible approvals",
    )
    if include_source:
        parser.add_argument(
            "--source",
            choices=("live", "synthetic"),
            default="live",
            help="which provenance the matrices must carry",
        )
    else:
        parser.set_defaults(source="live")
    parser.add_argument(
        "--semantics",
        choices=("auto", "inst", "mean"),
        default="auto",
        help="hourly truth semantics: inst, mean, or auto (alignment artifact"
        " majority recommendation, falling back to inst); variables without"
        " dual semantics always use inst",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grounded-weather-forecast",
        description="Station-grounded blending of multi-provider weather forecasts.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.toml"),
        help="path to the TOML configuration (default: config.toml)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    daily = subparsers.add_parser(
        "read-daily-report",
        help="read versioned daily JSON without telemetry or mutations",
    )
    daily.add_argument(
        "--start", required=True, help="scheduled report start, offset-bearing ISO 8601"
    )
    daily.add_argument(
        "--as-of", required=True, help="execution cutoff, offset-bearing ISO 8601"
    )
    daily.add_argument(
        "--hours", type=int, default=12, help="window length; must be 12"
    )
    daily.add_argument("--forecast", type=Path, default=Path("forecast.json"))
    daily.add_argument(
        "--published-station",
        type=Path,
        default=None,
        help="optional station snapshot fallback path",
    )
    subparsers.add_parser("qc", help="summarize station truth quality control")
    subparsers.add_parser(
        "build-dataset",
        help="materialize truth tables and supervised matrices as parquet",
    )
    backtest = subparsers.add_parser(
        "backtest", help="rolling-origin backtest over the supervised matrices"
    )
    _add_backtest_arguments(backtest, include_source=True)
    backtest.add_argument(
        "--lab-journal",
        type=Path,
        help="evaluate a frozen generation in an isolated Lab",
    )
    backtest.add_argument(
        "--runtime-journal",
        type=Path,
        help="consume and activate local Runtime evidence",
    )
    backtest.add_argument(
        "--resume-handoff",
        action="store_true",
        # Omit the absent opt-in from legacy summaries and maintenance work keys.
        default=None,
        help="retry a prepared journal handoff without scoring or advancing statistics",
    )
    maintain = subparsers.add_parser(
        "maintain",
        help="run build, live backtest, truth QC, and report under one lock",
    )
    _add_backtest_arguments(maintain, include_source=False)
    maintain.add_argument(
        "--truth-qc-days",
        type=_positive_int,
        default=30,
        help="neighbor history window passed to truth-qc (default: 30)",
    )
    subparsers.add_parser(
        "recover",
        help="deduplicate and run build, live backtest, and report recovery",
    )
    report = subparsers.add_parser(
        "report", help="render leaderboards and correlation reports from scores"
    )
    report.add_argument(
        "--lab-journal",
        type=Path,
        help="print the last committed Lab decision without updating scientific state",
    )
    report.add_argument(
        "--semantics",
        choices=("auto", "inst", "mean"),
        default="auto",
        help="hourly truth semantics used to look up current approvals (see predict)",
    )
    subparsers.add_parser(
        "verify-served",
        help="refresh realized forecast quality from history and station truth"
        " without waiting for backtests",
    )
    verify_attribution = subparsers.add_parser(
        "verify-attribution",
        help="check that a served forecast carries its approvals, slice by slice",
    )
    verify_attribution.add_argument(
        "--forecast",
        type=Path,
        required=True,
        help="served forecast JSON to check, such as publish/last-good-forecast.json",
    )
    import_public = subparsers.add_parser(
        "import-public-forecasts",
        help="archive public forecast payloads from an offline Git repository and push log",
    )
    import_public.add_argument("--public-repo", type=Path, required=True)
    import_public.add_argument("--push-log", type=Path, required=True)
    import_public.add_argument(
        "--since", required=True, help="inclusive UTC issue time"
    )
    import_public.add_argument(
        "--until", required=True, help="exclusive UTC issue time"
    )
    import_public.add_argument(
        "--dry-run", action="store_true", help="validate without writing"
    )
    subparsers.add_parser(
        "alignment",
        help="study truth semantics per provider; write alignment artifact",
    )
    prune = subparsers.add_parser(
        "prune-scores",
        help="delete superseded scores files (newest per group and"
        " release-referenced evaluations are kept; catalog rows survive)",
    )
    prune.add_argument(
        "--dry-run",
        action="store_true",
        help="list what would be deleted without deleting anything",
    )
    backfill = subparsers.add_parser(
        "backfill",
        help="fetch archived forecasts into the synthetic supervised matrix",
    )
    backfill.add_argument(
        "--provider",
        choices=("open_meteo", "dynamical", "open_meteo_ensemble"),
        default="open_meteo",
        help="open_meteo: Previous Runs (24h-multiple leads); dynamical:"
        " dynamical.org full cycles at native steps (sub-24h leads; needs"
        " the 'backfill' optional extra); open_meteo_ensemble: archived"
        " ensemble mean/spread into the ens__ feature store",
    )
    backfill.add_argument(
        "--models",
        default="",
        help="comma-separated models (default: the provider's config list)",
    )
    backfill.add_argument(
        "--start",
        type=date.fromisoformat,
        default=None,
        help="first valid date for open_meteo or first initialization date for"
        " dynamical, YYYY-MM-DD (default: the provider's config start_date)",
    )
    backfill.add_argument(
        "--end",
        type=date.fromisoformat,
        default=None,
        help="last valid date for open_meteo or last initialization date for"
        " dynamical, YYYY-MM-DD (default: yesterday)",
    )
    backfill.add_argument(
        "--chunk-days",
        type=int,
        default=90,
        help="days per request (open_meteo only; default: 90)",
    )
    truth_qc = subparsers.add_parser(
        "truth-qc",
        help="cross-check station truth against lapse-adjusted Synoptic"
        " neighbors and fit the radiation-shield error model",
    )
    truth_qc.add_argument(
        "--days",
        type=int,
        default=30,
        help="neighbor history window in days (default: 30)",
    )
    ingest = subparsers.add_parser(
        "ingest-ensembles",
        help="poll the Open-Meteo Ensemble API and append per-model spread"
        " statistics to the ensembles parquet store",
    )
    ingest.add_argument(
        "--models",
        default="",
        help="comma-separated ensemble models (default: [ensembles].models)",
    )
    subparsers.add_parser(
        "ingest-neighbors",
        help="fetch the [neighbors] stations' recent reports from api.weather.gov"
        " into the neighbour-observation store (features only, never truth)",
    )
    predict = subparsers.add_parser(
        "predict", help="emit the current blended forecast as JSON"
    )
    predict.add_argument(
        "--shadow-capture",
        type=Path,
        default=None,
        metavar="DIR",
        help="export exact prediction inputs into a private shadow capsule (inactive by default)",
    )
    predict.add_argument(
        "--out",
        default="-",
        help="output path, or '-' for stdout (default)",
    )
    predict.add_argument(
        "--method",
        default="auto",
        help="force one method for every slice, or 'auto' to use the leaderboard",
    )
    predict.add_argument(
        "--no-history",
        action="store_true",
        help="do not append this forecast to the self-verification history",
    )
    predict.add_argument(
        "--semantics",
        choices=("auto", "inst", "mean"),
        default="auto",
        help="hourly truth semantics used when fitting (see backtest)",
    )
    predict.add_argument(
        "--now",
        type=datetime.fromisoformat,
        default=None,
        help="issue the forecast as of this UTC instant instead of now; useful"
        " for reproducing a served forecast from an archived snapshot",
    )
    publish = subparsers.add_parser(
        "publish",
        help="publish a forecast with hold-last-good and automatic recovery",
    )
    publish.add_argument(
        "--out",
        required=True,
        help="forecast JSON destination (required)",
    )
    publish.add_argument(
        "--semantics",
        choices=("auto", "inst", "mean"),
        default="auto",
        help="hourly truth semantics used when fitting (see backtest)",
    )
    for command in (predict, publish):
        command.add_argument(
            "--managed-journal",
            type=Path,
            help="route file output through a dedicated rehearsal journal",
        )
        command.add_argument(
            "--request-id", help="stable ID for one managed request, including retries"
        )
        command.add_argument(
            "--shadow-journal",
            type=Path,
            help="observe file outcomes in an isolated Runtime journal",
        )
    # Defaults are None so managed delivery can tell an explicit flag (which it
    # rejects) from an omitted one; _recovery_options resolves them.
    publish.add_argument(
        "--recovery-methods",
        type=_recovery_methods,
        default=None,
        help="methods to retrain during automatic recovery (default: all)",
    )
    publish.add_argument(
        "--recovery-window",
        choices=("expanding", "rolling"),
        default=None,
        help="backtest window used during automatic recovery (default: expanding)",
    )
    recover = subparsers.choices["recover"]
    recover.add_argument(
        "--semantics", choices=("auto", "inst", "mean"), default="auto"
    )
    recover.add_argument("--methods", default="all")
    recover.add_argument(
        "--window", choices=("expanding", "rolling"), default="expanding"
    )
    return parser


def _cmd_qc(config: Config) -> int:
    from grounded_weather_forecast.dataset.qc import (  # noqa: PLC0415
        apply_qc,
        qc_summary,
    )
    from grounded_weather_forecast.dataset.station import (  # noqa: PLC0415
        read_observations,
    )
    from grounded_weather_forecast.dataset.truth import (  # noqa: PLC0415
        truth_daily,
        truth_hourly,
        truth_minute,
    )

    channels = sorted(set(config.station.columns.values()))
    observations = read_observations(config.station)
    if observations.is_empty():
        print("no observations found")
        return 1
    flagged = apply_qc(observations, config.qc, channels)
    summary = qc_summary(flagged, channels)
    minute = truth_minute(flagged, config)
    hourly = truth_hourly(minute, config)
    daily = truth_daily(minute, config)

    span = (observations["ts"].min(), observations["ts"].max())
    print(f"observations: {observations.height} samples, {span[0]} .. {span[1]}")
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        print(summary)
        hourly_nonnull = hourly.select(
            pl.col("valid_hour").len().alias("hours"),
            *(
                pl.col(c).is_not_null().sum().alias(c)
                for c in hourly.columns
                if c.startswith("t__")
            ),
        )
        print("hourly truth (non-null counts):")
        print(hourly_nonnull)
        daily_nonnull = daily.select(
            pl.col("date_local").len().alias("days"),
            *(
                pl.col(c).is_not_null().sum().alias(c)
                for c in daily.columns
                if c.startswith("t__")
            ),
        )
        print("daily truth (non-null counts):")
        print(daily_nonnull)
    return 0


def _reclaim_score_stages(config: Config) -> None:
    """Free abandoned score stages before a dataset write needs the space.

    Dataset and scores share a volume. On a full one the dataset write fails
    first, the scheduled run then skips the backtest that would reclaim, and
    every later run fails the same way. Cleanup takes the directory guard
    and each stage's lease without blocking, so a live writer's stage is
    never touched, and a failure here never fails the write.
    """
    from grounded_weather_forecast.backtest.score_storage import (  # noqa: PLC0415
        ScoreCoordinationReleaseError,
        cleanup_score_temporaries,
    )

    scores = config.dataset.dir / "scores"
    try:
        temporary = cleanup_score_temporaries(scores)
    except (ScoreCoordinationReleaseError,) as error:  # noqa: B013 -- nonfatal
        # Whatever was deleted before the guard release failed is reported.
        if error.partial_result is not None:
            _print_cleanup(scores, error.partial_result)
        print(f"score stage reclamation incomplete: {error}", file=sys.stderr)
        return
    except (OSError,) as error:  # noqa: B013 -- reclamation never fails the write
        print(f"score stage reclamation skipped: {error}", file=sys.stderr)
        return
    _print_cleanup(scores, temporary)


def _cmd_build_dataset(config: Config) -> int:
    from grounded_weather_forecast.dataset.matrix import write_dataset  # noqa: PLC0415

    _reclaim_score_stages(config)
    manifest = write_dataset(config)
    print(f"dataset fingerprint: {manifest.fingerprint}")
    print(f"sources: {', '.join(manifest.sources) or '<none>'}")
    print(f"snapshots: {manifest.snapshots}")
    for name, info in manifest.files.items():
        print(f"  {name}: {info.rows} rows ({info.sha256_16})")
    _refresh_synthetic_matrices(config)
    return 0


_SYNTHETIC_ARCHIVE = "forecasts_long_synthetic.parquet"
_SYNTHETIC_MANIFEST = "manifest_synthetic.json"

# Each destination with a hard link to its previous bytes, or None if it had none.
type _KeptGeneration = dict[Path, Path | None]


def _refresh_synthetic_matrices(config: Config) -> None:
    """Rebuild the synthetic matrices from the stored archive against current truth.

    Only ``backfill`` adds forecasts to the archive, but the matrices also join
    station truth, so a change to truth (the station elevation, the pressure
    reduction, QC) left them on the old truth until the next backfill. Nothing
    is fetched. The rebuild replaces its files one at a time, so a failure puts
    the whole previous generation back, and the live build stands either way:
    a scheduled backtest needs only the live dataset.
    """
    from grounded_weather_forecast.dataset.matrix import (  # noqa: PLC0415
        write_synthetic_matrix,
    )

    archive = config.dataset.dir / _SYNTHETIC_ARCHIVE
    if not archive.exists():
        return
    kept: _KeptGeneration = {}
    try:
        _keep_synthetic_generation(config.dataset.dir, kept)
        no_new_rows = pl.scan_parquet(archive, glob=False).head(0).collect()
        path, rows = write_synthetic_matrix(config, no_new_rows)
    except (OSError, ValueError, sqlite3.Error, pl.exceptions.PolarsError) as exc:
        restored = _restore_synthetic_generation(config.dataset.dir, kept)
        print(f"synthetic matrices not refreshed: {exc}{restored}", file=sys.stderr)
        return
    finally:
        for link in kept.values():
            if link is not None:
                link.unlink(missing_ok=True)
    print(f"synthetic matrix: {rows} rows -> {path}")


def _synthetic_generation(directory: Path) -> tuple[Path, ...]:
    from grounded_weather_forecast.dataset.matrix import matrix_path  # noqa: PLC0415

    return (
        matrix_path(directory, "hourly", "synthetic"),
        matrix_path(directory, "daily", "synthetic"),
        directory / _SYNTHETIC_ARCHIVE,
        directory / _SYNTHETIC_MANIFEST,
    )


def _keep_synthetic_generation(directory: Path, kept: _KeptGeneration) -> None:
    """Hard-link each synthetic file, so a failed rebuild can put it back."""
    for path in _synthetic_generation(directory):
        if not path.exists():
            kept[path] = None
            continue
        link = path.with_name(f".{path.name}.{secrets.token_hex(8)}.keep")
        os.link(path, link)
        kept[path] = link


def _restore_synthetic_generation(directory: Path, kept: _KeptGeneration) -> str:
    """Put the kept generation back; describe a restore that failed."""
    from grounded_weather_forecast.storage import dataset_lock  # noqa: PLC0415

    try:
        with dataset_lock(directory):
            for path, link in kept.items():
                if link is None:
                    path.unlink(missing_ok=True)
                else:
                    link.replace(path)
    except OSError as exc:
        return (
            f"; restoring the previous ones also failed ({exc}), so synthetic "
            "evaluation refuses them until the next build-dataset or backfill"
        )
    return ""


def _split_csv(raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _alignment_artifact_path(config: Config) -> Path:
    from grounded_weather_forecast.dataset.alignment import (  # noqa: PLC0415
        alignment_artifact_path,
    )

    return alignment_artifact_path(config.artifacts_dir)


def _semantics_by_variable(
    config: Config, flag: str, variables: Sequence[VariableSpec]
) -> dict[str, TruthSemantics]:
    """Requested truth target per variable name.

    A variable without dual semantics is only ever evaluated against its
    single instantaneous truth column, and backtest evidence records it that
    way. Binding it to an explicit ``--semantics mean`` would demand evidence
    that cannot exist, stranding the variable on the no-evidence fallback.
    """
    from grounded_weather_forecast.dataset.alignment import (  # noqa: PLC0415
        semantics_by_variable,
    )

    return semantics_by_variable(_alignment_artifact_path(config), flag, variables)


def _live_hourly_matrix_path(config: Config) -> Path:
    from grounded_weather_forecast.dataset.matrix import matrix_path  # noqa: PLC0415

    return matrix_path(config.dataset.dir, "hourly", "live")


def _cmd_alignment(config: Config) -> int:
    from grounded_weather_forecast.dataset.alignment import (  # noqa: PLC0415
        alignment_study,
        write_alignment,
    )
    from grounded_weather_forecast.reports.render import (  # noqa: PLC0415
        print_summary,
        write_markdown_report,
    )

    matrix_file = _live_hourly_matrix_path(config)
    if not matrix_file.exists():
        print(f"missing {matrix_file}; run build-dataset first")
        return 1
    matrix = pl.read_parquet(matrix_file, glob=False)
    study = alignment_study(matrix)
    if study.is_empty():
        print("not enough overlapping data for an alignment study yet")
        return 1
    artifact = write_alignment(study, _alignment_artifact_path(config))
    write_markdown_report(
        config.reports_dir,
        "alignment",
        "Truth-semantics alignment study",
        [("Correlation by semantics", study)],
    )
    print_summary("alignment study", study)
    print(f"recommended: {artifact['recommended']}")
    match artifact.get("data_backed"):
        case dict() as backed:
            defaulted = sorted(
                name for name, is_backed in backed.items() if not is_backed
            )
            if defaulted:
                print(
                    "on the instantaneous DEFAULT (no source reached "
                    f"{artifact.get('min_rows')} overlapping rows): "
                    f"{', '.join(defaulted)}"
                )
            decided = sorted(name for name, is_backed in backed.items() if is_backed)
            if decided:
                print(f"data-backed: {', '.join(decided)}")
    print(f"wrote {_alignment_artifact_path(config)}")
    return 0


def _dynamical_long(
    config: Config, args: argparse.Namespace, end: date
) -> pl.DataFrame:
    from grounded_weather_forecast.dataset.backfill_dynamical import (  # noqa: PLC0415
        backfill_dynamical_long,
    )

    start = args.start or config.backfill.dynamical_start_date
    if start is None:
        msg = "set [backfill.dynamical].start_date or pass --start"
        raise ValueError(msg)
    models = _split_csv(args.models)
    return backfill_dynamical_long(config, start, end, models=models or None)


def _cmd_backfill_ensembles(config: Config, args: argparse.Namespace, end: date) -> int:
    from grounded_weather_forecast.dataset.ensembles import (  # noqa: PLC0415
        EnsembleError,
        append_ensembles,
        backfill_ensembles,
        ensembles_path,
        load_ensembles,
        preflight_ensemble_backfill_store,
        trim_backfill_to_live,
        validate_ensemble_store_schema,
    )

    start = args.start or config.backfill.start_date
    if start is None:
        msg = "set [backfill.open_meteo].start_date or pass --start"
        print(f"backfill failed: {msg}")
        return 1
    models = tuple(_split_csv(args.models)) or None
    store = ensembles_path(config)
    try:
        preflight_ensemble_backfill_store(store)
        frame = backfill_ensembles(
            config, start, end, chunk_days=args.chunk_days, models=models
        )
        existing = load_ensembles(store)
        validate_ensemble_store_schema(existing.schema, frame.schema, store)
        frame = trim_backfill_to_live(frame, existing)
        new_rows, total_rows = append_ensembles(store, frame)
    except (EnsembleError, OSError, ValueError, pl.exceptions.PolarsError) as exc:
        print(f"backfill failed: {exc}")
        return 1
    print(f"backfilled {frame.height} ensemble statistics rows")
    print(f"models: {', '.join(sorted(frame['model'].unique().to_list()))}")
    print(f"ensemble store: +{new_rows} new rows -> {total_rows} total")
    return 0


def _cmd_backfill(config: Config, args: argparse.Namespace) -> int:
    from grounded_weather_forecast.dataset.backfill import (  # noqa: PLC0415
        BackfillError,
        backfill_long,
    )
    from grounded_weather_forecast.dataset.backfill_dynamical import (  # noqa: PLC0415
        DynamicalBackfillError,
    )
    from grounded_weather_forecast.dataset.matrix import (  # noqa: PLC0415
        write_synthetic_matrix,
    )

    end = args.end or (datetime.now(tz=UTC).date() - timedelta(days=1))
    if args.provider == "open_meteo_ensemble":
        return _cmd_backfill_ensembles(config, args, end)
    try:
        match args.provider:
            case "dynamical":
                long_frame = _dynamical_long(config, args, end)
            case _:
                models = _split_csv(args.models)
                long_frame = backfill_long(
                    config,
                    end,
                    models=models or None,
                    chunk_days=args.chunk_days,
                    start=args.start,
                )
    except (BackfillError, DynamicalBackfillError, OSError, ValueError) as exc:
        print(f"backfill failed: {exc}")
        return 1
    path, rows = write_synthetic_matrix(config, long_frame)
    print(f"backfilled {long_frame.height} forecast points")
    print(f"sources: {', '.join(sorted(long_frame['source'].unique().to_list()))}")
    print(f"synthetic matrix: {rows} rows -> {path}")
    return 0


def _drift_verdict_block(
    config: Config, checks: object, hourly_truth: pl.DataFrame
) -> dict[str, object]:
    """Attribution-grade verdict with a latch persisted across cron runs.

    The streak lives in the previous artifact: SNHT is end-sensitive and
    daily differences are autocorrelated, so a single exceedance is noise
    until it survives three consecutive daily evaluations — drifts persist,
    regimes revert. Only a persistent ``station_drift`` attribution latches.
    """
    import json  # noqa: PLC0415

    from grounded_weather_forecast.dataset.neighbors import (  # noqa: PLC0415
        DriftVerdict,
        drift_verdict,
    )

    neighbors = getattr(checks, "neighbors", None)
    if neighbors is None or neighbors.is_empty():
        return {
            "statistic_name": config.truth_qc.drift_statistic,
            "exceeded": None,
            "attribution": None,
            "streak": 0,
            "latched": False,
            "reason": "no neighbor observations",
        }
    verdict: DriftVerdict = drift_verdict(
        hourly_truth,
        neighbors,
        timezone=config.station.timezone,
        lapse_k_per_km=config.truth_qc.lapse_k_per_km,
        site_elevation_m=config.station.elevation_m,
        statistic=config.truth_qc.drift_statistic,
    )
    previous_streak = 0
    previous_date: object = None
    artifact_path = config.artifacts_dir / "truth_qc.json"
    try:
        previous = json.loads(artifact_path.read_text(encoding="utf-8"))
        block = previous.get("drift_verdict", {})
        previous_streak = int(block.get("streak", 0))
        previous_date = block.get("as_of_date")
    except (OSError, ValueError, AttributeError):
        previous_streak = 0
    today = datetime.now(tz=UTC).date().isoformat()
    if not verdict.exceeded:
        streak = 0
    elif previous_date == today:
        # A same-day re-run must not double-count toward the latch.
        streak = max(previous_streak, 1)
    else:
        streak = previous_streak + 1
    latched = streak >= 3 and verdict.attribution == "station_drift"
    return {
        "as_of_date": today,
        "statistic_name": verdict.statistic_name,
        "statistic": verdict.statistic,
        "critical": verdict.critical,
        "exceeded": verdict.exceeded,
        "snht_statistic": verdict.snht_statistic,
        "pettitt_p": verdict.pettitt_p,
        "attribution": verdict.attribution,
        "break_date": verdict.break_date,
        "days_used": verdict.days_used,
        "inversion_days_excluded": verdict.inversion_days_excluded,
        "neighbors_used": verdict.neighbors_used,
        "streak": streak,
        "latched": latched,
        "reason": verdict.reason,
        "series": verdict.series.to_dicts(),
    }


def _cmd_truth_qc(config: Config, args: argparse.Namespace) -> int | CommandOutcome:
    import json  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from grounded_weather_forecast.dataset.matrix import build_truth  # noqa: PLC0415
    from grounded_weather_forecast.dataset.neighbors import (  # noqa: PLC0415
        NeighborError,
        fetch_neighbor_checks,
    )
    from grounded_weather_forecast.dataset.truth_qc import (  # noqa: PLC0415
        fit_shield_error,
    )
    from grounded_weather_forecast.reports.render import (  # noqa: PLC0415
        write_markdown_report,
    )
    from grounded_weather_forecast.solar import toa_irradiance_wm2  # noqa: PLC0415

    if args.days <= 0:
        print("truth-qc failed: --days must be a positive integer")
        return CommandOutcome(1, error_detail="--days must be a positive integer")
    _minute, hourly_truth, _daily = build_truth(config)
    try:
        checks = fetch_neighbor_checks(config, hourly_truth, hours=args.days * 24)
    except (NeighborError, OSError, ValueError) as exc:
        print(f"truth-qc failed: {exc}")
        return CommandOutcome(1, error_detail=str(exc))
    verdict_block = _drift_verdict_block(config, checks, hourly_truth)
    artifact: dict[str, object] = {
        "schema_version": 3,
        "history_days": args.days,
        "n_neighbors": checks.n_neighbors,
        "overlap_hours": checks.overlap_hours,
        "drift_alert": checks.drift_alert,
        "drift_reason": checks.drift_reason,
        "correlation_alert": checks.correlation_alert,
        "correlation_reason": checks.correlation_reason,
        "daily_drift": checks.daily_drift.to_dicts(),
        "drift_verdict": verdict_block,
        "shield_alert": None,
        "shield_reason": "insufficient independent daytime neighbor overlap",
    }
    shield_note = str(artifact["shield_reason"])
    wind_column = "t__wind_speed_ms__inst"
    if wind_column in checks.comparison.columns:
        scored = checks.comparison.drop_nulls(["difference", wind_column])
        if scored.height:
            epoch = (
                scored["valid_hour"]
                .dt.epoch(time_unit="s")
                .to_numpy()
                .astype(np.float64)
            )
            toa = toa_irradiance_wm2(
                epoch, config.station.latitude, config.station.longitude
            )
            residual = scored["difference"].to_numpy().astype(np.float64)
            wind = scored[wind_column].to_numpy().astype(np.float64)
            fit = fit_shield_error(residual, toa, wind)
            if fit is not None:
                artifact["shield_fit"] = {
                    "slope_c_per_unit": fit.slope_c_per_unit,
                    "intercept_c": fit.intercept_c,
                    "slope_se": fit.slope_se,
                    "n_daytime": fit.n_daytime,
                    "significant": fit.significant,
                }
                artifact["shield_alert"] = fit.significant
                artifact["shield_reason"] = (
                    f"slope {fit.slope_c_per_unit:+.2f} C per unit load "
                    f"(se {fit.slope_se:.2f}, n={fit.n_daytime})"
                )
                shield_note = (
                    f"slope {fit.slope_c_per_unit:+.2f} degC per unit load "
                    f"(se {fit.slope_se:.2f}, n={fit.n_daytime}); a growing "
                    "positive slope is the failing-shield signature"
                )
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifact["generated_at"] = datetime.now(tz=UTC).isoformat()
    (config.artifacts_dir / "truth_qc.json").write_text(
        json.dumps(artifact, indent=2, default=str), encoding="utf-8"
    )
    write_markdown_report(
        config.reports_dir,
        "truth_qc",
        "Station truth cross-checks",
        [
            ("Daily station-minus-consensus (degC)", checks.daily_drift),
            ("Rolling 72h correlation", checks.rolling_correlation.tail(24)),
        ],
    )
    print(f"neighbors: {checks.n_neighbors}")
    print(f"overlap: {checks.overlap_hours} hours")
    print(
        f"drift alert: {checks.drift_alert}  correlation alert: {checks.correlation_alert}"
    )
    print(
        f"drift verdict: exceeded={verdict_block['exceeded']} "
        f"attribution={verdict_block['attribution']} "
        f"streak={verdict_block['streak']} latched={verdict_block['latched']} "
        f"({verdict_block['reason']})"
    )
    print(f"shield: {shield_note}")
    print(f"wrote {config.artifacts_dir / 'truth_qc.json'}")
    # A cold start has no neighbour overlap yet, which is a normal state, not a
    # failure: the shipped `maintain` cron chains truth-qc, so a non-zero exit
    # would report the whole nightly job as broken for the first week — and it
    # is now recorded in the run ledger, where it would read as a real fault.
    # The verdicts and their reasons are in the artifact either way.
    if not any(
        (
            checks.drift_alert is not None,
            checks.correlation_alert is not None,
            artifact["shield_alert"] is not None,
        )
    ):
        print("no check is evaluable yet; see the reasons in truth_qc.json")
    return 0


def _cmd_ingest_ensembles(config: Config, args: argparse.Namespace) -> int:
    from dataclasses import replace  # noqa: PLC0415

    from grounded_weather_forecast.dataset.ensembles import (  # noqa: PLC0415
        EnsembleError,
        append_ensembles,
        append_ensembles_daily,
        ensembles_daily_path,
        ensembles_path,
        ingest_ensembles,
    )

    models = _split_csv(args.models)
    if models:
        config = replace(config, ensembles=replace(config.ensembles, models=models))
    _reclaim_score_stages(config)
    try:
        fresh = ingest_ensembles(config)
        path = ensembles_path(config)
        new_rows, total_rows = append_ensembles(path, fresh.hourly)
        daily_path = ensembles_daily_path(config)
        daily_new, daily_total = append_ensembles_daily(daily_path, fresh.daily)
    except (EnsembleError, OSError, ValueError, pl.exceptions.PolarsError) as exc:
        print(f"ensemble ingest failed: {exc}")
        return 1
    models_seen = ", ".join(sorted(fresh.hourly["model"].unique().to_list()))
    print(f"ingested {fresh.hourly.height} statistic rows from {models_seen}")
    print(f"ensembles store: +{new_rows} new rows, {total_rows} total -> {path}")
    print(
        f"daily ensembles store: +{daily_new} new rows, {daily_total} total "
        f"-> {daily_path}"
    )
    return 0


def _cmd_ingest_neighbors(config: Config) -> int:
    from filelock import Timeout  # noqa: PLC0415

    from grounded_weather_forecast.dataset.neighbor_obs import (  # noqa: PLC0415
        NeighborError,
        append_neighbor_obs,
        ingest_neighbors,
        neighbor_store_path,
    )
    from grounded_weather_forecast.storage import locked_path  # noqa: PLC0415

    if not config.neighbors.stations:
        print("no [neighbors].stations configured; nothing to ingest")
        return 0
    path = neighbor_store_path(config)
    operation = "neighbor poll lock"
    try:
        # Serializing polls preserves receipt order when consecutive duplicates
        # are compacted, without holding the dataset or forecast publishing lock.
        with locked_path(path.with_suffix(".poll")):
            operation = "neighbor fetch"
            result = ingest_neighbors(config)
            for station, reason in sorted(result.failures.items()):
                print(f"neighbor {station} failed: {reason}")
            operation = "neighbor store write"
            new_rows, total_rows = append_neighbor_obs(path, result.frame)
            operation = "neighbor poll unlock"
    except (
        Timeout,
        OSError,
        ValueError,
        NeighborError,
        pl.exceptions.PolarsError,
    ) as exc:
        print(f"{operation} failed: {exc}")
        return 1
    counts = result.frame.group_by("stid").len().sort("stid").iter_rows()
    print(", ".join(f"{station}: {rows}" for station, rows in counts) or "no reports")
    print(f"neighbor store: +{new_rows} new rows, {total_rows} total -> {path}")
    return int(
        result.frame.is_empty()
        and len(result.failures) == len(config.neighbors.stations)
    )


def _forecast_document(
    config: Config,
    *,
    method: str,
    semantics_flag: str,
    now: datetime | None,
    lock_timeout: float | None = None,
    shadow_capture: Path | None = None,
) -> Forecast:
    """``serve.assemble.forecast_document``; the indirection keeps one seam."""
    from grounded_weather_forecast.serve.assemble import (  # noqa: PLC0415
        forecast_document,
    )

    return forecast_document(
        config,
        method=method,
        semantics_flag=semantics_flag,
        now=now,
        lock_timeout=lock_timeout,
        shadow_capture=shadow_capture,
    )


def _observe_output(
    binding: Path | None, document: Forecast, target: Path, action: str
) -> None:
    """Optional observation cannot interrupt activation or alter the CLI outcome."""
    if binding is None:
        return
    try:
        from grounded_weather_forecast.delivery_views import observe  # noqa: PLC0415

        observe(binding, document, target, action)
    except (Exception,) as exc:  # noqa: B013 -- isolate import and observer failures
        print(f"warning: shadow capture failed for {target}: {exc}", file=sys.stderr)


def _cmd_predict(config: Config, args: argparse.Namespace) -> int | CommandOutcome:
    from filelock import Timeout  # noqa: PLC0415

    from grounded_weather_forecast.evaluation import (  # noqa: PLC0415
        activate_served_document,
    )
    from grounded_weather_forecast.serve.history import (  # noqa: PLC0415
        ForecastArchiveError,
        history_failure,
    )
    from grounded_weather_forecast.serve.predict import (  # noqa: PLC0415
        NoForecastDataError,
        UnsupportedMethodError,
    )
    from grounded_weather_forecast.storage import (  # noqa: PLC0415
        atomic_write_text,
        output_target,
    )

    try:
        document = _forecast_document(
            config,
            method=args.method,
            semantics_flag=args.semantics,
            now=args.now,
            shadow_capture=args.shadow_capture,
        )
    except (NoForecastDataError, UnsupportedMethodError, ForecastArchiveError) as exc:
        print(f"cannot predict: {exc}", file=sys.stderr)
        return 1
    except Timeout:
        print(
            "dataset publication is in progress; try prediction again", file=sys.stderr
        )
        return EXIT_CONTENTION

    if document.status == "degraded" and document.status_reason:
        print(f"degraded: {document.status_reason}", file=sys.stderr)
    payload = document.to_json()
    target = None
    if args.out == "-":
        print(payload)
    else:
        out = Path(args.out)
        target = output_target(out)
        atomic_write_text(payload, target)
        activate_served_document(config.artifacts_dir, document.release_ids, target)
        print(f"wrote {out}")
    result: int | CommandOutcome = 0
    if not args.no_history:
        try:
            _record_served_history(config, document, now=args.now, out=args.out)
        except (Exception,) as exc:  # noqa: B013 -- the document is already out
            # The document is already out, and with --out active. Failing here
            # stopped the hourly wrapper before it published, so the previous
            # public forecast kept serving (2026-12-17 review). The document
            # waits in the history repair queue, and the next append (the
            # next hourly predict, or a publish) completes it with this
            # build: the wrapper ships through Open Sun, which never appends
            # (2026-12-17 review). Any other failure is reported as not
            # queued, which the dashboard raises red, rather than stopping
            # publication as a decoder error did (2026-12-18 review).
            detail = f"history deferred: {history_failure(exc)}"
            print(f"warning: {detail}", file=sys.stderr)
            result = CommandOutcome(0, error_detail=detail)
        if target is not None and args.now is None and args.method == "auto":
            _observe_output(
                getattr(args, "shadow_journal", None), document, target, "predict"
            )
    return result


def _record_served_history(
    config: Config, document: Forecast, *, now: datetime | None, out: str
) -> None:
    """Append a served document; a ``--now`` replay of the archive adds nothing.

    A replay reissues what was already served. Appending it would stamp the
    old forecast with the running build and count it as that build's live
    evidence.
    """
    from grounded_weather_forecast.evaluation import serving_identity  # noqa: PLC0415
    from grounded_weather_forecast.serve.history import (  # noqa: PLC0415
        append_history,
        load_archived_forecast,
    )

    path = config.predict.history_path
    stream = sys.stderr if out == "-" else sys.stdout
    if now is not None and load_archived_forecast(path, document.issued_at) is not None:
        print(
            f"replayed the archived forecast for {document.issued_at}; "
            f"{path} unchanged",
            file=stream,
        )
        return
    added = append_history(
        document,
        path,
        serving_build=serving_identity(),
        notify=lambda line: print(line, file=stream),
    )
    print(f"appended {added} rows to {path}", file=stream)


def _recovery_options(args: argparse.Namespace) -> tuple[str, str]:
    """Resolve publish's recovery flags, whose parser defaults are None."""
    methods = "all" if args.recovery_methods is None else args.recovery_methods
    window = "expanding" if args.recovery_window is None else args.recovery_window
    return methods, window


def _cmd_publish(config: Config, args: argparse.Namespace) -> int | CommandOutcome:
    import polars as pl  # noqa: PLC0415
    from filelock import Timeout  # noqa: PLC0415

    from grounded_weather_forecast.evaluation import (  # noqa: PLC0415
        activate_served_document,
    )
    from grounded_weather_forecast.serve.dataset_snapshot import (  # noqa: PLC0415
        DatasetIntegrityError,
    )
    from grounded_weather_forecast.serve.predict import (  # noqa: PLC0415
        NoForecastDataError,
        UnsupportedMethodError,
    )
    from grounded_weather_forecast.serve.publish import (  # noqa: PLC0415
        publish_document,
        record_publish_attempt,
        schedule_recovery,
    )
    from grounded_weather_forecast.storage import output_target  # noqa: PLC0415

    recovery_methods, recovery_window = _recovery_options(args)
    try:
        document = _forecast_document(
            config,
            method="auto",
            semantics_flag=args.semantics,
            now=None,
        )
    except Timeout:
        print(
            "dataset publication is in progress; kept existing output", file=sys.stderr
        )
        return EXIT_CONTENTION
    except (DatasetIntegrityError, pl.exceptions.PolarsError) as exc:
        print(
            f"cannot generate candidate: live dataset unreadable: {exc}",
            file=sys.stderr,
        )
        try:
            schedule_recovery(
                config,
                Path(args.config),
                None,
                reason="live dataset unreadable",
                semantics=args.semantics,
                methods=recovery_methods,
                window=recovery_window,
            )
        except (OSError, ValueError) as recovery_exc:
            print(f"could not schedule recovery: {recovery_exc}", file=sys.stderr)
        return 1
    except (NoForecastDataError, UnsupportedMethodError, OSError, ValueError) as exc:
        print(f"cannot publish: {exc}", file=sys.stderr)
        return 1

    destination = Path(args.out)
    try:
        outcome = publish_document(
            document,
            destination,
            config.predict.history_path,
        )
    except (OSError, ValueError) as exc:
        print(f"cannot publish: {exc}", file=sys.stderr)
        return 1

    problems: list[str] = []
    for operation in (
        lambda: activate_served_document(
            config.artifacts_dir,
            outcome.served_document.release_ids,
            output_target(destination),
        ),
        lambda: record_publish_attempt(config, document, outcome, destination),
    ):
        try:
            operation()
        except (OSError, ValueError) as exc:
            problems.append(f"publication metadata failed: {exc}")
    scheduled = False
    try:
        scheduled = schedule_recovery(
            config,
            Path(args.config),
            document,
            semantics=args.semantics,
            methods=recovery_methods,
            window=recovery_window,
        )
    except (OSError, ValueError) as exc:
        problems.append(f"document published but recovery scheduling failed: {exc}")
    print(f"publish: {outcome.action} -> {args.out}")
    # The repair queue says what it completed and why an issue still waits;
    # publish dropped it (2026-12-18 review).
    for note in outcome.history_notes:
        print(note, file=sys.stderr)
    if outcome.history_rows:
        print(f"appended {outcome.history_rows} rows to {config.predict.history_path}")
    if scheduled:
        print("scheduled detached recovery", file=sys.stderr)
    for problem in problems:
        print(problem, file=sys.stderr)
    _observe_output(
        getattr(args, "shadow_journal", None), document, destination, outcome.action
    )
    return _publish_result(problems, outcome.history_error)


def _publish_result(
    problems: list[str], history_error: str | None
) -> int | CommandOutcome:
    """Exit 1 for a publication problem; a document that is out with only
    its history owed exits 0 with the history warning, as predict does, so
    the serving-history alert sees it (2026-12-18 review)."""
    if problems:
        if history_error:
            print(
                f"document published but history failed: {history_error}",
                file=sys.stderr,
            )
        return 1
    if history_error:
        detail = f"history deferred: {history_error}"
        print(f"warning: {detail}", file=sys.stderr)
        return CommandOutcome(0, error_detail=detail)
    return 0


def _run_minutely_backtest(
    config: Config, args: argparse.Namespace
) -> ProductBacktestOutcome:
    """The minutely product: path constructions over the HOURLY live matrix.

    Missing or unusable inputs are failures, rather than insufficient history.
    """
    from grounded_weather_forecast.backtest.inputs import (  # noqa: PLC0415
        UnusableInputs,
        backtest_matrix_path,
        minute_truth_path,
        minutely_inputs,
    )
    from grounded_weather_forecast.backtest.minutely import (  # noqa: PLC0415
        iter_minutely_scores,
    )
    from grounded_weather_forecast.backtest.scores import (  # noqa: PLC0415
        write_score_batches,
    )

    if args.source != "live":
        # No synthetic minute truth exists; scoring the nowcast against a
        # synthetic archive would be provenance theater.
        print("minutely: backtest is live-only, skipping")
        return ProductBacktestOutcome("minutely", "not_applicable")
    matrix_file = backtest_matrix_path(config.dataset.dir, "minutely", "live")
    truth_file = minute_truth_path(config.dataset.dir)
    matrix = _read_backtest_input(matrix_file, "build-dataset")
    if matrix is None:
        return ProductBacktestOutcome("minutely", "failed")
    truth = _read_backtest_input(truth_file, "build-dataset")
    if truth is None:
        return ProductBacktestOutcome("minutely", "failed")
    inputs = minutely_inputs(matrix, truth, window=args.window)
    if isinstance(inputs, UnusableInputs):
        print(f"minutely: {inputs.reason}")
        return ProductBacktestOutcome("minutely", "failed")
    diagnostics = _backtest_diagnostics(config, "hourly", "live", truth_minute=True)
    diagnostics.progress = getattr(args, "_progress", None)
    result = write_score_batches(
        iter_minutely_scores(
            inputs.matrix,
            inputs.grid,
            inputs.request,
            config,
            diagnostics=diagnostics,
        ),
        config.dataset.dir / "scores",
        "minutely",
        "live",
        args.window,
    )
    print(f"minutely: {result.row_count} score rows -> {result.path}")
    return _product_outcome("minutely", result.row_count, diagnostics, result.path)


def _product_outcome(
    product: str,
    rows: int,
    diagnostics: BacktestDiagnostics,
    score_path: Path | None = None,
) -> ProductBacktestOutcome:
    outcome = ProductBacktestOutcome.from_scores(product, rows, diagnostics)
    if outcome.status == "evaluated" and score_path is not None:
        outcome = replace(outcome, score_path=str(score_path))
    if outcome.status == "pending":
        print(f"{product}: evaluation pending: {outcome.pending_reason}")
    elif outcome.status == "failed":
        print(
            f"{product}: no evaluable scores; expected pending work was not established"
        )
        if diagnostics.snapshot_at is None:
            print(
                "  snapshot metadata unavailable; rebuild the dataset/backfill to establish truth maturity"
            )
    return outcome


def _backtest_diagnostics(
    config: Config, product: str, source: str, *, truth_minute: bool = False
) -> BacktestDiagnostics:
    from grounded_weather_forecast.dataset.evaluation_snapshot import (  # noqa: PLC0415
        evaluation_snapshot,
    )

    return BacktestDiagnostics(
        snapshot_at=evaluation_snapshot(
            config.dataset.dir, product, source, truth_minute=truth_minute
        )
    )


def _applicable_variables(
    args: argparse.Namespace, product: str, methods: tuple[str, ...]
) -> tuple[VariableSpec, ...]:
    from grounded_weather_forecast.backtest.engine import (  # noqa: PLC0415
        variables_from_names,
    )
    from grounded_weather_forecast.blenders.registry import (  # noqa: PLC0415
        supports_product,
    )
    from grounded_weather_forecast.contracts import (  # noqa: PLC0415
        DAILY_VARIABLES,
        Product,
    )

    daily = product == "daily"
    names = _split_csv(args.daily_variables if daily else args.hourly_variables)
    variables = variables_from_names(
        names, DAILY_VARIABLES if daily else HOURLY_VARIABLES
    )
    kind = Product.DAILY if daily else Product.HOURLY
    return tuple(
        variable
        for variable in variables
        if any(supports_product(method, kind, variable) for method in methods)
    )


def _run_matrix_backtest(
    config: Config,
    args: argparse.Namespace,
    product: str,
    methods: tuple[str, ...],
) -> ProductBacktestOutcome:
    """Own one product's matrices and generator until its score file is closed."""
    from grounded_weather_forecast.backtest.engine import (  # noqa: PLC0415
        iter_backtest_scores,
    )
    from grounded_weather_forecast.backtest.inputs import (  # noqa: PLC0415
        UnusableInputs,
        backtest_matrix_path,
        matrix_inputs,
        product_semantics,
    )
    from grounded_weather_forecast.backtest.score_receipt import (  # noqa: PLC0415
        evaluation_truth_prefixes,
        read_published_truth,
    )
    from grounded_weather_forecast.backtest.scores import (  # noqa: PLC0415
        write_score_batches,
    )

    daily = product == "daily"
    variables = _applicable_variables(args, product, methods)
    if not variables:
        print(f"{product}: no selected method applies, skipping")
        return ProductBacktestOutcome(product, "not_applicable")
    matrix_file = backtest_matrix_path(config.dataset.dir, product, args.source)
    source_hint = "backfill" if args.source == "synthetic" else "build-dataset"
    matrix = _read_backtest_input(matrix_file, source_hint)
    if matrix is None:
        return ProductBacktestOutcome(product, "failed")
    semantics = product_semantics(
        variables,
        {}
        if daily
        else getattr(args, "_resolved_semantics", None)
        or _semantics_by_variable(config, args.semantics, variables),
        daily=daily,
    )
    request = matrix_inputs(
        matrix,
        variables,
        methods,
        semantics,
        source=args.source,
        window=args.window,
        daily=daily,
    )
    if isinstance(request, UnusableInputs):
        print(f"{product}: {request.reason}")
        return ProductBacktestOutcome(product, "failed")
    diagnostics = _backtest_diagnostics(config, product, args.source)
    diagnostics.progress = getattr(args, "_progress", None)
    prefixes = (
        evaluation_truth_prefixes(
            matrix,
            read_published_truth(
                config.dataset.dir,
                product,
                strict_access=bool(os.environ.get("GWF_RUNTIME_ROOT")),
            ),
            variables,
            semantics,
            daily=daily,
        )
        if args.source == "live"
        else None
    )
    result = write_score_batches(
        iter_backtest_scores(matrix, request, config, diagnostics=diagnostics),
        config.dataset.dir / "scores",
        product,
        args.source,
        args.window,
        truth_prefixes=prefixes,
    )
    print(f"{product}: {result.row_count} score rows -> {result.path}")
    if not result.row_count and diagnostics.history_too_short:
        _explain_no_folds(config, matrix, product)
    return _product_outcome(product, result.row_count, diagnostics, result.path)


def _read_backtest_input(path: Path, source_hint: str) -> pl.DataFrame | None:
    from grounded_weather_forecast.backtest.access import (  # noqa: PLC0415
        storage_operation,
    )

    try:
        with storage_operation("read backtest input", path):
            return pl.read_parquet(path, glob=False)
    except (FileNotFoundError,):  # noqa: B013 -- retain the existing missing-input hint
        print(f"missing {path}; run {source_hint} first")
        return None


def _backtest_error_detail(error: BaseException) -> str:
    return " | ".join((str(error), *getattr(error, "__notes__", ())))


def _cmd_backtest(config: Config, args: argparse.Namespace) -> CommandOutcome:
    from grounded_weather_forecast.backtest.progress import (  # noqa: PLC0415
        BacktestProgress,
    )

    result = BacktestResult()
    root = os.environ.get("GWF_RUNTIME_ROOT")
    # A wrapper older than MANAGED_BACKTEST signals with the outcome path alone.
    managed = os.environ.get(MANAGED_BACKTEST) or os.environ.get(COMMAND_OUTCOME_PATH)
    if not root or not managed or args.source != "live":
        return _run_backtest_command(config, args, result)

    runtime = Path(root)
    progress = BacktestProgress(
        runtime / "backtest-progress/current.json",
        runtime,
        fold_guard=partial(_check_backtest_storage, config.dataset.dir / "scores"),
    )
    args = argparse.Namespace(**(vars(args) | {"_progress": progress}))
    progress.update("running", "backtest started")
    try:
        outcome = _run_backtest_command(config, args, result)
    except BaseException as error:
        progress.update("failed", type(error).__name__)
        raise
    if outcome.exit_code == EXIT_NO_FOLDS:
        state = "pending"
    elif outcome.exit_code:
        state = "failed"
    elif all(product.status == "skipped" for product in result.products):
        state = "skipped"
    else:
        state = "completed"
    progress.update(state, f"exit={outcome.exit_code} score_rows={result.row_count}")
    return outcome


def _run_backtest_command(
    config: Config, args: argparse.Namespace, result: BacktestResult
) -> CommandOutcome:
    from grounded_weather_forecast.backtest.access import (  # noqa: PLC0415
        BacktestStorageError,
    )
    from grounded_weather_forecast.backtest.score_storage import (  # noqa: PLC0415
        ScoreCoordinationProbeError,
        ScoreCoordinationReleaseError,
        ScoreCoordinationTimeout,
    )
    from grounded_weather_forecast.serve.approvals import (  # noqa: PLC0415
        ApprovalPublicationError,
    )
    from grounded_weather_forecast.serve.evidence import (  # noqa: PLC0415
        PromotionEvidenceError,
        UnservableConfigError,
    )

    try:
        return _backtest_products(config, args, result=result)
    except (
        PromotionEvidenceError,
        ApprovalPublicationError,
        UnservableConfigError,
    ) as error:
        print(f"promotion failed: {error}", file=sys.stderr)
        result.promotion = CommandOutcome(
            1,
            error.failure_kind,
            str(error),
            (ComponentDiagnostic("promotion", 1, error.failure_kind, str(error)),),
        )
        return result.command()
    except (BacktestStorageError,) as error:  # noqa: B013 -- shared storage loss
        detail = _backtest_error_detail(error)
        print(f"backtest storage check failed: {detail}", file=sys.stderr)
        return _fatal_backtest(result, CommandOutcome(1, "backtest_storage", detail))
    except (ScoreCoordinationProbeError,) as error:  # noqa: B013
        detail = _backtest_error_detail(error)
        print(detail, file=sys.stderr)
        return _fatal_backtest(
            result, CommandOutcome(1, "score_coordination_probe", detail)
        )
    except (ScoreCoordinationTimeout,) as error:  # noqa: B013
        detail = _backtest_error_detail(error)
        print(f"score directory coordination timed out: {detail}", file=sys.stderr)
        return _fatal_backtest(
            result, CommandOutcome(EXIT_CONTENTION, error_detail=detail)
        )
    except (ScoreCoordinationReleaseError,) as error:  # noqa: B013
        if error.partial_result is not None:
            _print_cleanup(config.dataset.dir / "scores", error.partial_result)
        detail = _backtest_error_detail(error)
        print(detail, file=sys.stderr)
        return _fatal_backtest(
            result, CommandOutcome(1, "score_coordination_release", detail)
        )


def _fatal_backtest(result: BacktestResult, outcome: CommandOutcome) -> CommandOutcome:
    return replace(
        outcome,
        diagnostics=(
            *result.product_diagnostics(),
            ComponentDiagnostic(
                "coordination",
                outcome.exit_code,
                outcome.failure_kind,
                outcome.error_detail,
            ),
        ),
    )


def _warn_missing_references(
    config: Config,
    methods: Sequence[str],
    variables: Mapping[str, Sequence["VariableSpec"]],
) -> None:
    """Say when this run cannot elect a variable: its gate references are unscored.

    Promotion holds candidates against the configured references
    (``[promotion.references]``), so an evaluation without them elects
    nothing for that variable: a compatible approval keeps serving it, and
    without one the degraded fallback does.
    """
    from grounded_weather_forecast.reports.leaderboard import (  # noqa: PLC0415
        gate_references,
    )

    for product, product_variables in variables.items():
        for variable in product_variables:
            references = gate_references(
                variable.name, config.promotion, product=product
            )
            if missing := [method for method in references if method not in methods]:
                print(
                    f"warning: promotion cannot elect {product}.{variable.name} from "
                    f"this run: --methods lacks its gate references {', '.join(missing)}"
                    " ([promotion.references])",
                    file=sys.stderr,
                )


def _backtest_targets(
    config: Config, args: argparse.Namespace
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    from grounded_weather_forecast.blenders import available_methods  # noqa: PLC0415
    from grounded_weather_forecast.blenders.orographic import (  # noqa: PLC0415
        OROGRAPHIC_METHOD_ID,
    )

    registered = available_methods()
    methods = registered if args.methods == "all" else _split_csv(args.methods)
    if config.orographic_prior is None and OROGRAPHIC_METHOD_ID in methods:
        if args.methods != "all":
            raise ValueError(
                "orographic_equal_weight requires [precipitation.orographic_prior]"
            )
        methods = tuple(method for method in methods if method != OROGRAPHIC_METHOD_ID)
    products = _split_csv(args.products)
    if (
        not methods
        or set(methods) - set(registered)
        or not products
        or set(products) - {"hourly", "daily", "minutely"}
    ):
        raise ValueError("invalid backtest methods or products")
    return methods, products


def _prepare_score_directory(scores: Path) -> None:
    """Create the score directory and confirm it can be listed, writing nothing.

    Runs before abandoned stages are reclaimed: a volume too full for the
    write probe still needs that cleanup, so only the probe after it may
    demand free space.
    """
    from grounded_weather_forecast.backtest.access import (  # noqa: PLC0415
        BacktestStorageError,
        storage_operation,
    )

    if not os.environ.get("GWF_RUNTIME_ROOT"):
        return
    try:
        with storage_operation("prepare score directory", scores):
            scores.mkdir(parents=True, exist_ok=True)
        with (
            storage_operation("list score directory", scores),
            os.scandir(scores) as entries,
        ):
            next(entries, None)  # one read proves the directory lists
    except (OSError,) as error:  # noqa: B013 -- shared storage failure blocks promotion
        raise BacktestStorageError(error) from error


def _check_backtest_storage(scores: Path) -> None:
    from grounded_weather_forecast.backtest.access import (  # noqa: PLC0415
        BacktestStorageError,
        probe_directory,
    )

    if not (runtime := os.environ.get("GWF_RUNTIME_ROOT")):
        return
    try:
        probe_directory(Path(runtime) / "scratch")
        probe_directory(scores)
    except (OSError,) as error:  # noqa: B013 -- shared storage failure blocks promotion
        raise BacktestStorageError(error) from error


def _check_score_capacity(scores: Path) -> None:
    """Refuse an evaluation the disk cannot hold, once nothing cheaper is left.

    Runs after abandoned score stages are reclaimed (their bytes count as
    free) and after a verified skip has returned (a run that writes nothing
    needs no space).
    """
    from grounded_weather_forecast.backtest.access import (  # noqa: PLC0415
        BacktestStorageError,
    )

    if not os.environ.get("GWF_RUNTIME_ROOT"):
        return
    try:
        _require_score_space(scores)
    except (OSError,) as error:  # noqa: B013 -- no space blocks the evaluation
        raise BacktestStorageError(error) from error


_SCORE_SPACE_FACTOR = 2


def _require_score_space(scores: Path) -> None:
    """Refuse to start when free space cannot hold another evaluation.

    A run stages each score file beside its destination before publishing,
    while the previous evaluation stays on disk, so it needs about twice the
    largest existing score file.
    """
    largest = max(
        (path.stat().st_size for path in scores.glob("scores_*.parquet")), default=0
    )
    required = _SCORE_SPACE_FACTOR * largest
    if (free := shutil.disk_usage(scores).free) < required:
        raise OSError(
            errno.ENOSPC,
            f"{free} bytes free, {required} needed "
            f"({_SCORE_SPACE_FACTOR}x the largest score file)",
            str(scores),
        )


def _backtest_products(
    config: Config, args: argparse.Namespace, *, result: BacktestResult | None = None
) -> CommandOutcome:
    from grounded_weather_forecast.backtest.score_quarantine import (  # noqa: PLC0415
        recover_score_quarantine,
    )
    from grounded_weather_forecast.backtest.score_storage import (  # noqa: PLC0415
        ScoreCoordinationTimeout,
        cleanup_score_temporaries,
    )

    scores = config.dataset.dir / "scores"
    # Reclaim abandoned stages before anything writes: on a full volume the
    # write probe itself needs the space they hold.
    _prepare_score_directory(scores)
    _print_cleanup(scores, cleanup_score_temporaries(scores))
    _check_backtest_storage(scores)
    try:
        methods, products = _backtest_targets(config, args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return CommandOutcome(2, error_detail=str(exc))
    try:
        variables = {
            product: _applicable_variables(args, product, methods)
            for product in products
            if product != "minutely"
        }
    except ValueError as exc:
        print(f"invalid backtest selection: {exc}", file=sys.stderr)
        return CommandOutcome(2, error_detail=str(exc))
    _warn_missing_references(config, methods, variables)
    promotion_semantics = _semantics_by_variable(
        config, args.semantics, HOURLY_VARIABLES
    )
    args = argparse.Namespace(
        **(vars(args) | {"_resolved_semantics": promotion_semantics})
    )
    result = result or BacktestResult()
    outcomes = result.products
    skip_inputs = None
    scope: dict[str, frozenset[str]] = {}
    if getattr(args, "skip_if_truth_unchanged", False) and args.source == "live":
        scope, skip_inputs = _skip_inputs(
            config, args, methods, products, variables, promotion_semantics
        )
        try:
            recover_score_quarantine(scores)
        except (ScoreCoordinationTimeout,):  # noqa: B013 -- preserve contention status
            raise
        except (OSError,) as error:  # noqa: B013 -- project exception style
            detail = _backtest_error_detail(error)
            print(f"could not recover score quarantine: {detail}", file=sys.stderr)
            return CommandOutcome(1, "quarantine_recovery_failed", detail)
        try:
            skipped = _skipped_unchanged(
                config, skip_inputs, scope, promotion_semantics
            )
        except (ScoreCoordinationTimeout,):  # noqa: B013 -- preserve contention status
            raise
        except (OSError,) as error:  # noqa: B013 -- project exception style
            detail = _backtest_error_detail(error)
            print(
                f"could not verify retained backtest scores: {detail}", file=sys.stderr
            )
            return CommandOutcome(1, "retained_scores_unreadable", detail)
        if skipped:
            outcomes.extend(ProductBacktestOutcome(p, "skipped") for p in products)
            return result.command()
    _check_score_capacity(scores)
    progress = getattr(args, "_progress", None)
    for product in products:
        if progress is not None:
            progress.start_product(product)
        outcome = _evaluate_product(config, args, product, methods)
        outcomes.append(outcome)
        if progress is not None:
            progress.update(
                "running", f"product {outcome.status}, score_rows={outcome.row_count}"
            )
    total = sum(outcome.row_count for outcome in outcomes)
    undecided: tuple["UndecidedEntry", ...] = ()
    if total and args.source == "live":
        _check_backtest_storage(scores)
        undecided = _promote_evaluated(config, outcomes, promotion_semantics)
        _warn_undecided(config, undecided, promotion_semantics)
    if skip_inputs is not None:
        _remember_evaluated_run(
            config, skip_inputs, outcomes, scope, promotion_semantics, undecided
        )
    if not total and not any(
        outcome.status in {"failed", "pending"} for outcome in outcomes
    ):
        print(
            "no requested product is applicable to this source and method selection",
            file=sys.stderr,
        )
    return result.command()


def _skipped_unchanged(
    config: Config,
    inputs: dict[str, object] | None,
    scope: Mapping[str, frozenset[str]],
    semantics: Mapping[str, TruthSemantics],
) -> bool:
    """Check the prior scores even when this run's scoring inputs changed.

    Unchanged inputs make the retained scores reusable, not the approvals
    they elected: when the election identity (selection code, ``[promotion]``
    and the pins) has changed, they are elected again before the skip. A
    skip is never reported under configuration promotion would refuse: that
    raises ``UnservableConfigError``, so the chain reaches ``report`` and its
    red alert instead of stopping silently clean.
    """
    from grounded_weather_forecast.backtest.skip import (  # noqa: PLC0415
        clear_record,
        read_record,
        verify_retained_scores,
    )
    from grounded_weather_forecast.serve.evidence import (  # noqa: PLC0415
        UnservableConfigError,
    )
    from grounded_weather_forecast.serve.selection import (  # noqa: PLC0415
        servable_config_problems,
    )

    record = read_record(config)
    if (
        record is not None
        and (verified := verify_retained_scores(config, record)) is not None
        and inputs is not None
        and record.inputs == inputs
        and {score.product for score in record.scores} == scope.keys()
        and _elected_under_current_policy(config, record, semantics, verified)
        and _compatible_approvals(config, scope, semantics)
    ):
        if problems := servable_config_problems(config):
            raise UnservableConfigError(problems)
        print(
            "backtest skipped: scoring inputs are unchanged and prior scores"
            " and approvals are compatible"
        )
        # A re-election above rewrote the record with its own outcome.
        _warn_undecided(config, (read_record(config) or record).undecided, semantics)
        return True
    clear_record(config)
    return False


def _elected_under_current_policy(
    config: Config,
    record: "SkipRecord",
    semantics: Mapping[str, TruthSemantics],
    files: Mapping[Path, "FileSignature"],
) -> bool:
    """Re-elect from verified retained scores when the election identity changed.

    The election reads exactly ``files``, the score files verification
    checked, at their signatures. False when the scores do not name the
    dataset they were evaluated on, or changed or held no evidence by the
    time they were read: the caller then evaluates afresh, which also
    promotes.
    """
    from grounded_weather_forecast.backtest.skip import (  # noqa: PLC0415
        record_election,
        retained_datasets,
        verify_retained_scores,
    )
    from grounded_weather_forecast.evaluation import (  # noqa: PLC0415
        election_identity,
    )
    from grounded_weather_forecast.serve.score_scan import (  # noqa: PLC0415
        VerifiedScoresChangedError,
    )

    election = election_identity(config)
    if record.election == election:
        return True
    try:
        datasets = retained_datasets(config, record)
    except (OSError, ValueError) as error:
        print(f"retained scores cannot be elected again: {error}")
        _classify_unreadable_retained(config, record, error)
        return False
    if datasets is None:
        return False
    print(
        "promotion policy or selection code changed since the retained scores"
        " were elected; electing them again"
    )
    # Exactly the verified scores: a newer evaluation with the same identity
    # (another window, or a file without a receipt) is not what was skipped to.
    verified = frozenset(score.evaluation_id for score in record.scores)
    undecided: list["UndecidedEntry"] = []
    try:
        for dataset, products in sorted(datasets.items()):
            undecided.extend(
                _promote_products(
                    config,
                    frozenset(products),
                    dict(semantics),
                    dataset_id=dataset,
                    evaluations=verified,
                    files=files,
                )
            )
    except (VerifiedScoresChangedError,) as error:  # noqa: B013 -- evaluate afresh
        print(f"retained scores cannot be elected again: {error}")
        # Classify the changed file while the record that holds its digest
        # still exists: a proven-corrupt one is quarantined now, before hours
        # of fitting, instead of crashing the fresh run's promotion scan, and
        # an unreadable one fails here, keeping the record for the retry.
        verify_retained_scores(config, record)
        return False
    record_election(config, record, election, tuple(undecided))
    return True


def _classify_unreadable_retained(
    config: Config, record: "SkipRecord", error: Exception
) -> None:
    """Verify retained files a re-election could not read, before the refit.

    The record still holds their digests: a proven-corrupt file is
    quarantined (verification returns ``None``) and the caller evaluates
    afresh; an unreadable one raises ``OSError`` and keeps the record. One
    that verifies unchanged yet would not read is a fault, never a change.
    """
    from grounded_weather_forecast.backtest.skip import (  # noqa: PLC0415
        verify_retained_scores,
    )

    if verify_retained_scores(config, record) is not None:
        raise OSError(f"retained scores verify but cannot be read: {error}") from error


def _compatible_approvals(
    config: Config,
    scope: Mapping[str, frozenset[str]],
    semantics: Mapping[str, TruthSemantics],
) -> bool:
    from grounded_weather_forecast.serve.selection import (  # noqa: PLC0415
        load_approved_selections,
    )

    approved = load_approved_selections(config, semantics=semantics)
    covered = {
        product
        for product, variable, _ in approved
        if variable in scope.get(product, ())
    }
    return covered == scope.keys()


def _promote_evaluated(
    config: Config,
    outcomes: Sequence[ProductBacktestOutcome],
    semantics: dict[str, TruthSemantics],
) -> tuple["UndecidedEntry", ...]:
    return _promote_products(
        config,
        frozenset(
            outcome.product for outcome in outcomes if outcome.status == "evaluated"
        ),
        semantics,
    )


def _promote_products(
    config: Config,
    products: frozenset[str],
    semantics: dict[str, TruthSemantics],
    *,
    dataset_id: str | None = None,
    evaluations: frozenset[str] | None = None,
    files: Mapping[Path, "FileSignature"] | None = None,
) -> tuple["UndecidedEntry", ...]:
    """Promote ``products``; what the current policy decided nothing for."""
    from grounded_weather_forecast.serve.selection import (  # noqa: PLC0415
        promote_methods,
    )

    promoted = promote_methods(
        config,
        config.dataset.dir / "scores",
        semantics=semantics,
        dataset_id=dataset_id,
        products=products,
        evaluations=evaluations,
        files=files,
    )
    for verdict in promoted.gate_verdicts:
        print(
            f"live gate {verdict.product}.{verdict.variable}.{verdict.lead_bucket}: {verdict.detail}"
        )
    if promoted.disposition == "first":
        print(
            f"approved model release: {promoted.release_id}"
            if not promoted.created
            else f"promoted model release: {promoted.release_id}"
        )
    elif promoted.disposition == "reapproval":
        print(f"reapproved model release: {promoted.release_id}")
    elif promoted.selections:
        print("retained approved selections; no new model release")
    else:
        print("no eligible model release promoted")
    return promoted.undecided


def _warn_undecided(
    config: Config,
    undecided: Sequence["UndecidedEntry"],
    semantics: Mapping[str, TruthSemantics] | None,
) -> None:
    """Every run says what the current policy decided nothing for.

    Each label names what serves its slices instead: a pin or a first
    promotion leaves no previous approval to keep (2026-12-17 review). It is
    rendered now, against the approvals now: a skip printed the labels of
    its election after another backtest had approved those slices
    (2026-12-17 review).
    """
    from grounded_weather_forecast.serve.selection import (  # noqa: PLC0415
        UndecidedSlice,
        undecided_labels,
    )

    if labels := undecided_labels(
        config, [UndecidedSlice(*entry) for entry in undecided], semantics
    ):
        print(
            "warning: the current promotion policy decided nothing for "
            f"{'; '.join(labels)}",
            file=sys.stderr,
        )


def _skip_inputs(
    config: Config,
    args: argparse.Namespace,
    methods: tuple[str, ...],
    products: Sequence[str],
    variables: Mapping[str, Sequence[VariableSpec]],
    semantics: Mapping[str, TruthSemantics],
) -> tuple[dict[str, frozenset[str]], dict[str, object] | None]:
    """The backtest's deciding inputs when ``--skip-if-truth-unchanged`` applies."""
    from grounded_weather_forecast.backtest.minutely import (  # noqa: PLC0415
        MINUTELY_SCORE_VARIABLES,
    )
    from grounded_weather_forecast.backtest.skip import (  # noqa: PLC0415
        backtest_inputs,
    )
    from grounded_weather_forecast.dataset.matrix import (  # noqa: PLC0415
        truth_column_for,
    )
    from grounded_weather_forecast.evaluation import code_identity  # noqa: PLC0415

    scope = {
        product: frozenset(variable.name for variable in selected)
        for product, selected in variables.items()
        if selected
    }
    targets = {
        product: tuple(
            truth_column_for(
                variable,
                semantics[variable.name]
                if product == "hourly"
                else TruthSemantics.INSTANTANEOUS,
            )
            for variable in variables[product]
        )
        for product in scope
    }
    if "minutely" in products:
        scope["minutely"] = frozenset(MINUTELY_SCORE_VARIABLES)
        targets["minutely"] = ()
    request = {
        "methods": sorted(methods),
        "products": list(products),
        "window": args.window,
        "semantics": {
            variable: semantics[variable].value for variable in scope.get("hourly", ())
        },
        "hourly_variables": list(_split_csv(args.hourly_variables)),
        "daily_variables": list(_split_csv(args.daily_variables)),
    }
    return scope, backtest_inputs(config, request, code_identity(), targets)


def _remember_evaluated_run(
    config: Config,
    inputs: dict[str, object],
    outcomes: Sequence[ProductBacktestOutcome],
    scope: Mapping[str, frozenset[str]],
    semantics: Mapping[str, TruthSemantics],
    undecided: tuple["UndecidedEntry", ...] = (),
) -> None:
    """Record a fully evaluated, promoted run; anything less stays retryable."""
    from grounded_weather_forecast.backtest.skip import (  # noqa: PLC0415
        record_evaluated_run,
    )

    evaluated = {
        outcome.product: Path(outcome.score_path)
        for outcome in outcomes
        if outcome.status == "evaluated" and outcome.score_path is not None
    }
    if (
        evaluated
        and evaluated.keys() == scope.keys()
        and all(o.status in {"evaluated", "not_applicable"} for o in outcomes)
        and _compatible_approvals(config, scope, semantics)
    ):
        from grounded_weather_forecast.evaluation import (  # noqa: PLC0415
            election_identity,
        )

        try:
            record_evaluated_run(
                config,
                inputs,
                evaluated,
                election=election_identity(config),
                undecided=undecided,
            )
        except (OSError,) as error:  # noqa: B013 -- evaluation and promotion already completed
            print(f"could not record backtest for reuse: {error}", file=sys.stderr)


def _evaluate_product(
    config: Config, args: argparse.Namespace, product: str, methods: tuple[str, ...]
) -> ProductBacktestOutcome:
    from grounded_weather_forecast.backtest.access import (  # noqa: PLC0415
        BacktestStorageError,
    )
    from grounded_weather_forecast.backtest.score_storage import (  # noqa: PLC0415
        ScoreCoordinationProbeError,
        ScoreCoordinationReleaseError,
        ScoreCoordinationTimeout,
        check_score_coordination,
    )

    try:
        return (
            _run_minutely_backtest(config, args)
            if product == "minutely"
            else _run_matrix_backtest(config, args, product, methods)
        )
    except (
        BacktestStorageError,
        ScoreCoordinationReleaseError,
        ScoreCoordinationTimeout,
    ):
        raise  # a failed shared directory guard is not product-local
    except Exception as exc:
        try:
            check_score_coordination(config.dataset.dir / "scores")
        except (ScoreCoordinationReleaseError,) as coordination:  # noqa: B013
            coordination.add_note(
                f"primary {product} failure: {type(exc).__name__}: {exc}"
            )
            for note in getattr(exc, "__notes__", ()):
                coordination.add_note(note)
            raise coordination from exc
        except (OSError,) as probe:  # noqa: B013 -- unknown ownership fails closed
            raise ScoreCoordinationProbeError(
                config.dataset.dir / "scores", exc, probe
            ) from probe
        detail = f"{type(exc).__name__}: {_backtest_error_detail(exc)}"
        if isinstance(exc, OSError):
            detail = (
                f"{detail}; score directory={config.dataset.dir / 'scores'}; "
                f"scratch directory={gettempdir()}"
            )
        print(f"{product}: evaluation failed: {detail}", file=sys.stderr)
        return ProductBacktestOutcome(product, "failed", error_detail=detail)


def _explain_no_folds(config: Config, matrix: pl.DataFrame, product: str) -> None:
    """A young archive produces no folds; say so instead of a bare zero."""
    issues = matrix["issue_time"]
    first, last = issues.min(), issues.max()
    epoch_us = issues.cast(pl.Int64).to_numpy()
    span_days = float(epoch_us.max() - epoch_us.min()) / 86_400_000_000.0
    needed = config.backtest.initial_train_days
    print(
        f"  {product}: no rolling-origin folds. The archive spans {span_days:.1f} "
        f"days of issue times ({first} .. {last}) but the first test origin needs "
        f"more than initial_train_days = {needed}. Keep polling, or backtest "
        f"--source synthetic against an Open-Meteo backfill."
    )


def _refresh_station_receipt(config: Config, minute: pl.DataFrame) -> None:
    """Record the newest station observation for the operator daily report."""
    from grounded_weather_forecast.storage import atomic_write_text  # noqa: PLC0415

    if minute.is_empty():
        return
    observed = minute["ts"].max()
    if isinstance(observed, datetime) and observed <= (checked := datetime.now(UTC)):
        atomic_write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "checked_at": checked.isoformat(),
                    "observed_at": observed.isoformat(),
                }
            ),
            config.artifacts_dir / "station_collection.json",
        )


def _served_verification_pending(history: Path) -> int:
    try:
        history.stat()
    except (FileNotFoundError,):  # noqa: B013 -- cold start before first predict
        print(f"served verification pending: waiting for served history at {history}")
    else:
        print(
            "served verification pending: no cohort has five matched "
            "forecasts; quality ledger unchanged"
        )
    return 0


def _cmd_import_public_forecasts(config: Config, args: argparse.Namespace) -> int:
    from grounded_weather_forecast.serve.publications import (  # noqa: PLC0415
        import_publications,
    )
    from grounded_weather_forecast.shadow_artifacts import (  # noqa: PLC0415
        timestamp,
    )

    archive = config.publication_archive
    if archive is None:
        print("public forecast import requires [reports.publication]", file=sys.stderr)
        return 2
    try:
        counts = import_publications(
            archive,
            args.public_repo,
            args.push_log,
            timestamp(args.since),
            timestamp(args.until),
            dry_run=args.dry_run,
        )
    except (OSError, ValueError) as error:
        print(f"public forecast import failed: {error}", file=sys.stderr)
        return 1
    action = (
        "public forecast import dry run" if args.dry_run else "public forecast import"
    )
    print(
        f"{action}: "
        + ", ".join(
            f"{counts[key]} {key}"
            for key in ("accepted", "duplicate", "missing", "rejected")
        )
    )
    return int(bool(counts["missing"] or counts["rejected"]))


def _cmd_verify_attribution(config: Config, forecast_path: Path) -> int:
    """Each approved slice attributed or overridden by name; history by this build."""
    import polars as pl  # noqa: PLC0415

    from grounded_weather_forecast.evaluation import serving_identity  # noqa: PLC0415
    from grounded_weather_forecast.serve.attribution import (  # noqa: PLC0415
        approved_slices,
        attribution_report,
        history_attribution,
        report_lines,
        served_pins,
    )
    from grounded_weather_forecast.serve.history import (  # noqa: PLC0415
        validate_forecast_values,
    )
    from grounded_weather_forecast.serve.schema import Forecast  # noqa: PLC0415

    try:
        forecast = Forecast.from_json(forecast_path.read_text(encoding="utf-8"))
        # A point with ``values: null`` parsed, then escaped as a traceback
        # from the report (2026-12-17 review).
        validate_forecast_values(forecast)
        inventory = approved_slices(config)
        history = history_attribution(
            config.predict.history_path, forecast, serving_identity()
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        pl.exceptions.PolarsError,
    ) as error:
        print(
            f"verify-attribution: cannot check {forecast_path}: "
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1
    report = attribution_report(
        forecast,
        inventory.release_id,
        inventory.slices,
        history,
        approval_issues=inventory.issues,
        pins=served_pins(config),
    )
    for line in report_lines(report):
        print(line)
    if problems := report.problems:
        print(f"verify-attribution: {len(problems)} problem(s)", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    print(
        "verify-attribution: every approved slice is served and attributed or"
        " overridden by name, and this build appended the issue's history rows"
    )
    return 0


def _cmd_verify_served(config: Config, *, now: datetime | None = None) -> int:
    import sqlite3  # noqa: PLC0415

    from filelock import Timeout  # noqa: PLC0415

    from grounded_weather_forecast.dataset.matrix import build_truth  # noqa: PLC0415
    from grounded_weather_forecast.reports.evidence import (  # noqa: PLC0415
        SERVED_QUALITY_LEDGER,
        ledger_path,
        record_served_quality,
    )
    from grounded_weather_forecast.reports.public_ranges import (  # noqa: PLC0415
        public_interval_summary,
    )
    from grounded_weather_forecast.reports.served_intervals import (  # noqa: PLC0415
        release_first_issues,
        served_interval_summary,
        summary_lines,
        write_served_interval_report,
    )
    from grounded_weather_forecast.reports.verification import (  # noqa: PLC0415
        cohort_quality,
        scored_history,
    )
    from grounded_weather_forecast.serve.history import load_history  # noqa: PLC0415

    history = config.predict.history_path
    now = now or datetime.now(UTC)
    try:
        minute, hourly, daily = build_truth(config)
        _refresh_station_receipt(config, minute)
        source = load_history(history)
        scored = scored_history(
            history,
            hourly,
            minute,
            daily,
            timezone=config.station.timezone,
            history=source,
        )
        served = cohort_quality(scored)
        added = record_served_quality(config, served, now=now)
        intervals = served_interval_summary(
            scored, now=now, first_issues=release_first_issues(source, now)
        )
        public = None
        if (archive := config.publication_archive) is not None:
            public, rejected, index_error = public_interval_summary(
                archive, hourly, timezone=config.station.timezone, now=now
            )
            for observation in rejected:
                print(
                    f"public forecast evidence skipped: {observation}", file=sys.stderr
                )
            if index_error is not None:
                print(
                    f"public forecast index not updated: {index_error}",
                    file=sys.stderr,
                )
        report = write_served_interval_report(config.reports_dir, intervals, public)
    except (Timeout,) as exc:  # noqa: B013 -- distinguish lock contention from I/O
        print(f"served verification busy: {exc}", file=sys.stderr)
        return EXIT_CONTENTION
    except (OSError, ValueError, sqlite3.Error, pl.exceptions.PolarsError) as exc:
        print(f"served verification failed: {exc}", file=sys.stderr)
        return 1
    if served.is_empty():
        _served_verification_pending(history)
    else:
        print(
            f"verified {served.height} served cohorts "
            f"({served['n'].sum()} matched forecasts), added {added} new cohorts to "
            f"{ledger_path(config, SERVED_QUALITY_LEDGER)}"
        )
    for line in summary_lines(intervals):
        print(line)
    if public is not None and not public.is_empty:
        for line in summary_lines(public, label="confirmed Open Sun"):
            print(line)
    else:
        print("confirmed Open Sun interval coverage pending")
    print(f"wrote {report}")
    return 0


def _report_verified_history(config: Config) -> pl.DataFrame | None:
    import sqlite3  # noqa: PLC0415

    from grounded_weather_forecast.dataset.matrix import build_truth  # noqa: PLC0415
    from grounded_weather_forecast.reports.verification import (  # noqa: PLC0415
        verify_history,
    )

    try:
        minute, hourly, daily = build_truth(config)
        return verify_history(
            config.predict.history_path,
            hourly,
            minute,
            daily,
            timezone=config.station.timezone,
        )
    except (OSError, ValueError, sqlite3.Error, pl.exceptions.PolarsError) as exc:
        print(f"self-verification skipped: {exc}")
        return None


def _report_file_comparison(
    live: pl.DataFrame, product: str, board: pl.DataFrame
) -> pl.DataFrame | None:
    from grounded_weather_forecast.reports.verification import (  # noqa: PLC0415
        compare_to_backtest,
    )

    try:
        cohort = live if live.is_empty() else live.filter(pl.col("product") == product)
        return compare_to_backtest(cohort, board)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        print(f"self-verification skipped: {exc}")
        return None


def _add_report_live_scores(
    catalog: "ServedComparisonCatalog", product: str, scores: pl.DataFrame, path: Path
) -> None:
    from grounded_weather_forecast.reports.served_comparison import (  # noqa: PLC0415
        InvalidScoreComparisonError,
    )

    stem = f"scores_{product}_live"
    try:
        catalog.add_live_scores(
            product,
            scores,
            allow_unidentified_legacy=path.stem
            in {stem, f"{stem}_expanding", f"{stem}_rolling"},
        )
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        reason = (
            "comparison metadata is incomplete or invalid"
            if isinstance(exc, InvalidScoreComparisonError)
            else "comparison aggregation failed"
        )
        catalog.mark_incomplete(product, path.name, reason)
        print(
            f"warning: served-quality comparison skipped for {path}: {exc}",
            file=sys.stderr,
        )


def _read_report_score_board(
    path: Path,
    references: tuple[str, ...],
    catalog: "ServedComparisonCatalog",
    read_failures: list[str],
    invalid_boards: list[str],
) -> tuple[str, bool, pl.DataFrame, pl.DataFrame] | None:
    from grounded_weather_forecast.backtest.scores import load_scores  # noqa: PLC0415
    from grounded_weather_forecast.contracts import (  # noqa: PLC0415
        MixedProvenanceError,
    )
    from grounded_weather_forecast.reports.leaderboard import (  # noqa: PLC0415
        InvalidScoreBoardError,
        leaderboard,
    )
    from grounded_weather_forecast.reports.score_quantiles import (  # noqa: PLC0415
        InvalidScoreQuantilesError,
    )

    parts = path.stem.split("_", maxsplit=3)
    product = parts[1]
    filename_is_live = len(parts) >= 3 and parts[2] == "live"
    live_candidate = filename_is_live and product in {"hourly", "daily", "minutely"}
    try:
        scores = load_scores(path, compact=True, fill_missing_overflow=False)
    except (FileNotFoundError,):  # noqa: B013 -- deleted outside the pipeline lock
        reason = detail = "deleted since listing"
    except (OSError, MixedProvenanceError, pl.exceptions.PolarsError) as exc:
        reason = "could not read score file"
        detail = f"{reason}: {exc}"
        read_failures.append(path.name)
    else:
        # Only empty boards use the filename to establish provenance.
        is_live = (
            filename_is_live
            if scores.is_empty()
            else set(scores["source_kind"].unique()) == {"live"}
        )
        live_candidate = is_live
        try:
            board = leaderboard(scores, references=references)
        except (
            InvalidScoreBoardError,
            InvalidScoreQuantilesError,
            pl.exceptions.PolarsError,
        ) as exc:
            reason = "invalid score board"
            detail = f"{reason}: {exc}"
            invalid_boards.append(path.name)
        else:
            return product, is_live, scores, board
    print(f"skipping {path.name}: {detail}", file=sys.stderr)
    if live_candidate:
        catalog.mark_incomplete(product, path.name, reason)
    return None


def _report_recalibration(path: Path, scores: pl.DataFrame) -> pl.DataFrame | None:
    from grounded_weather_forecast.reports.recalibration import (  # noqa: PLC0415
        recalibration_report,
    )

    try:
        return recalibration_report(scores)
    except (TypeError, ValueError, pl.exceptions.PolarsError) as exc:
        print(f"recalibration failed for {path.name}: {exc}", file=sys.stderr)
        return None


def _record_report_served_quality(
    config: Config,
    served: pl.DataFrame,
    catalog: "ServedComparisonCatalog",
    now: datetime,
) -> None:
    from filelock import Timeout  # noqa: PLC0415

    from grounded_weather_forecast.reports.evidence import (  # noqa: PLC0415
        SERVED_QUALITY_LEDGER,
        ledger_path,
        record_served_quality,
    )

    try:
        record_served_quality(config, catalog.compare(config, served, now), now=now)
    except (Timeout, OSError, ValueError, pl.exceptions.PolarsError) as exc:
        path = ledger_path(config, SERVED_QUALITY_LEDGER)
        print(
            f"warning: could not record served quality in {path}: {exc}",
            file=sys.stderr,
        )


def _report_matrix_evidence(config: Config, written: list[Path]) -> None:
    from grounded_weather_forecast.contracts import hourly_variable  # noqa: PLC0415
    from grounded_weather_forecast.reports.correlation import (  # noqa: PLC0415
        error_correlation,
    )
    from grounded_weather_forecast.reports.render import (  # noqa: PLC0415
        print_summary,
        write_markdown_report,
    )

    matrix_file = _live_hourly_matrix_path(config)
    if matrix_file.exists():
        matrix = pl.read_parquet(matrix_file, glob=False)
        if not matrix.is_empty():
            from grounded_weather_forecast.reports.drift import (  # noqa: PLC0415
                drift_report,
                write_drift_artifact,
            )

            truth_qc_payload: dict[str, object] | None = None
            truth_qc_path = config.artifacts_dir / "truth_qc.json"
            if truth_qc_path.exists():
                import json  # noqa: PLC0415

                try:
                    truth_qc_payload = json.loads(
                        truth_qc_path.read_text(encoding="utf-8")
                    )
                except (OSError, ValueError):
                    truth_qc_payload = None
            alarms = drift_report(
                matrix,
                HOURLY_VARIABLES,
                truth_qc_payload,
                timezone=config.station.timezone,
            )
            write_drift_artifact(alarms, config.artifacts_dir / "drift.json")
            if alarms.is_empty():
                print("drift: no alarms")
            else:
                print_summary("drift alarms", alarms)
            written.append(
                write_markdown_report(
                    config.reports_dir,
                    "drift",
                    "Provider drift alarms (consensus + residual tiers)",
                    [("Alarms", alarms)],
                )
            )
            correlation = error_correlation(
                matrix, hourly_variable("temp_c"), TruthSemantics.INSTANTANEOUS
            )
            written.append(
                write_markdown_report(
                    config.reports_dir,
                    "correlation_temp_c",
                    "Provider error correlation (temp_c)",
                    [("Pearson correlation of forecast errors", correlation)],
                )
            )


def _write_report_board(
    config: Config,
    stem: str,
    board: pl.DataFrame,
    winners: pl.DataFrame,
    approvals: "ApprovalReport | None",
    supplemental: list[tuple[str, pl.DataFrame]],
) -> Path:
    from grounded_weather_forecast.reports.approval_report import (  # noqa: PLC0415
        approved_board_scores,
        approved_gaps,
        gate_results,
    )
    from grounded_weather_forecast.reports.leaderboard import (  # noqa: PLC0415
        aggregate_leaderboard,
    )
    from grounded_weather_forecast.reports.render import (  # noqa: PLC0415
        print_summary,
        write_markdown_report,
    )

    scores = (
        approved_board_scores(board, approvals.methods)
        if approvals is not None
        else None
    )
    results = gate_results(winners, scores)
    sections = [
        ("Per-slice leaderboard", board),
        (
            "Aggregate (n-weighted MAE, overflow rows unranked)",
            aggregate_leaderboard(board),
        ),
        ("Per-slice gate results", results),
    ]
    gaps = pl.DataFrame()
    if approvals is not None and scores is not None:
        threshold = config.promotion.report_gap_threshold
        heading = f"Approved-method backtest gaps (above {threshold:.0%})"
        sections.append(
            (
                "Approval lookup",
                pl.DataFrame(
                    {
                        "requested_truth_semantics": [approvals.semantics_flag],
                    }
                ),
            )
        )
        if (fault := approvals.fault) is not None:
            sections.append((heading, pl.DataFrame({"status": [fault.message()]})))
        else:
            gaps = approved_gaps(scores, threshold)
            sections.append((heading, gaps))
    report_name = stem.replace("scores_", "leaderboard_")
    path = write_markdown_report(
        config.reports_dir, report_name, report_name, [*sections, *supplemental]
    )
    print_summary(f"gate results ({stem})", results)
    if not gaps.is_empty():
        print_summary(f"approved-method backtest gaps ({stem})", gaps)
    return path


def _report_approvals(
    config: Config, now: datetime, semantics_flag: str
) -> "ApprovalReport":
    from grounded_weather_forecast.reports.approval_report import (  # noqa: PLC0415
        approval_report,
    )
    from grounded_weather_forecast.serve.approvals import (  # noqa: PLC0415
        read_approval_snapshot,
    )

    approvals = approval_report(
        config,
        read_approval_snapshot(
            config.artifacts_dir / "releases", as_of=now, mode="current"
        ),
        semantics_flag=semantics_flag,
    )
    if approvals.fault is not None:
        print(f"warning: {approvals.fault.message()}", file=sys.stderr)
    return approvals


def _report_eprocess_store(
    config: Config,
    product: str,
    stores: "dict[str, EProcessStore]",
    scores: pl.DataFrame,
) -> "EProcessStore":
    """A live board's e-process store, detached unless its evidence is current.

    Compared, never banked: obsolete evidence must not seed the store kept
    under the current identity.
    """
    from grounded_weather_forecast.reports.eprocess import (  # noqa: PLC0415
        evidence_matches,
        product_eprocess_store,
    )

    store = product_eprocess_store(config, product, stores)
    return store if evidence_matches(config, scores) else store.detached()


def _bank_eprocess_wealth(config: Config, product: str, store: "EProcessStore") -> None:
    """Persist and record the wealth ``report`` just advanced, if it may."""
    from grounded_weather_forecast.reports import evidence  # noqa: PLC0415

    if store.writable:
        store.save()
        evidence.record_eprocess_wealth(config, product, store)


def _cmd_report(config: Config, *, semantics_flag: str = "auto") -> int:
    from grounded_weather_forecast.dashboard import write_dashboard  # noqa: PLC0415
    from grounded_weather_forecast.dashboard.score_summary import (  # noqa: PLC0415
        ScoreSummary,
        summarize_scores,
    )
    from grounded_weather_forecast.reports import (  # noqa: PLC0415
        evidence,
        operations,
    )
    from grounded_weather_forecast.reports.eprocess import (  # noqa: PLC0415
        promotion_comparison,
    )
    from grounded_weather_forecast.reports.leaderboard import (  # noqa: PLC0415
        bh_adjusted,
        ebh_adjusted,
        slice_winners,
        union_references,
    )
    from grounded_weather_forecast.reports.served_comparison import (  # noqa: PLC0415
        ServedComparisonCatalog,
    )
    from grounded_weather_forecast.reports.winner_curse import (  # noqa: PLC0415
        winner_curse_adjusted,
    )

    now = datetime.now(tz=UTC)
    scores_dir = config.dataset.dir / "scores"
    score_files = sorted(scores_dir.glob("scores_*.parquet"))
    summaries: dict[str, ScoreSummary] | None = (
        None if config.promotion.rule == "seq_mcs" else {}
    )
    approvals = _report_approvals(config, now, semantics_flag)
    if not score_files:
        print(f"no scores found in {scores_dir}; run backtest first")
        _report_pipeline_health(config, [], [])
        path = write_dashboard(config, score_summaries=summaries, approvals=approvals)
        print(f"wrote {path}")
        return 1
    written: list[Path] = []
    score_read_failures: list[str] = []
    invalid_score_boards: list[str] = []
    recalibration_failures: list[str] = []
    catalog_rows: list[dict[str, object]] = []
    references = union_references(config.promotion)
    eprocess_stores: "dict[str, EProcessStore]" = {}
    comparisons = ServedComparisonCatalog()
    live: pl.DataFrame | None = None
    history_checked = False
    for path in score_files:
        loaded = _read_report_score_board(
            path, references, comparisons, score_read_failures, invalid_score_boards
        )
        if loaded is None:
            continue
        product, is_live, scores, raw_board = loaded
        del loaded
        catalog_rows.append(operations.evaluation_catalog_row(path, scores))
        board = bh_adjusted(raw_board)
        evidence.record_quality(config, scores, board, now=now)
        eprocess_store = (
            _report_eprocess_store(config, product, eprocess_stores, scores)
            if is_live
            else None
        )
        live_sections: list[tuple[str, pl.DataFrame]] = []
        if eprocess_store is not None:
            # Both promotion rules run every report so the operator can watch
            # them disagree before switching [promotion].rule; this is also
            # the single writer that persists the e-process wealth.
            comparison = promotion_comparison(
                board,
                scores,
                alpha=config.promotion.alpha,
                promotion=config.promotion,
                store=eprocess_store,
            )
            _bank_eprocess_wealth(config, product, eprocess_store)
            # e-BH reads the wealth just banked: the mutually exclusive
            # multiplicity correction beside the DM p-value BH family.
            board = ebh_adjusted(board, eprocess_store, alpha=config.promotion.alpha)
            recalib = _report_recalibration(path, scores)
            evidence.record_verdicts(
                config,
                product,
                scores,
                recalib,
                comparison,
                board=board,
                alpha=config.promotion.alpha,
            )
            live_sections = [
                ("Promotion rule comparison (mcs vs seq_mcs)", comparison),
            ]
            if recalib is None:
                recalibration_failures.append(path.name)
            else:
                live_sections.append(
                    (
                        "Quantile recalibration (offline holdout: raw vs pit vs cqr)",
                        recalib,
                    )
                )
        winners = slice_winners(
            board,
            scores=scores,
            rule=config.promotion.rule,
            alpha=config.promotion.alpha,
            promotion=config.promotion,
            eprocess_store=eprocess_store,
        )
        # Two curse-corrected estimates beside every argmin-selected winner
        # mae; report-layer only, same convention as bh/ebh_adjusted.
        winners = winner_curse_adjusted(winners, scores, promotion=config.promotion)
        if summaries is not None:
            summaries[path.stem] = summarize_scores(
                config,
                path.stem,
                scores,
                eprocess_stores,
                board=raw_board,
                winners=winners,
            )
        if is_live:
            evidence.record_winner_curse(config, product, scores, winners)
            evidence.record_nbm_benchmark(config, product, scores, board)
            if not history_checked:
                history_checked = True
                if config.predict.history_path.exists():
                    live = _report_verified_history(config)
            if live is not None:
                comparison = _report_file_comparison(live, product, board)
                if comparison is not None:
                    live_sections.append(
                        ("Self-verification (served vs realized)", comparison)
                    )
                if not live.is_empty():
                    _add_report_live_scores(comparisons, product, scores, path)
        written.append(
            _write_report_board(
                config,
                path.stem,
                board,
                winners,
                approvals if is_live else None,
                live_sections,
            )
        )
        del scores
    if (
        not history_checked
        and comparisons.failures
        and config.predict.history_path.exists()
    ):
        live = _report_verified_history(config)
    if live is not None and not live.is_empty():
        _record_report_served_quality(config, live, comparisons, now)
    _report_matrix_evidence(config, written)
    _report_evidence_tail(config, written)
    _report_pipeline_health(config, written, catalog_rows)
    written.append(
        write_dashboard(
            config,
            score_summaries=summaries,
            score_read_failures=tuple(score_read_failures),
            invalid_score_boards=tuple(invalid_score_boards),
            recalibration_failures=tuple(recalibration_failures),
            served_comparison_failures=tuple(comparisons.failures),
            approvals=approvals,
        )
    )
    for path in written:
        print(f"wrote {path}")
    return (
        1
        if score_read_failures
        or invalid_score_boards
        or recalibration_failures
        or approvals.fault is not None
        or not catalog_rows
        else 0
    )


def _report_evidence_tail(config: Config, written: list[Path]) -> None:
    """Release-level history: the churn markdown and the quality delta line."""
    from grounded_weather_forecast.reports import evidence  # noqa: PLC0415
    from grounded_weather_forecast.reports.render import (  # noqa: PLC0415
        print_summary,
        write_markdown_report,
    )

    churn = evidence.record_selection_churn(config)
    if churn.is_empty():
        print("selection churn: fewer than two releases, nothing to compare")
    else:
        changed = churn.filter(pl.col("changed"))
        written.append(
            write_markdown_report(
                config.reports_dir,
                "selection_churn",
                "Selection churn (vs previous release)",
                [("Changed slices", changed), ("All slices", churn)],
            )
        )
        print_summary("selection churn (vs previous release)", changed)
    if (line := evidence.quality_delta_line(config)) is not None:
        print(line)
    if (line := evidence.nbm_benchmark_line(config)) is not None:
        print(line)


def _report_pipeline_health(
    config: Config, written: list[Path], catalog_rows: list[dict[str, object]]
) -> None:
    """Operational evidence: append the edge ledgers and print the alarms."""
    from grounded_weather_forecast import runs  # noqa: PLC0415
    from grounded_weather_forecast.reports import operations  # noqa: PLC0415
    from grounded_weather_forecast.reports.render import (  # noqa: PLC0415
        write_markdown_report,
    )
    from grounded_weather_forecast.retention_status import (  # noqa: PLC0415
        retention_status,
    )

    runs_frame = runs.load_runs(runs.runs_path(config))
    verification = retention_status(runs_frame, as_of=datetime.now(UTC))
    health = operations.record_operations(
        config,
        runs_frame=runs_frame,
        catalog_rows=catalog_rows,
    )
    if health.alarms:
        print(f"PIPELINE ALARMS: {'; '.join(health.alarms)}")
    else:
        print("pipeline health: OK")
    for note in health.contractions:
        print(f"provider contraction: {note}")
    if not health.changes.is_empty():
        for row in health.changes.iter_rows(named=True):
            detail = f" ({row['detail']})" if row["detail"] else ""
            print(
                f"identity change: {row['kind']} "
                f"{row['from_value']} -> {row['to_value']}{detail}"
            )
    written.append(
        write_markdown_report(
            config.reports_dir,
            "pipeline_health",
            "Pipeline health (freshness, providers, build funnel, changes)",
            [
                ("End-to-end freshness (24h window)", health.freshness),
                ("Provider health (24h window)", health.provider_health),
                (
                    "Build funnel (collector -> long -> matrix, trailing 14d;"
                    " lead units: hours for hourly rows, days for daily)",
                    health.funnel,
                ),
                ("Identity changes since last report", health.changes),
                ("Evaluations cataloged this report", health.catalog),
                (
                    "Latest pruning verification (recorded result)",
                    verification.frame(
                        path_label=lambda value: artifact_label(Path(value), config),
                        audit_path_label=lambda value: audit_label(value, config),
                    ),
                ),
            ],
        )
    )


def _print_cleanup(scores: Path, result: "ScoreTempCleanup") -> None:
    """Stages a reclamation deleted, then why it left any others."""
    _print_score_temporaries(scores, result.deleted, result.freed_mb)
    for note in result.skipped:
        print(f"skipped {note}")


def _print_score_temporaries(
    scores: Path, paths: tuple[Path, ...], freed_mb: float, *, dry_run: bool = False
) -> None:
    verb = "would delete" if dry_run else "deleted"
    has_receipt_stages = False
    for path in paths:
        if path.parent == scores:
            print(f"{verb} abandoned temporary {path.name}")
        else:
            has_receipt_stages = True
            print(
                f"{verb} abandoned historical receipt stage {path.relative_to(scores)}"
            )
    if paths:
        label = "temporary files" if has_receipt_stages else "score temporary files"
        print(f"{verb} {len(paths)} abandoned {label} ({freed_mb:.1f} MB)")


def _cmd_prune_scores(config: Config, args: argparse.Namespace) -> int | CommandOutcome:
    from grounded_weather_forecast.reports.operations import (  # noqa: PLC0415
        prune_scores_files,
    )

    result = prune_scores_files(config, dry_run=args.dry_run)
    diagnostics = result.verification.diagnostics() + result.audit_cleanup_diagnostics
    verb = "would delete" if args.dry_run else "deleted"
    for path in result.deleted:
        print(f"{verb} {path.name}")
    for note in result.skipped:
        if note not in result.protection_skipped:
            print(f"skipped {note}")
    print(result.audit_cleanup.summary())
    check = result.verification
    for issue in check.sample_issues():
        print(issue_label(issue, config))
    if check.issue_count is not None and check.total:
        print(
            f"score protection could not be verified; protection suspended: {check.total} issues; {check.omitted} omitted from samples; audit: {audit_label(check.audit_path, config) if check.audit_path else chr(8212)}"
        )
    if check.audit_candidate_path:
        print(f"unconfirmed audit: {audit_label(check.audit_candidate_path, config)}")
    if check.audit_error:
        print(check.audit_explanation())
    print(
        f"{verb} {len(result.deleted)} scores files ({result.freed_mb:.1f} MB), "
        f"kept {len(result.kept)}"
    )
    _print_score_temporaries(
        config.dataset.dir / "scores",
        result.temporary_deleted,
        result.temporary_freed_mb,
        dry_run=args.dry_run,
    )
    if result.coordination_release_failure is not None:
        detail = result.coordination_release_failure.diagnostic()
        print(detail, file=sys.stderr)
        return CommandOutcome(1, "score_coordination_release", detail, diagnostics)
    return CommandOutcome(diagnostics=diagnostics)


def _run_pipeline_steps(
    config: Config,
    args: argparse.Namespace,
    steps: tuple[tuple[str, Callable[[], int | CommandOutcome]], ...],
    *,
    backtest_args: argparse.Namespace | None = None,
    continue_on_failure: frozenset[str] = frozenset(),
    continue_on_failure_kinds: frozenset[str] = frozenset(),
    stage_args: Mapping[str, argparse.Namespace] | None = None,
    tolerate_pending: bool = False,
) -> CommandOutcome:
    first_failure: CommandOutcome | None = None
    pending = False
    for name, step in steps:
        fallback = (
            backtest_args
            if name.startswith("backtest") and backtest_args is not None
            else args
        )
        record_args = (stage_args or {}).get(name, fallback)
        print(f"pipeline step: {name}")
        started_at = datetime.now(tz=UTC)
        with diagnostic_progress() as progress:
            result: CommandOutcome | None = None
            stage_error: BaseException | None = None
            try:
                result = CommandOutcome.normalize(step())
            except (BaseException,) as exc:  # noqa: B013 -- capture cancellation without handling it
                stage_error = exc
                raise
            finally:
                stage = argparse.Namespace(
                    **{
                        key: value
                        for key, value in vars(record_args).items()
                        if not key.startswith("_")
                    }
                )
                stage.command = name.split()[0]
                _record_run(
                    config,
                    stage,
                    started_at=started_at,
                    exit_code=result.exit_code if result is not None else None,
                    record_kind="stage",
                    parent_run_id=_parent_run_id(args),
                    failure_kind=result.failure_kind if result is not None else None,
                    error_detail=result.error_detail if result is not None else None,
                    diagnostics=result.diagnostics if result is not None else (),
                    captured_diagnostics=tuple(progress),
                    error=stage_error,
                )
        if (
            tolerate_pending
            and name.startswith("backtest")
            and result.exit_code == EXIT_NO_FOLDS
            and result.failure_kind == "no_folds"
        ):
            pending = True
            print(f"pipeline pending: {name}; continuing diagnostics")
            continue
        if result.exit_code:
            first_failure = result if result.invalid else first_failure or result
            if not result.invalid and (
                name in continue_on_failure
                or result.failure_kind in continue_on_failure_kinds
            ):
                print(
                    f"pipeline continuing: {name} exited {result.exit_code}; remaining outputs will run, but the pipeline will return failure",
                    file=sys.stderr,
                )
                continue
            print(
                f"pipeline stopped: {name} exited {result.exit_code}", file=sys.stderr
            )
            return first_failure
    return first_failure or CommandOutcome(0, "no_folds" if pending else None)


def _maintain_stage_args(args: argparse.Namespace) -> dict[str, argparse.Namespace]:
    """Each maintain stage's arguments, as its standalone command records them.

    A stage row then has the same work key (``run_health.work_key``) as a
    standalone run of the same work, so either can supersede the other's
    crashed start. Maintain's own ``truth_qc_days`` belongs to truth-qc
    alone.
    """
    public = {key: value for key, value in vars(args).items() if key != "truth_qc_days"}
    return {
        "build-dataset": argparse.Namespace(),
        "backtest --source live": argparse.Namespace(**public),
        "truth-qc": argparse.Namespace(days=args.truth_qc_days),
        "report": argparse.Namespace(semantics=args.semantics),
    }


def _cmd_maintain(config: Config, args: argparse.Namespace) -> CommandOutcome:
    stage_args = _maintain_stage_args(args)
    return _run_pipeline_steps(
        config,
        args,
        (
            ("build-dataset", lambda: _cmd_build_dataset(config)),
            ("backtest --source live", lambda: _cmd_backtest(config, args)),
            ("truth-qc", lambda: _cmd_truth_qc(config, stage_args["truth-qc"])),
            ("report", lambda: _cmd_report(config, semantics_flag=args.semantics)),
        ),
        continue_on_failure=frozenset({"truth-qc"}),
        continue_on_failure_kinds=PROMOTION_ONLY_FAILURE_KINDS,
        stage_args=stage_args,
        tolerate_pending=True,
    )


def _recovery_backtest_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        methods=args.methods,
        hourly_variables=HOURLY_DEFAULT_VARIABLES,
        daily_variables=DAILY_DEFAULT_VARIABLES,
        products="hourly,daily,minutely",
        window=args.window,
        source="live",
        semantics=args.semantics,
    )


def _recovery_needed(config: Config, semantics: str = "auto") -> bool:
    """Re-run serving; valid selections can still yield no served release id."""
    from grounded_weather_forecast.serve.dataset_snapshot import (  # noqa: PLC0415
        DatasetIntegrityError,
    )
    from grounded_weather_forecast.serve.predict import (  # noqa: PLC0415
        NoForecastDataError,
        UnsupportedMethodError,
    )

    try:
        document = _forecast_document(
            config,
            method="auto",
            semantics_flag=semantics,
            now=None,
            lock_timeout=-1,
        )
    except (
        NoForecastDataError,
        UnsupportedMethodError,
        DatasetIntegrityError,
        pl.exceptions.PolarsError,
        OSError,
        ValueError,
    ):
        return True
    return document.status == "degraded"


def _cmd_recover(config: Config, args: argparse.Namespace) -> int | CommandOutcome:
    from filelock import FileLock, Timeout  # noqa: PLC0415

    from grounded_weather_forecast.storage import pipeline_lock  # noqa: PLC0415

    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    try:
        with (
            FileLock(config.artifacts_dir / "auto-restore.lock", timeout=0),
            pipeline_lock(config.dataset.dir, timeout=-1),
        ):
            if not _recovery_needed(config, args.semantics):
                print("recovery no longer needed")
                return 0
            backtest_args = _recovery_backtest_args(args)
            return _run_pipeline_steps(
                config,
                args,
                (
                    ("build-dataset", lambda: _cmd_build_dataset(config)),
                    (
                        "backtest --source live",
                        lambda: _cmd_backtest(config, backtest_args),
                    ),
                    (
                        "report",
                        lambda: _cmd_report(config, semantics_flag=args.semantics),
                    ),
                ),
                backtest_args=backtest_args,
            )
    except Timeout:
        print("another automatic recovery is already running", file=sys.stderr)
        return EXIT_CONTENTION


# Commands that mutate or bulk-read the scores directory and its artifacts.
# `predict` is excluded: serving must never block behind an hour-long report.
# `ingest-ensembles` and `ingest-neighbors` are excluded: their stores have
# their own sidecar locks and atomic replaces, and the coarse lock would make a
# launchd fire lose an API snapshot whenever the maintain chain is running.
# `verify-served` reads station/history snapshots and uses the quality ledger's
# own lock; it neither reads nor mutates backtest scores or model approvals.
_LOCKED_COMMANDS = frozenset(
    {
        "build-dataset",
        "backtest",
        "maintain",
        "report",
        "alignment",
        "backfill",
        "truth-qc",
        "prune-scores",
    }
)
# EX_TEMPFAIL: lets the runs ledger and scheduler scripts tell lock
# contention apart from a genuine command failure (1) or config error (2).


def _dispatch(
    config: Config, args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int | CommandOutcome:
    if args.command not in _LOCKED_COMMANDS:
        return _run_command(config, args, parser)
    from filelock import Timeout  # noqa: PLC0415

    from grounded_weather_forecast.storage import pipeline_lock  # noqa: PLC0415

    try:
        timeout = -1 if args.command == "maintain" else None
        with pipeline_lock(config.dataset.dir, timeout=timeout):
            return _run_command(config, args, parser)
    except Timeout:
        print(
            "another pipeline command is running "
            f"(lock: {config.dataset.dir / 'pipeline.lock'}); "
            "try again once it finishes",
            file=sys.stderr,
        )
        return EXIT_CONTENTION


def _run_command(
    config: Config, args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int | CommandOutcome:
    match args.command:
        case "qc":
            return _cmd_qc(config)
        case "build-dataset":
            return _cmd_build_dataset(config)
        case "backtest":
            return _cmd_backtest(config, args)
        case "maintain":
            return _cmd_maintain(config, args)
        case "report":
            return _cmd_report(config, semantics_flag=args.semantics)
        case "verify-served":
            return _cmd_verify_served(config)
        case "alignment":
            return _cmd_alignment(config)
        case "backfill":
            return _cmd_backfill(config, args)
        case "ingest-ensembles":
            return _cmd_ingest_ensembles(config, args)
        case "ingest-neighbors":
            return _cmd_ingest_neighbors(config)
        case "truth-qc":
            return _cmd_truth_qc(config, args)
        case "predict":
            return _cmd_predict(config, args)
        case "publish":
            return _cmd_publish(config, args)
        case "recover":
            return _cmd_recover(config, args)
        case "prune-scores":
            return _cmd_prune_scores(config, args)
        case _:  # pragma: no cover - argparse enforces the choices
            parser.print_help()
            return 2


def _args_summary(args: argparse.Namespace) -> str:
    import json  # noqa: PLC0415

    summary = {
        key: str(value) if isinstance(value, (Path, date, datetime)) else value
        for key, value in vars(args).items()
        if key not in {"command", "config"}
        and not key.startswith("_")
        and value is not None
    }
    return json.dumps(summary, sort_keys=True)


def _parent_run_id(args: argparse.Namespace) -> str | None:
    started_at = getattr(args, "_run_started_at", None)
    if started_at is None:
        return None
    from grounded_weather_forecast.runs import run_id_for  # noqa: PLC0415

    return run_id_for(args.command, started_at)


def _record_run(
    config: Config,
    args: argparse.Namespace,
    *,
    started_at: datetime,
    exit_code: int | None,
    record_kind: str = "invocation",
    parent_run_id: str | None = None,
    failure_kind: str | None = None,
    error_detail: str | None = None,
    diagnostics: tuple[ComponentDiagnostic, ...] = (),
    captured_diagnostics: tuple[ComponentDiagnostic, ...] = (),
    error: BaseException | None = None,
) -> None:
    """Append this invocation to the run ledger; never raises."""
    try:
        # Inside the try: this runs from a `finally`, so an import failure
        # escaping here would replace the real command's result or exception.
        from grounded_weather_forecast import runs  # noqa: PLC0415
        from grounded_weather_forecast.evaluation import (  # noqa: PLC0415
            config_fingerprint,
            dataset_fingerprint,
        )

        outcome = CommandOutcome.normalize(
            CommandOutcome(
                exit_code if exit_code is not None else 0,
                failure_kind,
                error_detail,
                diagnostics,
            )
        )
        exit_code = outcome.exit_code if exit_code is not None else None
        diagnostics = outcome.diagnostics
        failure_kind, error_detail = outcome.failure_kind, outcome.error_detail
        if error is not None:
            try:
                error_detail = actual_string(str(error))
            except (Exception,):  # noqa: B013 -- retain the original exception type
                diagnostics += (invalid_metadata("error_detail", error),)
                error_detail = None
        try:
            diagnostic_json = failure_details_json(
                merge_diagnostics(captured_diagnostics, diagnostics)
            )
        except (Exception,):  # noqa: B013 -- optional evidence cannot erase a core row
            diagnostic_json = (
                '[{"stage":"diagnostic_metadata","exit_code":0,'
                '"failure_kind":"invalid_diagnostic_metadata",'
                '"detail":"Optional diagnostic evidence could not be processed."}]'
            )
        dataset_print, config_print = _ledger_fingerprints(
            config, dataset_fingerprint, config_fingerprint
        )
        record = runs.RunRecord(
            run_id=runs.run_id_for(args.command, started_at),
            command=args.command,
            args_json=_args_summary(args),
            started_at=started_at,
            ended_at=datetime.now(tz=UTC),
            exit_code=exit_code,
            error=type(error).__name__ if error is not None else None,
            dataset_fingerprint=dataset_print,
            config_fingerprint=config_print,
            code_version=__version__,
            record_kind=record_kind,
            parent_run_id=parent_run_id,
            failure_kind=failure_kind,
            error_detail=error_detail,
            failure_details_json=diagnostic_json,
        )
        path = runs.runs_path(config)
        if (issue := runs.append_run(record, path)) is not None:
            _warn_ledger(path, issue.reason, recorded=issue.recorded)
    except (Exception,) as error:  # noqa: B013 - project style requires tuple clauses
        _warn_ledger(None, f"{type(error).__name__}: {error}")


def _ledger_fingerprints(
    config: Config,
    dataset_fingerprint: Callable[[Config], str],
    config_fingerprint: Callable[[Config], str],
) -> tuple[str, str]:
    """Both fingerprints for a ledger row, ``unknown`` where unreadable."""
    try:
        dataset_print = dataset_fingerprint(config)
    except (OSError, ValueError):
        dataset_print = "unknown"
    try:
        config_print = config_fingerprint(config)
    except (OSError, ValueError):
        config_print = "unknown"
    return dataset_print, config_print


def _warn_ledger(path: Path | None, reason: str, *, recorded: bool = False) -> None:
    """Say on stderr what went wrong with the ledger; never raises."""
    status = "recorded with a warning" if recorded else "not updated"
    with suppress(Exception):
        print(
            f"run ledger {status}{f' at {path}' if path else ''}: {reason}",
            file=sys.stderr,
            flush=True,
        )


def _record_start(
    config: Config, args: argparse.Namespace, *, started_at: datetime
) -> None:
    """Write the ``started`` row that the terminal row later replaces.

    A run that dies without recording an end (a kill, a lost volume) then
    still shows in the ledger, as abandoned once it is too old to be running.
    """
    try:
        from grounded_weather_forecast import runs  # noqa: PLC0415
        from grounded_weather_forecast.evaluation import (  # noqa: PLC0415
            config_fingerprint,
            dataset_fingerprint,
        )

        dataset_print, config_print = _ledger_fingerprints(
            config, dataset_fingerprint, config_fingerprint
        )
        record = runs.RunRecord(
            run_id=runs.run_id_for(args.command, started_at),
            command=args.command,
            args_json=_args_summary(args),
            started_at=started_at,
            ended_at=None,
            exit_code=None,
            error=None,
            dataset_fingerprint=dataset_print,
            config_fingerprint=config_print,
            code_version=__version__,
            record_kind=runs.STARTED_KIND,
        )
        path = runs.runs_path(config)
        if (issue := runs.append_run(record, path)) is not None:
            _warn_ledger(path, issue.reason, recorded=issue.recorded)
    except (Exception,) as error:  # noqa: B013 - telemetry never fails a command
        _warn_ledger(None, f"{type(error).__name__}: {error}")


def _lab_report_command(args: argparse.Namespace) -> int:
    import sqlite3  # noqa: PLC0415

    from filelock import Timeout  # noqa: PLC0415

    from grounded_weather_forecast.journal import BusyError  # noqa: PLC0415
    from grounded_weather_forecast.lab_decisions import (  # noqa: PLC0415
        report as lab_report,
    )

    if getattr(args, "semantics", "auto") != "auto":
        print(
            "Lab decision reports do not accept --semantics overrides",
            file=sys.stderr,
        )
        return 2
    try:
        print(lab_report(args.lab_journal))
    except (Timeout, BusyError):
        return EXIT_CONTENTION
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
        print(
            f"Cannot read committed decision: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    return 0


def _journal_backtest_scopes(
    config: Config, args: argparse.Namespace
) -> tuple[dict[str, "Scope"], dict[str, TruthSemantics]]:
    from grounded_weather_forecast.journal_pipeline import Scope  # noqa: PLC0415

    methods, products = _backtest_targets(config, args)
    semantics = _semantics_by_variable(config, args.semantics, HOURLY_VARIABLES)
    scopes: dict[str, Scope] = {
        product: Scope(
            ()
            if product == "minutely"
            else _applicable_variables(args, product, methods),
            methods,
            args.window,
        )
        for product in products
    }
    if (
        len(scopes) != len(products)
        or len(set(methods)) != len(methods)
        or any(
            len({v.name for v in scope.variables}) != len(scope.variables)
            for scope in scopes.values()
        )
        or not any(
            name == "minutely" or scope.variables for name, scope in scopes.items()
        )
    ):
        raise ValueError("duplicate or entirely inapplicable backtest scope")
    return scopes, semantics


def _journal_backtest(config: Config, args: argparse.Namespace) -> int:
    from filelock import Timeout  # noqa: PLC0415

    from grounded_weather_forecast.journal import BusyError, Journal  # noqa: PLC0415
    from grounded_weather_forecast.journal_pipeline import (  # noqa: PLC0415
        cycle,
        resume_handoff,
    )

    if (
        not args.lab_journal
        or not args.runtime_journal
        or args.source != "live"
        or args.skip_if_truth_unchanged
    ):
        print(
            "Journal backtests require both bindings, live source and no skip hint",
            file=sys.stderr,
        )
        return 2
    try:
        lab = Journal.bound(args.lab_journal, "lab", "lab")
        runtime = Journal.bound(args.runtime_journal, "runtime", "managed")
    except (Timeout, BusyError):
        return EXIT_CONTENTION
    except (Exception,) as exc:  # noqa: B013
        print(
            f"Journal evaluation incomplete: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    if (
        config.dataset.dir.resolve() != runtime.path.parent / "data"
        or config.artifacts_dir.resolve() != runtime.path.parent / "artifacts"
    ):
        print(
            "Invalid journal backtest: use an isolated generation under the Runtime root",
            file=sys.stderr,
        )
        return 2
    if args.resume_handoff:
        try:
            activation = resume_handoff(lab, runtime, config)
        except (Timeout, BusyError):
            return EXIT_CONTENTION
        except (Exception,) as exc:  # noqa: B013 -- never fall through to the legacy writer
            print(
                f"Journal evaluation incomplete: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        print(json.dumps({"activation": activation}))
        return 0
    try:
        scopes, semantics = _journal_backtest_scopes(config, args)
    except (ValueError,) as exc:  # noqa: B013
        print("Invalid journal backtest", exc, file=sys.stderr)
        return 2
    try:
        result = cycle(lab, runtime, config, scopes, semantics)
    except (Timeout, BusyError):
        return EXIT_CONTENTION
    except (Exception,) as exc:  # noqa: B013 -- never fall through to the legacy writer
        print(
            f"Journal evaluation incomplete: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(
        json.dumps(
            {
                "products": result.outcomes,
                "evaluations": result.evaluations,
                "decision": result.decision,
                "activation": result.activation,
            }
        )
    )
    if "failed" in result.outcomes.values():
        return 1
    if "pending" in result.outcomes.values() or not result.evaluations:
        return EXIT_NO_FOLDS
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    started_at = datetime.now(tz=UTC)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "report" and getattr(args, "lab_journal", None):
        return _lab_report_command(args)
    if args.command == "read-daily-report":
        # This boundary must precede the invocation recorder's try/finally.
        return _read_daily(args)
    vars(args)["_run_started_at"] = started_at
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}")
        return 2
    if args.command == "backtest" and (
        args.lab_journal or args.runtime_journal or args.resume_handoff
    ):
        return _journal_backtest(config, args)
    if args.command == "import-public-forecasts":
        return _cmd_import_public_forecasts(config, args)
    if args.command == "verify-attribution":
        # Read-only: checking a candidate wrote its run ledger (2026-12-17
        # review), so it bypasses the recorder like the importer above.
        return _cmd_verify_attribution(config, args.forecast)
    # Managed commands own their run boundary. Never write a legacy ledger
    # (including when a binding is rejected).
    if args.command in {"predict", "publish"} and (
        getattr(args, "managed_journal", None)
        or getattr(args, "request_id", None) is not None
    ):
        from grounded_weather_forecast.delivery import managed  # noqa: PLC0415

        return managed(config, args)
    _record_start(config, args, started_at=started_at)
    with diagnostic_progress() as progress:
        outcome: CommandOutcome | None = None
        error: BaseException | None = None
        try:
            outcome = CommandOutcome.normalize(_dispatch(config, args, parser))
            return outcome.exit_code
        except (BaseException,) as exc:  # noqa: B013 -- propagate this invocation's failure
            error = exc
            raise
        finally:
            try:
                if args.command == "backtest" and outcome is not None:
                    try:
                        write_outcome_hint(outcome)
                    except (Exception,):  # noqa: B013 -- contain unexpected hint faults too
                        record_progress((diagnostic_damage(),))
                    except (BaseException,) as exc:  # noqa: B013 -- cancellation remains visible
                        error = exc
                        raise
            finally:
                _record_run(
                    config,
                    args,
                    started_at=started_at,
                    exit_code=outcome.exit_code
                    if outcome is not None and error is None
                    else None,
                    failure_kind=outcome.failure_kind if outcome is not None else None,
                    error_detail=outcome.error_detail if outcome is not None else None,
                    diagnostics=outcome.diagnostics if outcome is not None else (),
                    captured_diagnostics=tuple(progress),
                    error=error,
                )


def _read_daily_error(limitation: str) -> int:
    import json  # noqa: PLC0415

    from grounded_weather_forecast.daily_read_contract import (  # noqa: PLC0415
        SCHEMA_VERSION,
    )

    print(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "status": "error",
                "limitations": [limitation],
            }
        )
    )
    return 2


def _read_daily(args: argparse.Namespace) -> int:
    import json  # noqa: PLC0415

    try:
        from grounded_weather_forecast.daily_read import (  # noqa: PLC0415
            json_default,
            read_daily_report,
            timestamp,
        )
        from grounded_weather_forecast.support_paths import (  # noqa: PLC0415
            published_station_path,
        )

        config = load_config(args.config)
        published = (
            args.published_station
            if args.published_station is not None
            else published_station_path()
        )
    except (ConfigError, OSError, ImportError, RuntimeError, ValueError):
        return _read_daily_error("invalid_configuration")
    try:
        result = read_daily_report(
            config,
            forecast_path=args.forecast,
            start=timestamp(args.start),
            as_of=timestamp(args.as_of),
            hours=args.hours,
            published_station=published,
        )
    except (ValueError, TypeError, OverflowError):
        return _read_daily_error("invalid_time_range")
    try:
        payload = json.dumps(
            result, default=json_default, allow_nan=False, sort_keys=True
        )
    except (ValueError, TypeError, OverflowError):
        return _read_daily_error("invalid_report_serialization")
    print(payload)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
