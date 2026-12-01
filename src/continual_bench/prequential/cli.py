"""Command-line lifecycle for planning, local execution and artifact-only reporting."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from time import perf_counter

from continual_bench.infrastructure.object_store import LocalObjectStore, sha256_path

from .plan import build_plan, digest, load_campaign


def configure(parser):
    commands = parser.add_subparsers(dest="prequential_command", required=True)
    for name in ("plan", "preflight", "prepare-axis", "run"):
        command = commands.add_parser(name)
        command.add_argument("config", type=Path)
        if name != "plan":
            command.add_argument("--source", type=Path)
        if name == "prepare-axis":
            command.add_argument("--output", type=Path, required=True)
        if name == "run":
            command.add_argument("--state", type=Path, default=Path("state/prequential"))
            command.add_argument("--release", type=Path)
    command = commands.add_parser("prepare-zia")
    command.add_argument("config", type=Path)
    command.add_argument("--data-root", type=Path, required=True)
    command.add_argument("--scope", choices=("full", "smoke"), default="smoke")
    command.add_argument("--output", type=Path, required=True)
    command = commands.add_parser("report")
    command.add_argument("manifest", help="Final manifest key or s3:// URI")
    command.add_argument("--state", type=Path, default=Path("state/prequential"))
    command.add_argument("--output-dir", type=Path, required=True)


def local_release() -> dict:
    """Capture local runtime provenance including an uncommitted source fingerprint."""
    deployed_root = os.environ.get("BENCH_PROJECT_ROOT")
    root = Path(deployed_root) if deployed_root else Path(__file__).resolve().parents[3]
    info = {
        "platform": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
    }
    lockfile = root / ("requirements-aws.lock" if deployed_root else "uv.lock")
    if lockfile.is_file():
        info.update(lockfile=lockfile.name, lockfile_sha256=sha256_path(lockfile))
    if revision := os.environ.get("BENCH_GIT_REVISION"):
        info["git_sha"] = revision
    elif (git := shutil.which("git")) and root.is_dir():
        result = subprocess.run([git, "rev-parse", "HEAD"], cwd=root, capture_output=True, check=False)
        if result.returncode == 0:
            info["git_sha"] = result.stdout.decode().strip()
    source = root / "src/continual_bench"
    paths = sorted(source.rglob("*.py"))
    if paths:
        info["python_source_sha256"] = digest(
            {str(path.relative_to(root)): sha256_path(path) for path in paths}
        )
    return info


class _FilesystemCheckpoint:
    def __init__(self, path: Path):
        self.path = path

    def load(self):
        return self.path.read_bytes() if self.path.is_file() else None

    def save(self, body):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}")
        try:
            temporary.write_bytes(body)
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)


def mirror(config, unit, result):
    """Publish a small optional mirror after the authoritative receipt exists."""
    if not config["use_mlflow"]:
        return
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=config["tracking_uri"])
    name = f"prequential-{config['name']}"
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        try:
            experiment_id = client.create_experiment(name)
        except Exception:
            experiment = client.get_experiment_by_name(name)
            if experiment is None:
                raise
            experiment_id = experiment.experiment_id
    else:
        experiment_id = experiment.experiment_id
    existing = client.search_runs([experiment_id], f"tags.prequential_unit = '{unit['id']}'", max_results=1)
    if existing and existing[0].info.status == "FINISHED":
        return
    run = (
        existing[0]
        if existing
        else client.create_run(
            experiment_id,
            tags={"prequential_unit": unit["id"], "model": unit["model"], "policy": unit["policy"]},
        )
    )
    run_id = run.info.run_id
    try:
        aggregate = next(row for row in result.tables["metrics"] if row["batch"] is None)
        for field in ("accuracy", "macro_f1", "balanced_accuracy", "log_loss"):
            if aggregate[field] is not None:
                client.log_metric(run_id, field, aggregate[field])
        client.set_terminated(run_id)
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise


def _run(args, config, source, download_seconds):
    from .artifacts import consolidate, finalize_unit, publish_attempt, publish_plan, selected_unit
    from .engine import run_unit
    from .references import prepare_references, resolve_grid

    release = json.loads(args.release.read_text()) if args.release else local_release()
    plan = build_plan(config, release=release)
    prepared = {}
    if plan["cost_grid"]["requires_preparation"]:
        prepared = prepare_references(plan, source)
        plan = resolve_grid(plan, prepared)
    store = LocalObjectStore(args.state)
    publish_plan(store, plan)
    for unit in plan["units"]:
        if selected_unit(store, plan, unit):
            continue
        checkpoint = _FilesystemCheckpoint(args.state / "checkpoints" / plan["id"] / f"{unit['id']}.pickle")
        reference = prepared.get((unit["model"], unit["seed"])) if unit["policy"] == "oracle" else None
        result = run_unit(plan, unit, source, checkpoint=checkpoint, prepared=reference)
        result.tables["resources"].append(
            {"metric": "source_open_seconds", "value": download_seconds, "unit": "seconds"}
        )
        attempt = uuid.uuid4().hex
        publish_attempt(
            store,
            plan,
            unit,
            attempt,
            result.tables,
            snapshots=result.snapshots,
            execution={
                "backend": "local",
                "source": source.metadata,
                "release": release,
            },
        )
        finalize_unit(store, plan, unit, attempt)
        checkpoint.path.unlink(missing_ok=True)
        if plan["config"]["use_mlflow"]:
            try:
                mirror(plan["config"], unit, result)
            except Exception as error:
                print(
                    f"MLflow mirror failed for {unit['id']}: {type(error).__name__}",
                    file=sys.stderr,
                )
    final = consolidate(store, plan)
    return {
        name: final[name] for name in ("campaign_id", "complete", "succeeded", "total", "final_uri", "ref")
    }


def handle(args):
    action = args.prequential_command
    if action == "report":
        from .report import generate_report

        if args.manifest.startswith("s3://"):
            from continual_bench.infrastructure.aws.s3 import S3ObjectStore
            from continual_bench.infrastructure.object_store import split_uri

            bucket, key = split_uri(args.manifest)
            store = S3ObjectStore(bucket)
        elif args.manifest.startswith("file://"):
            root, _, key = args.manifest[7:].rpartition("/objects/")
            store = LocalObjectStore(root)
        else:
            key = args.manifest
            store = LocalObjectStore(args.state)
        return generate_report(store, key, args.output_dir)
    config = load_campaign(args.config)
    if action == "plan":
        return build_plan(config)
    if action == "prepare-zia":
        from .sources import prepare_zia_campaign

        prepared = prepare_zia_campaign(config, args.data_root, scope=args.scope)
        args.output.write_text(json.dumps(prepared, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        return {"config": str(args.output), "source": prepared["dataset"]}

    from .sources import open_source

    plan = build_plan(config)
    tick = perf_counter()
    source = open_source(plan["config"], input_path=args.source)
    seconds = perf_counter() - tick
    if action == "preflight":
        return {"plan": plan, "source": source.metadata, "source_open_seconds": seconds}
    if action == "prepare-axis":
        from .references import prepare_references, resolve_grid

        if not plan["cost_grid"]["requires_preparation"]:
            raise ValueError("prepare-axis requires an unresolved retrospective profile")
        resolved = resolve_grid(plan, prepare_references(plan, source))
        resolved["config"]["cost"]["axis_source"] = source.metadata
        resolved["config"]["cost"]["axis_release"] = local_release()
        args.output.write_text(
            json.dumps(resolved["config"], allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        return {"config": str(args.output), "sha256": sha256_path(args.output), "axis": resolved["cost_grid"]}
    return _run(args, config, source, seconds)
