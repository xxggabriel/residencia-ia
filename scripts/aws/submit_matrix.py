"""Submit an ExperimentMatrix (including usp_stream INSECTS datasets) to AWS Step Functions."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time

from continual_bench.application.cloud.contracts import OFFLINE_MATRIX_FAMILIES, CampaignRequest
from continual_bench.application.cloud.matrix_sources import publish_source, verify_source
from continual_bench.application.matrix import ExperimentMatrix, describe
from continual_bench.config import load_model
from continual_bench.datasets.catalog import CATALOG
from continual_bench.datasets.real_streams import SPECS as STREAM_SPECS


def _default_campaign_id(matrix_name: str, stamp: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", matrix_name.lower()).strip("-") or "matrix"
    suffix = stamp.lower().replace("t", "-").rstrip("z")
    max_prefix = max(1, 40 - len(suffix) - 1)
    return f"{slug[:max_prefix]}-{suffix}"[:40]


def resolve_matrix_sources(
    matrix: ExperimentMatrix,
    store=None,
    *,
    publish: bool = False,
    cache: str = "state/datasets",
    real_directory: str | None = None,
    download: bool = False,
) -> dict[str, str]:
    """Resolve (and optionally publish) S3 source_digests for non-offline datasets in a matrix."""
    plan = matrix.plan()
    datasets = sorted({describe(cfg)["dataset"] for cfg in plan["cases"]})
    digests: dict[str, str] = {}
    for dataset in datasets:
        family = CATALOG.get(dataset).family
        if family in OFFLINE_MATRIX_FAMILIES:
            continue
        if publish:
            if store is None:
                raise ValueError("--publish-sources requires an S3 or local object store")
            with tempfile.TemporaryDirectory() as workdir:
                published = publish_source(
                    store,
                    dataset,
                    cache=cache,
                    workdir=workdir,
                    examples=None,
                    seed=matrix.seeds[0],
                    real_directory=real_directory,
                    download=download,
                )
            digests[dataset] = published["sha256"]
        elif dataset in STREAM_SPECS and STREAM_SPECS[dataset].get("expected_sha256"):
            sha = STREAM_SPECS[dataset]["expected_sha256"]
            if store is not None:
                verify_source(store, dataset, sha)
            digests[dataset] = sha
        else:
            raise ValueError(f"dataset {dataset} requires --publish-sources to resolve source_digests")
    return digests


def build_matrix_campaign_request(
    matrix_path: str,
    *,
    campaign_id: str | None = None,
    release: str = "latest",
    tracking: str = "configs/base/tracking-fargate.yaml",
    max_seconds: int | None = None,
    artifact_mode: str | None = None,
    execution_stamp: str | None = None,
    source_digests: dict[str, str] | None = None,
    max_parallel: int | None = None,
) -> CampaignRequest:
    matrix = load_model(ExperimentMatrix, matrix_path)
    stamp = execution_stamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    cid = campaign_id or _default_campaign_id(matrix.name, stamp)
    matrix_ref: dict = {"kind": "experiment_matrix", "path": matrix_path}
    if max_seconds is not None:
        matrix_ref["max_seconds"] = max_seconds
    if artifact_mode is not None:
        matrix_ref["artifact_mode"] = artifact_mode
    return CampaignRequest(
        campaign_id=cid,
        release=release,
        matrix=matrix_ref,
        source_digests=source_digests or {},
        max_parallel=max_parallel,
        tracking=tracking,
        execution_stamp=stamp,
        mlflow_experiment=f"continual-bench/aws-matrix/{matrix.name}_{stamp}",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Submit an ExperimentMatrix to AWS Step Functions.")
    parser.add_argument("--matrix", default="configs/matrices/insects-pilot.yaml")
    parser.add_argument("--campaign-id", default=None)
    parser.add_argument("--release", default=os.environ.get("RELEASE_SHA", "latest"))
    parser.add_argument("--tracking", default="configs/base/tracking-fargate.yaml")
    parser.add_argument("--bucket", default=os.environ.get("BENCH_BUCKET"))
    parser.add_argument("--state-machine-arn", default=os.environ.get("BENCHMARK_STATE_MACHINE_ARN"))
    parser.add_argument("--max-seconds", type=int, default=None)
    parser.add_argument("--artifact-mode", choices=["full", "metrics_only"], default=None)
    parser.add_argument("--max-parallel", type=int, default=None)
    parser.add_argument("--publish-sources", action="store_true")
    parser.add_argument("--cache", default="state/datasets")
    parser.add_argument("--real-directory", default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    matrix = load_model(ExperimentMatrix, args.matrix)
    store = None
    if args.bucket and not args.dry_run:
        from continual_bench.infrastructure.aws.s3 import S3ObjectStore

        store = S3ObjectStore(args.bucket, kms_key_id=os.environ.get("BENCH_KMS_KEY_ID"))
    digests = resolve_matrix_sources(
        matrix,
        store,
        publish=args.publish_sources,
        cache=args.cache,
        real_directory=args.real_directory,
        download=args.download,
    )
    request = build_matrix_campaign_request(
        args.matrix,
        campaign_id=args.campaign_id,
        release=args.release,
        tracking=args.tracking,
        max_seconds=args.max_seconds,
        artifact_mode=args.artifact_mode,
        source_digests=digests,
        max_parallel=args.max_parallel,
    )
    payload = {"request": request.model_dump(mode="json")}
    if args.dry_run:
        print(json.dumps(payload, indent=2))
        return 0
    if not args.state_machine_arn:
        raise SystemExit("--state-machine-arn or BENCHMARK_STATE_MACHINE_ARN is required unless --dry-run")
    from continual_bench.infrastructure.aws.session import client as aws_client

    sfn = aws_client("stepfunctions")
    started = sfn.start_execution(
        stateMachineArn=args.state_machine_arn,
        name=request.campaign_id,
        input=json.dumps(payload),
    )
    print(
        json.dumps({"campaign_id": request.campaign_id, "execution_arn": started["executionArn"]}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
