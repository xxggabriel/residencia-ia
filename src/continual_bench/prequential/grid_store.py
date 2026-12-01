"""Immutable retrospective price axes with separately addressable Oracle surfaces."""

import json

from continual_bench.infrastructure.object_store import (
    json_bytes,
    put_json_once,
    sha256_bytes,
)


def _key(config_sha, grid_sha):
    return f"campaigns/prequential-grid/{config_sha}/{grid_sha}.json"


def _check(ref, body):
    if sha256_bytes(body) != ref["sha256"]:
        raise ValueError(f"Retrospective reference checksum mismatch: {ref['key']}")


def load_axis(store, config_sha, grid_sha, release_sha, source_sha):
    key = _key(config_sha, grid_sha)
    ref = {"key": key, "sha256": grid_sha}
    body = store.get_bytes(key)
    _check(ref, body)
    axis = json.loads(body)
    if (
        axis["schema"] != "prequential-grid/v1"
        or axis["configuration_sha256"] != config_sha
        or axis["git_sha"] != release_sha
        or axis["source_sha256"] != source_sha
    ):
        raise ValueError("Retrospective price axis does not belong to the release configuration and source")
    return axis


def prepare_grid(store, config, source, config_sha, release_sha):
    from .plan import build_plan
    from .references import prepare_references, resolve_grid

    plan = build_plan(config)
    if plan["config"]["cost"]["mode"] != "retrospective":
        raise ValueError("The configuration uses a fixed prospective price axis")
    prepared = prepare_references(plan, source)
    resolved = resolve_grid(plan, prepared)
    surfaces = {}
    for (model, seed), matrix in prepared.items():
        data = {
            "schema": "prequential-oracle-surface/v1",
            "model": model,
            "seed": seed,
            "batches": matrix.batches,
            "candidates": list(matrix.candidates),
            "errors": [[version, batch, loss] for (version, batch), loss in sorted(matrix.errors.items())],
        }
        sha = sha256_bytes(json_bytes(data))
        key = f"campaigns/prequential-grid/{config_sha}/oracle-surfaces/{sha}.json"
        put_json_once(store, key, data)
        surfaces[f"{model}/{seed}"] = {"key": key, "sha256": sha}
    axis = {
        "schema": "prequential-grid/v1",
        "git_sha": release_sha,
        "configuration_sha256": config_sha,
        "source_sha256": config["dataset"].get("sha256"),
        "source": source.metadata,
        "cost": {
            "resolved_alphas": resolved["config"]["cost"]["resolved_alphas"],
            "resolved_axis": resolved["config"]["cost"]["resolved_axis"],
        },
        "surfaces": surfaces,
    }
    sha = sha256_bytes(json_bytes(axis))
    key = _key(config_sha, sha)
    put_json_once(store, key, axis)
    return {"uri": store.uri(key), "grid_sha256": sha, "cost": axis["cost"], "surfaces": len(surfaces)}


def load_surface(store, ref, unit):
    from .cost import OracleMatrix

    if unit["policy"] != "oracle":
        raise ValueError("Only the retrospective Oracle receives the future surface")
    body = store.get_bytes(ref["key"])
    _check(ref, body)
    matrix = json.loads(body)
    if (
        matrix["schema"] != "prequential-oracle-surface/v1"
        or matrix["seed"] != unit["seed"]
        or matrix["model"] != unit["model"]
    ):
        raise ValueError("Oracle surface differs from the planned seed or learner")
    return OracleMatrix(
        matrix["batches"],
        {(version, batch): loss for version, batch, loss in matrix["errors"]},
        tuple(matrix["candidates"]),
    )
