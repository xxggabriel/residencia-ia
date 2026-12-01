"""Versioned prequential evidence on the existing conditional object-store port."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from continual_bench.application.cloud.layout import PREQUENTIAL_CAMPAIGN_ID, campaign_prefix
from continual_bench.infrastructure.object_store import (
    ObjectExists,
    clean_key,
    json_bytes,
    sha256_bytes,
    sha256_path,
)

SCHEMA = "prequential-v1"
ROW_GROUP = 32_768
PART_ROWS = 262_144
REQUIRED_TABLES = {
    "batches",
    "versions",
    "factual",
    "replay",
    "metrics",
    "per_class",
    "confusions",
    "alarms",
    "decisions",
}
_CONTEXT = ("campaign_id", "run_id", "dataset", "revision", "protocol", "model", "policy", "seed")
_OPERATIONAL = {"attempt", "attempt_id", "execution", "state_sha256", "upload_bytes", "download_bytes"}


@cache
def table_schemas():
    import pyarrow as pa

    integer, real, string, boolean = pa.int64(), pa.float64(), pa.string(), pa.bool_()
    classification = (
        ("support", integer),
        ("accuracy", real),
        ("macro_f1", real),
        ("macro_precision", real),
        ("macro_recall", real),
        ("balanced_accuracy", real),
        ("log_loss", real),
        ("brier", real),
        ("average_precision", real),
        ("roc_auc", real),
    )
    identity = (("batch", integer), ("version", integer), ("cohort", string))
    fields = {
        "batches": (("batch", integer), ("start", integer), ("end", integer), ("support", integer)),
        "versions": (
            ("version", integer),
            ("emitted_at", integer),
            ("first_active", integer),
            ("last_training", integer),
            ("kind", string),
        ),
        "factual": (
            ("sequence", integer),
            ("event_id", string),
            ("batch", integer),
            ("version", integer),
            ("update_count", integer),
            ("label", integer),
            ("released_at", integer),
            ("probabilities", pa.list_(real)),
            ("prediction", integer),
        ),
        "replay": (*identity, *classification),
        "metrics": (*identity, *classification),
        "confusions": (
            *identity,
            ("label", integer),
            ("prediction", integer),
            ("count", integer),
            ("normalized", real),
        ),
        "per_class": (
            *identity,
            ("label", integer),
            ("support", integer),
            ("precision", real),
            ("recall", real),
            ("f1", real),
            ("average_precision", real),
            ("roc_auc", real),
        ),
        "alarms": (
            ("alarm", string),
            ("detector", string),
            ("role", string),
            ("kind", string),
            ("batch", integer),
            ("decision_batch", integer),
            ("sequence", integer),
            ("released_at", integer),
            ("served_version", integer),
            ("served_update_count", integer),
            ("action", string),
            ("reason", string),
            ("promoted_version", integer),
            ("cutoff", integer),
            ("effective_from", integer),
            ("retrospective", boolean),
            ("caused_action", boolean),
        ),
        "decisions": (
            ("batch", integer),
            ("cutoff", integer),
            ("action", string),
            ("reason", string),
            ("promoted_version", integer),
            ("effective_from", integer),
        ),
        "resources": (("metric", string), ("value", real), ("unit", string)),
        "costs": (
            ("alpha", real),
            ("alpha_scope", string),
            ("cost", real),
            ("scenario", string),
            ("retrains", integer),
            ("fine_tunings", integer),
            ("loss", real),
        ),
        "retention": (("version", integer), ("cohort", string), *classification),
        "continual": (
            ("metric", string),
            ("value", real),
            ("reason", string),
            ("cohort", string),
        ),
        "replay_probabilities": (
            *identity,
            ("sequence", integer),
            ("event_id", string),
            ("label", integer),
            ("probabilities", pa.list_(real)),
        ),
    }
    context = [(name, integer if name == "seed" else string) for name in _CONTEXT]
    return {
        name: pa.schema(
            [*context, *columns, ("payload_json", string)],
            metadata={b"schema": SCHEMA.encode(), b"table": name.encode()},
        )
        for name, columns in fields.items()
    }


def _component(value):
    if not isinstance(value, str) or "/" in value or not value.isascii():
        raise ValueError(f"invalid manifest identifier: {value!r}")
    return clean_key(value)


def _campaign_id(plan):
    aws_campaign_id = (plan.get("release") or {}).get("aws_campaign_id", "")
    if re.fullmatch(PREQUENTIAL_CAMPAIGN_ID, aws_campaign_id):
        return aws_campaign_id
    return plan["id"]


def _root(plan):
    return f"{campaign_prefix(_component(_campaign_id(plan)))}/{SCHEMA}"


def plan_key(plan):
    return f"{_root(plan)}/plan.json"


def unit_final_key(plan, unit):
    return f"{_root(plan)}/runs/{_component(unit['id'])}/final.json"


def unit_attempt_prefix(plan, unit):
    return f"{_root(plan)}/runs/{_component(unit['id'])}/attempts/"


def _attempt_prefix(plan, unit, attempt_id):
    return f"{unit_attempt_prefix(plan, unit)}{_component(str(attempt_id))}"


def attempt_receipt_key(plan, unit, attempt_id):
    return f"{_attempt_prefix(plan, unit, attempt_id)}/receipt.json"


def _ref(obj):
    return {name: value for name, value in asdict(obj).items() if name != "metadata"}


def _same_object(store, key, expected_sha, expected_size):
    info = store.head(key)
    if info is None or info.size != expected_size:
        raise ValueError(f"missing or incompatible object: {key}")
    digest = info.sha256 or sha256_bytes(store.get_bytes(key))
    if digest != expected_sha:
        raise ValueError(f"object checksum mismatch: {key}")
    return {**_ref(info), "sha256": digest}


def _put_bytes(store, key, data, content_type):
    try:
        return _ref(store.put_bytes(key, data, if_absent=True, content_type=content_type))
    except ObjectExists:
        return _same_object(store, key, sha256_bytes(data), len(data))


def _put_json(store, key, document):
    return _put_bytes(store, key, json_bytes(document), "application/json")


def _publish_snapshot(store, root, snapshot):
    content_type = "application/octet-stream"
    if not isinstance(snapshot, Path):
        return _put_bytes(store, f"{root}/models/{sha256_bytes(snapshot)}.bin", snapshot, content_type)
    digest = sha256_path(snapshot)
    key = f"{root}/models/{digest}.bin"
    try:
        return _ref(store.put_file(key, snapshot, if_absent=True, sha256=digest, content_type=content_type))
    except ObjectExists:
        return _same_object(store, key, digest, snapshot.stat().st_size)


def verify_ref(store, reference):
    key = reference["key"]
    info = _same_object(store, key, reference["sha256"], reference["size"])
    if info["uri"] != reference["uri"] or info["version_id"] != reference["version_id"]:
        raise ValueError(f"object version/URI mismatch: {key}")


def download_ref(store, reference, destination):
    verify_ref(store, reference)
    result = store.download(reference["key"], destination)
    if sha256_path(result) != reference["sha256"]:
        raise ValueError(f"download checksum mismatch: {reference['key']}")
    return result


def read_manifest(store, key_or_ref):
    """Read a manifest, verifying the object bytes and version against its receipt."""
    if isinstance(key_or_ref, str):
        info = store.head(key_or_ref)
        if info is None:
            raise FileNotFoundError(key_or_ref)
        key_or_ref = _ref(info)
    else:
        verify_ref(store, key_or_ref)
    data = store.get_bytes(key_or_ref["key"])
    if len(data) != key_or_ref["size"] or sha256_bytes(data) != key_or_ref["sha256"]:
        raise ValueError(f"manifest checksum mismatch: {key_or_ref['key']}")
    return json.loads(data)


def publish_plan(store, plan):
    units = plan["units"]
    ids = [_component(unit["id"]) for unit in units]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("a plan needs a nonempty set of unique units")
    return _put_json(store, plan_key(plan), plan)


def _known_unit(plan, unit):
    if unit not in plan["units"]:
        raise ValueError(f"unit {unit['id']} does not match the plan")


def _normalize_row(table, row, context, schema):
    row = dict(row)
    for name in _CONTEXT:
        if name in row and row.pop(name) != context[name]:
            raise ValueError(f"{table}: conflicting row identity {name}")
    if table == "factual":
        row["event_id"] = str(row["event_id"])
    if table == "alarms" and row.get("alarm") is not None:
        row["alarm"] = str(row["alarm"])
    columns = set(schema.names) - set(_CONTEXT) - {"payload_json"}
    extras = {name: value for name, value in row.items() if name not in columns}
    known = {name: value for name, value in row.items() if name in columns}
    return {**context, **known, "payload_json": _compact_json(extras) if extras else None}, row


def _compact_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _scientific(value):
    if isinstance(value, dict):
        return {
            name: _scientific(item)
            for name, item in value.items()
            if not (name in _OPERATIONAL or name.endswith(("_seconds", "_rss_bytes")))
        }
    if isinstance(value, (list, tuple)):
        return [_scientific(item) for item in value]
    return value


class _Coverage:
    """Validate row identity and complete factual / strict-future replay coverage."""

    def __init__(self, dataset, protocol):
        self.class_count = len(dataset["classes"])
        self.protocol = protocol
        self.batches = {}
        self.versions = {}
        self.factual = Counter()
        self.next_sequence = None
        self.replay = set()
        self.quality = {}
        self.confusions = {}
        self.per_class = {}

    def _quality_key(self, row):
        return (row["cohort"], row.get("batch"), row.get("version"))

    def _add_score(self, row):
        key = self._quality_key(row)
        if key in self.quality:
            raise ValueError(f"duplicate quality row: {key}")
        self.quality[key] = row["support"]

    def _add_confusion(self, row):
        label, prediction, count = row["label"], row["prediction"], row["count"]
        if not (0 <= label < self.class_count and 0 <= prediction < self.class_count and count >= 0):
            raise ValueError("invalid confusion matrix cell")
        key = self._quality_key(row)
        bit = 1 << (label * self.class_count + prediction)
        observed, total = self.confusions.get(key, (0, 0))
        if observed & bit:
            raise ValueError(f"duplicate confusion matrix cell: {key}, {label}, {prediction}")
        self.confusions[key] = (observed | bit, total + count)

    def _add_class(self, row):
        label, support = row["label"], row["support"]
        if not (0 <= label < self.class_count and support >= 0):
            raise ValueError("invalid per-class score")
        key = self._quality_key(row)
        bit = 1 << label
        observed, total = self.per_class.get(key, (0, 0))
        if observed & bit:
            raise ValueError(f"duplicate per-class score: {key}, {label}")
        self.per_class[key] = (observed | bit, total + support)

    def add(self, table, row):
        if table == "batches":
            batch, start, end, support = (row[name] for name in ("batch", "start", "end", "support"))
            if batch in self.batches or start < 0 or end <= start or end - start != support:
                raise ValueError(f"invalid or duplicate batch: {row}")
            self.batches[batch] = (start, end, support)
        elif table == "versions":
            version = row["version"]
            if version in self.versions:
                raise ValueError(f"duplicate version {version}")
            self.versions[version] = row["emitted_at"]
        elif table == "factual":
            batch, sequence = row["batch"], row["sequence"]
            start, end, _ = self.batches[batch]
            expected = (
                min(value[0] for value in self.batches.values())
                if self.next_sequence is None
                else self.next_sequence
            )
            if sequence != expected or not start <= sequence < end:
                raise ValueError(
                    f"unordered, duplicate or missing factual event at {sequence}, expected {expected}"
                )
            if (
                row["version"] not in self.versions
                or self.versions[row["version"]] >= sequence
                or row["released_at"] < sequence
            ):
                raise ValueError(f"invalid factual lineage or label clock at {sequence}")
            p = row["probabilities"]
            if (
                len(p) != self.class_count
                or not 0 <= row["label"] < len(p)
                or row["prediction"] != max(range(len(p)), key=p.__getitem__)
                or any(value < 0 or not math.isfinite(value) for value in p)
                or not math.isclose(sum(p), 1.0, rel_tol=1e-6)
            ):
                raise ValueError(f"invalid label or probability vector at {sequence}")
            self.next_sequence = sequence + 1
            self.factual[batch] += 1
        elif table == "replay":
            version, batch, support = (row[name] for name in ("version", "batch", "support"))
            pair = (version, batch)
            start, _, expected_support = self.batches[batch]
            if pair in self.replay or self.versions[version] >= start or support != expected_support:
                raise ValueError(f"invalid or duplicate replay pair: {pair}")
            self.replay.add(pair)
            self._add_score(row)
        elif table in {"metrics", "retention"}:
            self._add_score(row)
        elif table == "confusions":
            self._add_confusion(row)
        elif table == "per_class":
            self._add_class(row)

    def _validate_quality(self, factual_rows):
        if self.quality.get(("factual", None, None)) != factual_rows or any(
            self.quality.get(("factual", batch, None)) != support
            for batch, (_, _, support) in self.batches.items()
        ):
            raise ValueError("factual metric support differs from published event coverage")
        if self.quality.keys() != self.confusions.keys() or self.quality.keys() != self.per_class.keys():
            raise ValueError("score, confusion matrix and per-class coverage disagree")
        confusion_mask = (1 << (self.class_count**2)) - 1
        classes_mask = (1 << self.class_count) - 1
        for key, support in self.quality.items():
            if self.confusions[key] != (confusion_mask, support) or self.per_class[key] != (
                classes_mask,
                support,
            ):
                raise ValueError(f"incomplete or invalid per-class/confusion support at {key}")

    def seal(self):
        starts = sorted(self.batches.values())
        if not starts or not self.versions:
            raise ValueError("missing batches or versions")
        if any(a[1] != b[0] for a, b in zip(starts, starts[1:])):
            raise ValueError("noncontiguous factual batches")
        initial = self.protocol.get("initial_size", starts[0][0])
        end = self.protocol.get("evaluation_end", starts[-1][1])
        if starts[0][0] != initial or starts[-1][1] != end:
            raise ValueError("factual coverage does not match the planned evaluation bounds")
        if any(self.factual[batch] != support for batch, (_, _, support) in self.batches.items()):
            raise ValueError("incomplete factual event coverage")
        from bisect import bisect_right

        clock = [start for start, _, _ in starts]
        expected = sum(len(clock) - bisect_right(clock, emitted) for emitted in self.versions.values())
        if len(self.replay) != expected:
            raise ValueError(f"incomplete strict-future replay: expected {expected}, got {len(self.replay)}")
        factual_rows = sum(self.factual.values())
        self._validate_quality(factual_rows)
        return {
            "batches": len(clock),
            "versions": len(self.versions),
            "factual": factual_rows,
            "replay": expected,
        }


def _write_table(store, prefix, table, rows, context, coverage):
    from pyarrow import Table
    from pyarrow.parquet import ParquetWriter

    schema = table_schemas()[table]
    rows = iter(rows)
    scientific = sha256()
    count = 0
    group = list(islice(rows, ROW_GROUP))
    with TemporaryDirectory(prefix=f"prequential-{table}-") as temp:
        staged = []
        while group or not staged:
            path = Path(temp) / f"part-{len(staged):05d}.parquet"
            part_count = 0
            with ParquetWriter(path, schema, compression="zstd") as writer:
                while group and part_count < PART_ROWS:
                    normalized = []
                    for row in group:
                        arrow_row, parsed_row = _normalize_row(table, row, context, schema)
                        coverage.add(table, parsed_row)
                        if table != "resources":
                            scientific.update((_compact_json(_scientific(parsed_row)) + "\n").encode())
                        normalized.append(arrow_row)
                    writer.write_table(Table.from_pylist(normalized, schema=schema), row_group_size=ROW_GROUP)
                    part_count += len(group)
                    group = list(islice(rows, ROW_GROUP))
            staged.append((path, sha256_path(path), part_count))
            count += part_count
        artifact_id = sha256_bytes(json_bytes([(digest, nrows) for _, digest, nrows in staged]))
        partitions = []
        for path, digest, nrows in staged:
            key = f"{prefix}/tables/{table}/{artifact_id}/{path.name}"
            try:
                ref = _ref(store.put_file(key, path, sha256=digest, if_absent=True))
            except ObjectExists:
                ref = _same_object(store, key, digest, path.stat().st_size)
            partitions.append({**ref, "rows": nrows})
    return {
        "schema": SCHEMA,
        "rows": count,
        "parts": partitions,
        "artifact_sha256": artifact_id,
        "scientific_sha256": scientific.hexdigest(),
    }


def publish_attempt(store, plan, unit, attempt_id, tables, *, snapshots=None, execution=None):
    """Stage data and validate scientific coverage before making its receipt visible."""
    plan_ref = publish_plan(store, plan)
    _known_unit(plan, unit)
    prefix = _attempt_prefix(plan, unit, attempt_id)
    receipt_key = attempt_receipt_key(plan, unit, attempt_id)
    if store.head(receipt_key) is not None:
        receipt = read_manifest(store, receipt_key)
        _verify_attempt(store, plan_ref, unit, receipt)
        return receipt
    missing, unknown = REQUIRED_TABLES - tables.keys(), tables.keys() - table_schemas().keys()
    if missing or unknown:
        raise ValueError(f"missing tables={sorted(missing)}, unknown tables={sorted(unknown)}")
    context = {
        "campaign_id": _campaign_id(plan),
        "run_id": unit["id"],
        **{name: unit[name] for name in _CONTEXT[2:]},
    }
    coverage = _Coverage(plan["config"]["dataset"], plan["config"]["protocol"])
    order = ("batches", "versions", "factual", "replay", "metrics")
    descriptors = {
        name: _write_table(store, prefix, name, tables[name], context, coverage)
        for name in (*order, *sorted(tables.keys() - set(order)))
    }
    observed = coverage.seal()
    models = {}
    if snapshots is not None:
        if set(snapshots) != coverage.versions.keys():
            raise ValueError("snapshot IDs differ from the version catalog")
        for version, model in snapshots.items():
            models[str(version)] = _publish_snapshot(store, _root(plan), model)
    scientific_digest = sha256_bytes(
        json_bytes(
            {name: item["scientific_sha256"] for name, item in descriptors.items() if name != "resources"}
        )
    )
    receipt = {
        "schema": SCHEMA,
        "kind": "attempt",
        "campaign_id": _campaign_id(plan),
        "unit": unit,
        "attempt": str(attempt_id),
        "plan": plan_ref,
        "coverage": observed,
        "tables": descriptors,
        "snapshots": models,
        "scientific_sha256": scientific_digest,
        "execution": execution or {},
    }
    try:
        _put_json(store, receipt_key, receipt)
    except ValueError:
        existing = read_manifest(store, receipt_key)
        _verify_attempt(store, plan_ref, unit, existing)
        if existing["scientific_sha256"] != scientific_digest:
            raise ValueError(f"attempt {attempt_id} produced inconsistent scientific evidence") from None
        return existing
    return receipt


def _verify_attempt(store, plan_ref, unit, receipt):
    if (
        receipt["schema"] != SCHEMA
        or receipt["kind"] != "attempt"
        or receipt["unit"] != unit
        or receipt["plan"] != plan_ref
        or REQUIRED_TABLES - receipt["tables"].keys()
    ):
        raise ValueError(f"attempt lineage failed for {unit['id']}")
    root = plan_ref["key"].removesuffix("/plan.json")
    prefix = f"{root}/runs/{_component(unit['id'])}/attempts/{_component(receipt['attempt'])}"
    for name, table in receipt["tables"].items():
        if table["schema"] != SCHEMA or sum(ref["rows"] for ref in table["parts"]) != table["rows"]:
            raise ValueError(f"attempt table partition coverage failed for {unit['id']}")
        artifact_id = sha256_bytes(json_bytes([(part["sha256"], part["rows"]) for part in table["parts"]]))
        if artifact_id != table["artifact_sha256"]:
            raise ValueError(f"table partition digest failed for {unit['id']}: {name}")
        for number, ref in enumerate(table["parts"]):
            expected = f"{prefix}/tables/{_component(name)}/{artifact_id}/part-{number:05d}.parquet"
            if ref["key"] != expected:
                raise ValueError(f"attempt table crossed an artifact boundary for {unit['id']}: {name}")
            verify_ref(store, ref)
    for ref in receipt["snapshots"].values():
        if ref["key"] != f"{root}/models/{ref['sha256']}.bin":
            raise ValueError(f"snapshot crossed a campaign boundary for {unit['id']}")
        verify_ref(store, ref)


def selected_unit(store, plan, unit):
    """Return the immutable selected final reference, after verifying its attempt lineage."""
    key = unit_final_key(plan, unit)
    info = store.head(key)
    if info is None:
        return None
    ref = _ref(info)
    final = read_manifest(store, ref)
    plan_ref = _ref(store.head(plan_key(plan)))
    if (
        final["schema"] != SCHEMA
        or final["kind"] != "unit"
        or final["plan"] != plan_ref
        or plan_ref["sha256"] != sha256_bytes(json_bytes(plan))
        or final["unit"] != unit
    ):
        raise ValueError(f"invalid final lineage for {unit['id']}")
    receipt = read_manifest(store, final["selected_attempt"])
    _verify_attempt(store, plan_ref, unit, receipt)
    if final["scientific_sha256"] != receipt["scientific_sha256"] or final["coverage"] != receipt["coverage"]:
        raise ValueError(f"final disagrees with selected attempt for {unit['id']}")
    return ref


def finalize_unit(store, plan, unit, attempt_id):
    _known_unit(plan, unit)
    receipt_key = attempt_receipt_key(plan, unit, attempt_id)
    info = store.head(receipt_key)
    if info is None:
        raise FileNotFoundError(receipt_key)
    receipt_ref = _ref(info)
    receipt = read_manifest(store, receipt_ref)
    plan_ref = publish_plan(store, plan)
    _verify_attempt(store, plan_ref, unit, receipt)
    final = {
        "schema": SCHEMA,
        "kind": "unit",
        "plan": plan_ref,
        "unit": unit,
        "selected_attempt": receipt_ref,
        "scientific_sha256": receipt["scientific_sha256"],
        "coverage": receipt["coverage"],
    }
    try:
        return _ref(
            store.put_bytes(
                unit_final_key(plan, unit), json_bytes(final), if_absent=True, content_type="application/json"
            )
        )
    except ObjectExists:
        selected = selected_unit(store, plan, unit)
        if read_manifest(store, selected)["scientific_sha256"] != final["scientific_sha256"]:
            raise ValueError(f"conflicting scientific results for {unit['id']}")
        return selected


def consolidate(store, plan):
    """Publish an immutable complete final or content-addressed evidence of partial coverage."""
    plan_ref = publish_plan(store, plan)
    selected, missing, invalid = {}, [], {}
    for unit in plan["units"]:
        unit_id = unit["id"]
        try:
            final = selected_unit(store, plan, unit)
        except (ValueError, KeyError, FileNotFoundError) as error:
            invalid[unit_id] = str(error)[:500]
        else:
            if final is None:
                missing.append(unit_id)
            else:
                selected[unit_id] = final
    result = {
        "schema": SCHEMA,
        "kind": "campaign",
        "plan": plan_ref,
        "campaign_id": _campaign_id(plan),
        "complete": not (missing or invalid),
        "succeeded": len(selected),
        "total": len(plan["units"]),
        "units": selected,
        "missing": missing,
        "invalid": invalid,
    }
    suffix = "final.json" if result["complete"] else f"partials/{sha256_bytes(json_bytes(result))}.json"
    ref = _put_json(store, f"{_root(plan)}/{suffix}", result)
    return {
        **result,
        "ref": ref,
        "summary_uri": ref["uri"],
        "final_uri": ref["uri"] if result["complete"] else None,
    }
