"""Admit immutable inputs and expose their canonical event order to the evaluator."""

from __future__ import annotations

import csv
import hashlib
import os
import re
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from continual_bench.datasets.arff import _iter_rows, read_schema
from continual_bench.datasets.openml import REAL_SOURCES, _validate_schema
from continual_bench.datasets.real_streams import SPECS, _insects_rows
from continual_bench.infrastructure.object_store import sha256_path


@dataclass
class Source:
    x: np.ndarray
    y: np.ndarray
    ids: Sequence[str | int] | np.ndarray
    metadata: dict
    _storage: TemporaryDirectory | None = field(default=None, repr=False, compare=False)


Adapter = Callable[[dict, Path | None], Source]
_ADAPTERS: dict[str, Adapter] = {}


def register_source(name: str, adapter: Adapter) -> None:
    """An adapter owns its raw schema, ordering, stable IDs and label projection."""
    if name in _ADAPTERS:
        raise ValueError(f"source adapter already registered: {name!r}")
    _ADAPTERS[name] = adapter


def open_source(config: dict, *, input_path: str | Path | None = None) -> Source:
    dataset = config["dataset"]
    try:
        adapter = _ADAPTERS[dataset["adapter"]]
    except KeyError:
        raise ValueError(f"unregistered source adapter: {dataset.get('adapter')!r}") from None
    vocabulary = tuple(map(str, dataset["classes"]))
    if len(vocabulary) < 2 or len(vocabulary) != len(set(vocabulary)):
        raise ValueError("dataset classes must be distinct and include at least two labels")
    path = Path(input_path) if input_path is not None else None
    if path is None and "filename" in dataset:
        path = Path(os.environ.get("BENCH_DATASETS", "state/datasets")) / dataset["filename"]
    source = adapter(dataset, path)
    rows = dataset["rows"]
    if source.x.ndim != 2 or len(source.x) != rows or source.y.shape != (rows,) or len(source.ids) != rows:
        raise ValueError("source rows or array dimensions differ from the plan")
    if not np.issubdtype(source.x.dtype, np.number) or not np.issubdtype(source.y.dtype, np.integer):
        raise ValueError("source must expose numeric features and integer canonical labels")
    prepared_sha = dataset.get("prepared_sha256")
    if prepared_sha is not None and source.metadata.get("prepared_sha256") != prepared_sha:
        raise ValueError("prepared source SHA-256 differs from the plan")
    labels = np.bincount(source.y, minlength=len(vocabulary))
    if len(labels) != len(vocabulary):
        raise ValueError("source has labels outside the canonical vocabulary")
    distribution = dict(zip(vocabulary, labels.tolist(), strict=True))
    expected = dataset.get("distribution")
    if expected is not None and distribution != {str(key): value for key, value in expected.items()}:
        raise ValueError(f"source label distribution differs from the plan: {distribution}")
    source.metadata.update(
        name=dataset["name"],
        revision=dataset["revision"],
        classes=list(dataset["classes"]),
        label_mapping={key: index for index, key in enumerate(vocabulary)},
        distribution=distribution,
        license_reference=dataset.get("license_reference"),
        object_version=dataset.get("version_id"),
        rows=rows,
    )
    return source


def _verified_path(dataset: dict, path: Path | None) -> Path:
    if path is None or not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"immutable source unavailable: {path}")
    expected = dataset.get("sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(f"{dataset['name']} requires an immutable source SHA-256")
    if dataset.get("bytes", path.stat().st_size) != path.stat().st_size or sha256_path(path) != expected:
        raise ValueError(f"source byte size or SHA-256 mismatch: {dataset['name']}")
    return path


def _from_ordered_rows(dataset, rows) -> Source:
    """Materialize small/medium published ordinal streams using bounded-size buffers."""
    feature_names = dataset["features"]
    x = np.empty((dataset["rows"], len(feature_names)), dtype="<f4")
    y = np.empty(dataset["rows"], dtype="<i8")
    class_mapping = {str(label): idx for idx, label in enumerate(dataset["classes"])}
    count = 0
    for count, (values, label) in enumerate(rows, 1):
        if count > len(y) or len(values) != len(feature_names):
            raise ValueError("unexpected input row count or feature schema")
        try:
            x[count - 1] = values
            y[count - 1] = class_mapping[str(label)]
        except (ValueError, KeyError):
            raise ValueError(f"invalid feature or source label at row {count - 1}") from None
    if count != len(y) or not np.isfinite(x).all():
        raise ValueError("unexpected input row count or nonfinite features")
    ids = np.arange(count, dtype="<i8")
    return _array_source(dataset, x, y, ids)


def _array_source(dataset, x, y, ids):
    h = hashlib.sha256()
    for array in (x, y, ids):
        h.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return Source(
        x,
        y,
        ids,
        {
            "raw_sha256": dataset.get("sha256"),
            "prepared_sha256": h.hexdigest(),
            "prepared_digest_format": "contiguous little-endian float32 x, int64 y, int64 row IDs",
            "source": dataset.get("source"),
            "license": dataset.get("license"),
            "source_order": dataset["order"],
            "time_unit": dataset["time_unit"],
            "transformation": dataset["transformation"],
            "features": dataset["features"],
            "feature_dtype": "float32",
            "id": "zero-based published row index",
            "changepoints": dataset.get("changepoints", []),
            "drift_annotations": dataset.get("drift_annotations"),
        },
    )


def _airlines(dataset, path):
    path = _verified_path(dataset, path)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != [*dataset["features"], "Delay"]:
            raise ValueError("Airlines requires the original numeric scikit-multiflow CSV")
        return _from_ordered_rows(dataset, ((row[:-1], row[-1]) for row in rows))


def _electricity(dataset, path):
    path = _verified_path(dataset, path)
    with path.open(encoding="utf-8", newline="") as stream:
        schema = read_schema(stream)
        _validate_schema(schema, REAL_SOURCES["electricity"])
        return _from_ordered_rows(
            dataset,
            (
                ([row[name] for name in dataset["features"]], row["class"])
                for row in _iter_rows(stream, schema)
            ),
        )


def _insects(dataset, path):
    path = _verified_path(dataset, path)
    spec = SPECS[dataset["name"]]
    if dataset["sha256"] != spec["expected_sha256"] or tuple(map(str, dataset["classes"])) != (
        "2",
        "3",
        "4",
        "5",
        "11",
        "12",
    ):
        raise ValueError("INSECTS requires its pinned bytes and six original classes")
    return _from_ordered_rows(
        dataset,
        (
            ([features[name] for name in dataset["features"]], label)
            for _, features, label, _, _ in _insects_rows(path, filename=spec["filename"])
        ),
    )


def _synthetic(dataset, _path):
    rows = dataset["rows"]
    rng = np.random.default_rng(dataset["generator_seed"])
    count = len(dataset["classes"])
    if len(dataset["features"]) != count + 1:
        raise ValueError("smoke fixture requires one feature per class plus noise")
    ids = np.arange(rows, dtype="<i8")
    y = (ids + ids // 13) % count
    x = rng.normal(0, 0.15, (rows, count + 1)).astype("<f4")
    signal = y.copy()
    signal[rows // 2 :] = (signal[rows // 2 :] + 1) % count
    x[ids, signal] += 1.0
    source = _array_source(dataset, x, y, ids)
    if source.metadata["prepared_sha256"] != dataset.get("sha256"):
        raise ValueError("generated fixture differs from its pinned digest")
    source.metadata["raw_sha256"] = None
    return source


class _Utf8DiskIds(Sequence[str]):
    """Avoid keeping Python objects for the IDs of a multi-million-row stream."""

    def __init__(self, values: np.memmap):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return np.char.decode(self.values[key], "utf-8").tolist()
        return self.values[key].decode("utf-8")


def _zia_contract(dataset):
    from continual_bench.datasets.pinned_stream import DATASETS, PREQUENTIAL_FORMAT

    spec = DATASETS[dataset["name"]]
    if (
        dataset["revision"] != spec["revision"]
        or dataset["raw_sha256"] != spec["sha256"]
        or dataset.get("nodes_sha256") != spec.get("nodes_sha256")
        or dataset["classes"] != spec["classes"]
        or dataset["preparation"] != PREQUENTIAL_FORMAT
    ):
        raise ValueError("Zia plan diverges from the pinned raw source or transformation")
    return spec


def _zia_parquet(dataset, path):
    """External sort and chunked loading keep large prepared sources disk-backed."""
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq

    spec = _zia_contract(dataset)
    path = _verified_path(dataset, path)
    features = dataset["features"]
    columns = ["event_time", "event_id", "label", *features]
    with pq.ParquetFile(path) as source:
        schema = source.schema_arrow
        if (
            schema.names != columns
            or source.metadata.num_rows != dataset["rows"]
            or not pa.types.is_integer(schema.field("event_time").type)
            or not pa.types.is_string(schema.field("event_id").type)
            or not pa.types.is_integer(schema.field("label").type)
            or not all(
                pa.types.is_floating(schema.field(name).type) or pa.types.is_integer(schema.field(name).type)
                for name in features
            )
        ):
            raise ValueError("Zia prepared Parquet schema or row count differs from the plan")
    rows = dataset["rows"]
    storage = TemporaryDirectory(prefix="prequential-zia-")
    root = Path(storage.name)
    try:
        with duckdb.connect(
            config={"threads": 1, "memory_limit": "768MB", "temp_directory": str(root / "spill")}
        ) as con:
            con.from_parquet(str(path)).create_view("prepared")
            maximum, nulls = con.execute(
                """SELECT max(octet_length(encode(event_id))),
                          count(*) FILTER (WHERE event_id IS NULL OR event_id = '' OR event_time IS NULL)
                   FROM prepared"""
            ).fetchone()
            if nulls or maximum is None or not 0 < maximum <= dataset.get("max_id_bytes", 128):
                raise ValueError("invalid or missing stable IDs in Zia prepared source")
            # Sorted duplicate validation can spill; a global distinct hash table can exhaust memory.
            previous = None
            ordered_ids = con.execute("SELECT event_id FROM prepared ORDER BY event_id").to_arrow_reader(
                65_536
            )
            for batch in ordered_ids:
                column = batch.column(0)
                first, last = column[0].as_py(), column[-1].as_py()
                if first == previous or len(column.unique()) != len(column):
                    raise ValueError("duplicate stable IDs in Zia prepared source")
                previous = last
            x = np.memmap(root / "x", dtype="<f4", mode="w+", shape=(rows, len(features)))
            y = np.memmap(root / "y", dtype="<i8", mode="w+", shape=(rows,))
            ids = np.memmap(root / "ids", dtype=f"S{maximum}", mode="w+", shape=(rows,))
            batches = con.execute("SELECT * FROM prepared ORDER BY event_time,event_id").to_arrow_reader(
                65_536
            )
            offset = 0
            for batch in batches:
                end = offset + batch.num_rows
                if any(col.null_count for col in batch.columns):
                    raise ValueError("null Zia feature or label")
                y[offset:end] = batch.column("label").to_numpy()
                ids[offset:end] = [item.encode("utf-8") for item in batch.column("event_id").to_pylist()]
                for index, name in enumerate(features):
                    x[offset:end, index] = batch.column(name).to_numpy()
                if not np.isfinite(x[offset:end]).all():
                    raise ValueError("nonfinite Zia features")
                offset = end
            if offset != rows:
                raise ValueError("prepared Zia row count changed")
        return Source(
            x,
            y,
            _Utf8DiskIds(ids),
            {
                "raw_sha256": spec["sha256"],
                "prepared_sha256": dataset["sha256"],
                "prepared_digest_format": "Parquet file bytes",
                "nodes_sha256": spec.get("nodes_sha256"),
                "source": dataset["source"],
                "license": dataset["license"],
                "source_order": dataset["order"],
                "time_unit": dataset["time_unit"],
                "transformation": dataset["transformation"],
                "features": features,
                "feature_dtype": "float32",
                "id": "original event_id",
            },
            storage,
        )
    except BaseException:
        storage.cleanup()
        raise


def prepare_zia_campaign(config: dict, root: str | Path, *, scope: str = "full") -> dict:
    """Resolve pinned raw inputs into an immutable prepared campaign or ordered prefix."""
    from continual_bench.datasets import pinned_stream as zia

    resolved = deepcopy(config)
    dataset = resolved["dataset"]
    name = dataset["name"]
    if dataset["adapter"] != "zia_parquet" or name not in zia.DATASETS:
        raise ValueError("prepare-zia requires a registered pinned Zia campaign")
    _zia_contract(dataset)
    root = Path(root)
    manifest = zia.prepare(root, name, scope, preserve_ids=True)
    path, manifest_path = zia.input_paths(root, name, scope, preserve_ids=True)
    if manifest["features"] != dataset["features"]:
        raise ValueError("prepared feature columns differ from the Zia campaign")
    if dataset.get("sha256") not in (None, manifest["sha256"]):
        raise ValueError("prepared source conflicts with the campaign SHA-256")
    dataset.update(
        rows=manifest["rows"],
        bytes=manifest["bytes"],
        sha256=manifest["sha256"],
        prepared_sha256=manifest["sha256"],
        preparation_manifest_sha256=sha256_path(manifest_path),
        filename=str(path.relative_to(root)),
        distribution=manifest["distribution"],
        preparation_scope=scope,
    )
    if scope == "smoke":
        resolved["name"] += "-smoke"
        protocol = resolved["protocol"]
        block = max(1, manifest["rows"] // 10)
        protocol.update(
            initial_size=block,
            batch_size=block,
            label_delay=min(protocol.get("label_delay", 0), block // 10),
            evaluation_end=manifest["rows"],
            report_window=block,
            split_origin="Ordered prefix with ten blocks; scope-specific smoke geometry.",
            clock_note="Label availability is simulated; the prefix smoke scales the event delay.",
        )
        dataset.pop("s3_key", None)
        dataset.pop("version_id", None)
    return resolved


register_source("scikit_multiflow_airlines", _airlines)
register_source("openml_electricity", _electricity)
register_source("usp_insects_multiclass", _insects)
register_source("synthetic", _synthetic)
register_source("zia_parquet", _zia_parquet)
