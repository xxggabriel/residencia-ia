"""Consulte o snapshot prequential no Athena e exporte CSVs para plots.

Use --plan para listar as tabelas e consultas sem acessar a AWS. Na primeira
execução, --prepare registra no Glue as localizações dos Parquets originais
e publica dois índices pequenos de metadados. As próximas consultas reutilizam
as tabelas. Para uso programático, importe AthenaAnalysis e passe workgroup,
use prepare() uma vez e use source(), select_jobs(), plot_queries() e query_csv().

Exemplo de consulta filtrada, após prepare():
    analysis = AthenaAnalysis(workgroup="primary")
    jobs = analysis.select_jobs(profile="airlines-upf", seed=42)
    events = analysis.source("factual", job_ids=jobs)
    analysis.query_csv(
        f"SELECT job_id, batch, count(*) AS eventos FROM {events} GROUP BY 1, 2",
        "eventos_por_lote.csv",
    )

Os CSVs agregados informam o número de execuções, a média entre seeds,
o desvio-padrão amostral e a quantidade de valores definidos. As curvas
mantêm a coorte original (lote factual, sufixo de teste ou janela móvel).
O CSV de cobertura inclui também as trajetórias ausentes do snapshot.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from itertools import batched
from pathlib import Path
from urllib.parse import urlsplit

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.config import Config
from botocore.exceptions import ClientError

from continual_bench.prequential.artifacts import REQUIRED_TABLES, SCHEMA, table_schemas

ROOT = Path(__file__).resolve().parents[2] / "state/prequential"
SNAPSHOT = "prequential-metrics--20261201t181805216562z"
DETAIL = (
    "alarms",
    "batches",
    "confusions",
    "continual",
    "costs",
    "decisions",
    "factual",
    "metrics",
    "per_class",
    "replay",
    "replay_probabilities",
    "resources",
    "retention",
    "versions",
)
TABLES = ("execucoes", "cobertura", *DETAIL)
QUALITY = (
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "balanced_accuracy",
    "log_loss",
    "brier",
    "average_precision",
    "roc_auc",
)
GROUP = "profile, dataset, revision, protocol, model, policy"
PARQUET = "org.apache.hadoop.hive.ql.io.parquet"
TYPES = {"string": "string", "int64": "bigint", "double": "double", "bool": "boolean"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_sql(tables, table, job_ids=None):
    """Return a relation with original fields and selected-run metadata."""
    require(table in DETAIL, f"Tabela de artefatos desconhecida: {table}")
    where = ""
    if job_ids is not None:
        job_ids = tuple(dict.fromkeys(job_ids))
        require(
            job_ids and all(re.fullmatch(r"[0-9a-f-]{36}", job) for job in job_ids),
            "Informe pelo menos um job_id válido.",
        )
        literal = ", ".join(f"'{job}'" for job in job_ids)
        where = f" WHERE p.job_id IN ({literal})"
    return (
        f"(SELECT p.*, e.profile, e.execution_round, e.batch_run_id, e.release_sha, "
        f"e.alpha AS unit_alpha, e.alpha_scope AS unit_alpha_scope, "
        f"e.runtime_seconds, e.queue_seconds FROM {tables[table]} p "
        f"JOIN {tables['execucoes']} e ON p.job_id = e.job_id{where})"
    )


def sql_queries(tables, job_ids=None):
    if job_ids is not None:
        job_ids = tuple(job_ids)
    detail = {table: source_sql(tables, table, job_ids) for table in DETAIL}
    factual_final = "cohort = 'factual' AND batch IS NULL AND version IS NULL"
    metrics = (
        "(SELECT profile, execution_round, campaign_id, batch_run_id, release_sha, job_id, "
        "dataset, revision, protocol, model, policy, seed, "
        "unit_alpha AS alpha, unit_alpha_scope AS alpha_scope, "
        f"run_id, cohort, support, {', '.join(QUALITY)}, payload_json, runtime_seconds, queue_seconds "
        f"FROM {detail['metrics']} data WHERE {factual_final})"
    )
    sources = {**detail, "execucoes": metrics}

    def stats(*metrics):
        return ",\n       ".join(
            f"avg({m}) AS {m}_mean, stddev_samp({m}) AS {m}_sd, count({m}) AS {m}_count" for m in metrics
        )

    def grouped(table, dimensions, *metrics, where=None):
        columns = f"{GROUP}, {dimensions}"
        condition = f"\nWHERE {where}" if where else ""
        return (
            f"SELECT {columns}, count(DISTINCT job_id) AS n_execucoes,\n       "
            f"{stats(*metrics)}\nFROM {sources[table]} data{condition}\n"
            f"GROUP BY {columns}\nORDER BY {columns}"
        )

    price = "unit_alpha_scope, unit_alpha"
    columns = f"{GROUP}, alpha_scope, alpha"
    queries = {
        "cobertura": f"SELECT * FROM {tables['cobertura']} ORDER BY {columns}, seed",
        "metricas_por_execucao": f"SELECT * FROM {metrics} data ORDER BY {columns}, seed",
        "qualidade_por_preco": grouped(
            "execucoes", "alpha_scope, alpha", *QUALITY, "runtime_seconds", "queue_seconds"
        ),
        "curvas_temporais": grouped(
            "metrics",
            f"{price}, cohort, batch, version",
            *QUALITY,
            where="batch IS NOT NULL",
        ),
        "replay_por_versao_lote": grouped("replay", f"{price}, version, batch", *QUALITY),
        "qualidade_por_classe": grouped(
            "per_class",
            f"{price}, label",
            "precision",
            "recall",
            "f1",
            "average_precision",
            "roc_auc",
            where=factual_final,
        ),
        "matrices_confusao": f"""
WITH cells AS (
    SELECT {GROUP}, {price}, label, prediction,
           sum("count") AS eventos, count(DISTINCT job_id) AS n_execucoes
    FROM {detail["confusions"]} data
    WHERE {factual_final}
    GROUP BY {GROUP}, {price}, label, prediction
)
SELECT *, cast(eventos AS double) /
          nullif(sum(eventos) OVER (PARTITION BY {GROUP}, {price}, label), 0) AS proporcao_por_classe
FROM cells
ORDER BY {GROUP}, {price}, label, prediction
""".strip(),
        "custos_por_preco": grouped("costs", f"{price}, scenario, alpha_scope, alpha", "cost"),
        "recursos": grouped("resources", f"{price}, metric, unit", "value"),
        "aprendizado_continual": grouped("continual", f"{price}, metric, reason, cohort", "value"),
    }
    if job_ids is not None:
        queries.pop("cobertura")
    return queries


def read_snapshot(export):
    checksums = dict(
        line.split(maxsplit=1)[::-1] for line in (export / "SHA256SUMS").read_text().splitlines()
    )
    for relative in (
        "manifesto.json",
        "origem.ndjson",
        "cobertura.csv",
        "metricas_gerais.csv",
    ):
        require(sha256(export / relative) == checksums[relative], f"Checksum inválido: {relative}")
    manifest = json.loads((export / "manifesto.json").read_text())
    with (export / "origem.ndjson").open() as source:
        origins = [json.loads(line) for line in source]
    metrics = read_csv(export / "metricas_gerais.csv")
    coverage = read_csv(export / "cobertura.csv")
    jobs = {row["job_id"]: row for row in origins}
    selected = [row[f"{row['selected_round']}_job_id"] for row in coverage if row["selected_round"]]
    expected = manifest["included"]
    require(
        len(metrics) == len(origins) == len(jobs) == len(selected) == expected
        and {row["job_id"] for row in metrics} == set(jobs) == set(selected)
        and len(coverage) == manifest["planned"],
        "Os três índices do snapshot divergem na cobertura das execuções.",
    )
    for row in coverage:
        selected_round = row["selected_round"]
        row["status_final"] = (
            "SUCCEEDED"
            if selected_round
            else (row["reexecucao_batch_status"] or row["original_batch_status"])
        )
    require(
        Counter(row["status_final"] for row in coverage)
        == Counter({"SUCCEEDED": expected, **manifest["not_included"]}),
        "A cobertura por status diverge do manifesto.",
    )
    for row in metrics:
        origin = jobs[row["job_id"]]
        require(
            row["cohort"] == "factual"
            and origin["batch_status"] == "SUCCEEDED"
            and all(
                row[key] == origin[key]
                for key in ("campaign_id", "batch_run_id", "profile", "execution_round", "release_sha")
            ),
            f"Proveniência divergente para {row['job_id']}",
        )
        (job,) = [attempt for attempt in origin["jobs"] if attempt["job_id"] == row["job_id"]]
        created, started, stopped = (job[key] for key in ("createdAt", "startedAt", "stoppedAt"))
        require(0 < created <= started <= stopped, f"Timestamps inválidos para {row['job_id']}")
        row.update(runtime_seconds=(stopped - started) / 1000, queue_seconds=(started - created) / 1000)
    return manifest, metrics, coverage, origins


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_parquet(rows, path, *, integers=(), doubles=()):
    schema = pa.schema(
        [
            (key, pa.int64() if key in integers else pa.float64() if key in doubles else pa.string())
            for key in rows[0]
        ]
    )
    types = {**dict.fromkeys(integers, int), **dict.fromkeys(doubles, float)}
    converted = [
        {key: None if value == "" else types.get(key, str)(value) for key, value in row.items()}
        for row in rows
    ]
    pq.write_table(pa.Table.from_pylist(converted, schema=schema), path, compression="zstd")


def glue_type(arrow_type):
    if pa.types.is_list(arrow_type):
        return f"array<{glue_type(arrow_type.value_type)}>"
    return TYPES[str(arrow_type)]


def table_input(name, location, schema):
    return {
        "Name": name,
        "TableType": "EXTERNAL_TABLE",
        "Parameters": {"EXTERNAL": "TRUE", "classification": "parquet"},
        "StorageDescriptor": {
            "Location": location,
            "Columns": [{"Name": col.name, "Type": glue_type(col.type)} for col in schema],
            "InputFormat": f"{PARQUET}.MapredParquetInputFormat",
            "OutputFormat": f"{PARQUET}.MapredParquetOutputFormat",
            "SerdeInfo": {"SerializationLibrary": f"{PARQUET}.serde.ParquetHiveSerDe"},
        },
    }


def upload_index(s3, bucket, key, path):
    checksum = base64.b64encode(bytes.fromhex(sha256(path))).decode("ascii")
    try:
        with path.open("rb") as stream:
            s3.put_object(
                Bucket=bucket,
                Key=key,
                Body=stream,
                IfNoneMatch="*",
                ChecksumSHA256=checksum,
            )
    except ClientError as exc:
        if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
            raise
        existing = s3.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
        require(existing.get("ChecksumSHA256") == checksum, f"Objeto divergente: s3://{bucket}/{key}")


def storage_contract(descriptor):
    keys = ("Location", "InputFormat", "OutputFormat")
    return (
        tuple(descriptor.get(key) for key in keys),
        [(col["Name"], col["Type"]) for col in descriptor["Columns"]],
        descriptor["SerdeInfo"]["SerializationLibrary"],
    )


def register_table(glue, database, table):
    try:
        glue.create_table(DatabaseName=database, TableInput=table)
    except glue.exceptions.AlreadyExistsException:
        current = glue.get_table(DatabaseName=database, Name=table["Name"])["Table"]
        require(
            current["TableType"] == table["TableType"]
            and current.get("PartitionKeys", []) == table.get("PartitionKeys", [])
            and current.get("Parameters", {}).get("projection.enabled") != "true"
            and storage_contract(current["StorageDescriptor"])
            == storage_contract(table["StorageDescriptor"]),
            f"Tabela Glue divergente: {database}.{table['Name']}",
        )


def load_artifact_locations(s3, bucket, origins):
    """Resolve original Parquet directories from each pinned successful attempt."""

    def load_attempt(origin):
        receipt = origin["selected_attempt"]
        with s3.get_object(Bucket=bucket, Key=receipt["key"], VersionId=receipt["version_id"])[
            "Body"
        ] as body:
            content = body.read()
        require(
            hashlib.sha256(content).hexdigest() == receipt["sha256"], f"Recibo divergente: {receipt['key']}"
        )
        document = json.loads(content)
        require(
            receipt["key"].endswith(f"/attempts/{document['attempt']}/receipt.json")
            and document["attempt"].startswith(f"{origin['job_id']}-")
            and document["schema"] == SCHEMA
            and document["campaign_id"] == origin["campaign_id"]
            and document["unit"] == origin["unit"],
            f"Recibo fora da coorte: {receipt['key']}",
        )
        tables = document["tables"]
        require(
            REQUIRED_TABLES <= tables.keys() <= set(DETAIL), f"Tabelas inválidas no recibo {receipt['key']}"
        )
        require(
            all(tables.get(name) == artifact for name, artifact in origin["metrics_sources"].items()),
            f"Artefatos divergentes do snapshot: {receipt['key']}",
        )
        partitions = []
        for name, artifact in tables.items():
            require(artifact["schema"] == SCHEMA, f"Esquema inesperado em {receipt['key']} ({name})")
            base = f"{receipt['key'].rsplit('/', 1)[0]}/tables/{name}/{artifact['artifact_sha256']}/"
            parts = {}
            for part in artifact["parts"]:
                key = part["key"]
                require(
                    key == f"{base}{key.rsplit('/', 1)[-1]}"
                    and re.fullmatch(r"part-[0-9]+\.parquet", key.rsplit("/", 1)[-1])
                    and part["uri"] == f"s3://{bucket}/{key}"
                    and part["version_id"]
                    and key not in parts,
                    f"Parquet original inválido: {key}",
                )
                parts[key] = (part["version_id"], part["size"])
            require(parts, f"Partes ausentes: {base}")
            partitions.append((name, base, parts))
        return origin["campaign_id"], origin["job_id"], partitions

    locations = {name: {} for name in DETAIL}
    expected = defaultdict(dict)
    with ThreadPoolExecutor(max_workers=24) as pool:
        for campaign, job, partitions in pool.map(load_attempt, origins):
            for name, base, parts in partitions:
                locations[name][job] = f"s3://{bucket}/{base}"
                require(base.rstrip("/") not in expected[campaign], f"Localização compartilhada: {base}")
                expected[campaign][base.rstrip("/")] = parts

    # Athena resolves the current S3 object. Reject stale versions and additional
    # files under registered locations before exposing the dataset in Glue.
    def verify_campaign(item):
        campaign, directories = item
        observed = defaultdict(dict)
        paginator = s3.get_paginator("list_object_versions")
        prefix = f"campaigns/{campaign}/{SCHEMA}/runs/"
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Versions", ()):
                if obj["IsLatest"]:
                    parent = "/".join(obj["Key"].split("/")[:10])
                    if parent in directories:
                        observed[parent][obj["Key"]] = (obj["VersionId"], obj["Size"])
        for parent, parts in directories.items():
            require(
                observed[parent] == parts, f"Versões ou conteúdo S3 divergentes em s3://{bucket}/{parent}/"
            )

    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(verify_campaign, expected.items()))
    return locations


def register_partitions(glue, database, table, locations):
    """Register the expected job_id partitions and verify the complete Glue mapping."""
    name = table["Name"]
    descriptor = table["StorageDescriptor"]

    def listed():
        partitions = glue.get_paginator("get_partitions").paginate(DatabaseName=database, TableName=name)
        return {
            partition["Values"][0]: storage_contract(partition["StorageDescriptor"])
            for page in partitions
            for partition in page["Partitions"]
        }

    expected = {
        job: storage_contract({**descriptor, "Location": location}) for job, location in locations.items()
    }
    existing = listed()
    require(
        all(expected.get(job) == value for job, value in existing.items()),
        f"Partições inesperadas no Glue: {database}.{name}",
    )
    missing = (job for job in locations if job not in existing)
    for batch in batched(missing, 100):
        result = glue.batch_create_partition(
            DatabaseName=database,
            TableName=name,
            PartitionInputList=[
                {"Values": [job], "StorageDescriptor": {**descriptor, "Location": locations[job]}}
                for job in batch
            ],
        )
        errors = [
            err
            for err in result.get("Errors", [])
            if err["ErrorDetail"]["ErrorCode"] != "AlreadyExistsException"
        ]
        require(not errors, f"Falha ao registrar partições de {database}.{name}: {errors}")
    require(listed() == expected, f"Partições incompletas ou divergentes em {database}.{name}")


def prepare_snapshot(session, export, database, prefix, names):
    manifest, metrics, coverage, origins = read_snapshot(export)
    bucket = manifest["bucket"]
    s3 = session.client("s3", config=Config(max_pool_connections=32, retries={"mode": "standard"}))
    glue = session.client("glue")
    locations = load_artifact_locations(s3, bucket, origins)
    require(
        len(locations["metrics"]) == manifest["included"], "Cobertura incompleta dos Parquets de métricas."
    )

    for name in DETAIL:
        table = table_input(name, f"s3://{bucket}/{prefix}/catalog/{name}/", table_schemas()[name])
        table["PartitionKeys"] = [{"Name": "job_id", "Type": "string"}]
        register_table(glue, database, table)
        register_partitions(glue, database, table, locations[name])

    context = (
        "profile",
        "execution_round",
        "campaign_id",
        "batch_run_id",
        "release_sha",
        "job_id",
        "dataset",
        "revision",
        "protocol",
        "model",
        "policy",
        "seed",
        "alpha",
        "alpha_scope",
        "run_id",
        "runtime_seconds",
        "queue_seconds",
    )
    index = [{field: row[field] for field in context} for row in metrics]
    with tempfile.TemporaryDirectory(prefix="prequential-athena-") as scratch:
        # Register the execution index last so its presence indicates publication completed.
        for name, rows, doubles in (
            ("cobertura", coverage, ("alpha",)),
            ("execucoes", index, ("alpha", "runtime_seconds", "queue_seconds")),
        ):
            path = Path(scratch) / f"{name}.parquet"
            write_parquet(rows, path, integers=("seed",), doubles=doubles)
            folder = f"{prefix}/index/{name}"
            upload_index(s3, bucket, f"{folder}/data.parquet", path)
            register_table(
                glue, database, table_input(name, f"s3://{bucket}/{folder}/", pq.read_schema(path))
            )
    return {name: len(jobs) for name, jobs in locations.items()}


def result_config(athena, workgroup, output_location):
    group = athena.get_work_group(WorkGroup=workgroup)["WorkGroup"]
    require(group["State"] == "ENABLED", f"Workgroup {workgroup} desabilitado. Escolha um com --workgroup.")
    config = group["Configuration"]
    require(
        not config.get("ManagedQueryResultsConfiguration", {}).get("Enabled"),
        f"Workgroup {workgroup} usa resultados gerenciados. Escolha um com saída no S3.",
    )
    if config.get("EnforceWorkGroupConfiguration"):
        effective = config.get("ResultConfiguration", {}).get("OutputLocation")
        request = {}
    else:
        effective = output_location
        request = {"ResultConfiguration": {"OutputLocation": output_location}}
    url = urlsplit(effective or "")
    require(url.scheme == "s3" and url.netloc, "Informe uma localização S3 para os resultados.")
    print(f"Athena {workgroup} | resultados em {effective}", file=sys.stderr)
    return request


def export_query(athena, s3, analysis, request, sql, path):
    query_id = athena.start_query_execution(
        QueryString=sql,
        WorkGroup=analysis.workgroup,
        QueryExecutionContext={"Catalog": "AwsDataCatalog", "Database": analysis.database},
        **request,
    )["QueryExecutionId"]
    deadline = time.monotonic() + analysis.timeout
    try:
        while True:
            execution = athena.get_query_execution(QueryExecutionId=query_id)["QueryExecution"]
            status = execution["Status"]
            if status["State"] == "SUCCEEDED":
                break
            if status["State"] in {"FAILED", "CANCELLED"}:
                raise RuntimeError(f"Athena {query_id}: {status.get('StateChangeReason', status['State'])}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Athena {query_id} excedeu {analysis.timeout}s")
            time.sleep(1)
    except (TimeoutError, KeyboardInterrupt):
        athena.stop_query_execution(QueryExecutionId=query_id)
        raise

    location = execution["ResultConfiguration"]["OutputLocation"]
    uri = urlsplit(location)
    require(uri.scheme == "s3" and uri.path.endswith(".csv"), f"Resultado CSV inválido: {location}")
    s3.download_file(uri.netloc, uri.path.lstrip("/"), str(path))
    stats = execution["Statistics"]
    print(f"{path.stem} | {query_id} | {stats.get('DataScannedInBytes', 0):,} bytes lidos", file=sys.stderr)
    return {"query_id": query_id, "sql": sql, "s3": location, "statistics": stats}


def verify_execution_csv(export, result, expected):
    intended = {row["job_id"] for row in read_csv(export / "metricas_gerais.csv")}
    observed = [row["job_id"] for row in read_csv(result)]
    require(
        len(observed) == expected and set(observed) == intended,
        "O Athena deve retornar exatamente as execuções selecionadas no snapshot.",
    )


class AthenaAnalysis:
    """Interactive Athena analysis for the completed cohort recorded in an export."""

    def __init__(
        self,
        export=ROOT / "exports" / SNAPSHOT,
        *,
        workgroup="continual-bench",
        database="continual_bench",
        region="us-east-1",
        profile=None,
        output_location=None,
        timeout=300,
        session=None,
    ):
        self.export = Path(export)
        self.manifest = json.loads((self.export / "manifesto.json").read_text())
        self.snapshot = self.manifest["id"]
        require(re.fullmatch(r"[a-z0-9-]+", self.snapshot), "ID do snapshot inválido.")
        require(re.fullmatch(r"[a-z][a-z0-9_]*", database), "Nome do banco Glue inválido.")
        require(timeout > 0, "O timeout precisa ser positivo.")
        self.database = database
        self.region = region
        self.profile = profile
        self.workgroup = workgroup
        self.timeout = timeout
        self._session = session
        self.digest = sha256(self.export / "SHA256SUMS")
        self.prefix = f"analytics/prequential-snapshots/{self.snapshot}/v2/{self.digest}"
        self.names = {
            name: f"preq_v2_{self.snapshot.replace('-', '_')}_{self.digest[:12]}_{name}" for name in TABLES
        }
        self.tables = {name: f'"{database}"."{physical}"' for name, physical in self.names.items()}
        self.output_location = (
            output_location or f"s3://{self.manifest['bucket']}/athena-results/{self.snapshot}/"
        )

    @cached_property
    def session(self):
        return (
            self._session
            if self._session is not None
            else boto3.Session(region_name=self.region, profile_name=self.profile)
        )

    @cached_property
    def athena(self):
        return self.session.client("athena")

    @cached_property
    def s3(self):
        return self.session.client("s3")

    @cached_property
    def result_request(self):
        return result_config(self.athena, self.workgroup, self.output_location)

    @cached_property
    def _jobs(self):
        with (self.export / "origem.ndjson").open() as source:
            return {row["job_id"]: row for row in map(json.loads, source)}

    def select_jobs(self, **filters):
        """Return selected job IDs matching exact metadata, e.g. profile, policy, seed or alpha."""
        fields = set(next(iter(self._jobs.values()))["unit"]) | {
            "job_id",
            "campaign_id",
            "profile",
            "execution_round",
            "batch_run_id",
            "release_sha",
        }
        require(
            filters.keys() <= fields, f"Filtros desconhecidos: {', '.join(sorted(filters.keys() - fields))}"
        )
        return tuple(
            job
            for job, row in self._jobs.items()
            if all(row.get(key, row["unit"].get(key)) == value for key, value in filters.items())
        )

    def _check_jobs(self, job_ids):
        if job_ids is None:
            return None
        jobs = tuple(dict.fromkeys(job_ids))
        require(jobs and set(jobs) <= self._jobs.keys(), "Selecione job_ids presentes no snapshot.")
        return jobs

    def source(self, table, *, job_ids=None):
        """Return a SQL relation for an original table with optional partition pruning by job_id."""
        return source_sql(self.tables, table, self._check_jobs(job_ids))

    def columns(self, table):
        """Return the Athena column types exposed by source(table)."""
        require(table in DETAIL, f"Tabela de artefatos desconhecida: {table}")
        return {
            **{col.name: glue_type(col.type) for col in table_schemas()[table]},
            **dict.fromkeys(
                ("job_id", "profile", "execution_round", "batch_run_id", "release_sha", "unit_alpha_scope"),
                "string",
            ),
            **dict.fromkeys(("unit_alpha", "runtime_seconds", "queue_seconds"), "double"),
        }

    def plot_queries(self, *, job_ids=None):
        """Return named SELECTs that produce plot-ready data."""
        return sql_queries(self.tables, self._check_jobs(job_ids))

    def prepare(self):
        """Validate S3 versions and register the original artifacts and lightweight indexes."""
        counts = prepare_snapshot(self.session, self.export, self.database, self.prefix, self.names)
        return counts

    @cached_property
    def _ready(self):
        glue = self.session.client("glue")
        try:
            glue.get_table(DatabaseName=self.database, Name=self.names["execucoes"])
        except glue.exceptions.EntityNotFoundException as exc:
            raise RuntimeError(
                "Snapshot ainda não registrado no Glue. Execute prepare() ou --prepare."
            ) from exc
        return True

    def query_csv(self, sql, path):
        """Execute a read query at Athena, write its CSV atomically and return execution metadata."""
        require(
            re.match(r"^\s*(?:--[^\n]*\n\s*|/\*.*?\*/\s*)*(?:SELECT|WITH)\b", sql, re.I | re.S),
            "A consulta SQL precisa começar com SELECT ou WITH.",
        )
        path = Path(path)
        require(path.suffix == ".csv" and not path.exists(), f"Informe um caminho .csv novo: {path}")
        request = self.result_request
        _ = self._ready
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".athena-csv-") as scratch:
            pending = Path(scratch) / path.name
            receipt = export_query(self.athena, self.s3, self, request, sql, pending)
            pending.rename(path)
        return receipt


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Exemplo: --prepare --workgroup primary --output-dir state/prequential/athena-plots",
    )
    parser.add_argument("--export", type=Path, default=ROOT / "exports" / SNAPSHOT)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Registra as partições dos Parquets originais e publica os índices de metadados.",
    )
    parser.add_argument(
        "--plan", action="store_true", help="Imprime o SQL e os nomes das tabelas sem usar AWS."
    )
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--plot", action="append", help="CSV predefinido. Repita para escolher mais de um.")
    choice.add_argument("--sql-file", type=Path, help="Consulta SELECT/WITH com os nomes listados em --plan.")
    parser.add_argument("--output-dir", type=Path, help="Diretório novo para os CSVs e a proveniência.")
    parser.add_argument("--output-location", help="Prefixo S3 para resultados quando o workgroup permitir.")
    parser.add_argument("--workgroup", default="continual-bench")
    parser.add_argument("--database", default="continual_bench")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--profile")
    parser.add_argument("--timeout", type=int, default=300, help="Limite por consulta, em segundos.")
    args = parser.parse_args()

    try:
        analysis = AthenaAnalysis(
            args.export,
            workgroup=args.workgroup,
            database=args.database,
            region=args.region,
            profile=args.profile,
            timeout=args.timeout,
            output_location=args.output_location,
        )
        snapshot = analysis.snapshot
        queries = analysis.plot_queries()
        if args.sql_file:
            sql = args.sql_file.read_text(encoding="utf-8-sig")
            require(
                re.match(r"^\s*(?:--[^\n]*\n\s*|/\*.*?\*/\s*)*(?:SELECT|WITH)\b", sql, re.I | re.S),
                "O arquivo SQL precisa conter uma consulta SELECT ou WITH.",
            )
            queries = {"consulta": sql}
        elif args.plot:
            unknown = set(args.plot) - queries.keys()
            require(not unknown, f"Plot desconhecido: {', '.join(sorted(unknown))}. Consulte --plan.")
            queries = {name: queries[name] for name in dict.fromkeys(["metricas_por_execucao", *args.plot])}

        if args.plan:
            print(
                json.dumps(
                    {
                        "snapshot": snapshot,
                        "execucoes_no_snapshot": analysis.manifest["included"],
                        "s3_artefatos": f"s3://{analysis.manifest['bucket']}/campaigns/",
                        "s3_indices": f"s3://{analysis.manifest['bucket']}/{analysis.prefix}/index/",
                        "s3_resultados_solicitado": analysis.output_location,
                        "workgroup": analysis.workgroup,
                        "tables": analysis.tables,
                        "source_columns": {name: analysis.columns(name) for name in DETAIL},
                        "queries": queries,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        target = args.output_dir or ROOT / "athena" / snapshot / time.strftime(
            "%Y%m%dt%H%M%Sz", time.gmtime()
        )
        require(not target.exists(), f"Diretório de saída já existe: {target}")
        if args.prepare:
            _ = analysis.result_request
            counts = analysis.prepare()
            print(f"Partições registradas: {json.dumps(counts, sort_keys=True)}", file=sys.stderr)

        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".athena-") as scratch:
            pending = Path(scratch) / "resultados"
            pending.mkdir()
            receipts = {}
            for name, sql in queries.items():
                path = pending / f"{name}.csv"
                receipts[name] = analysis.query_csv(sql, path)
                if name == "metricas_por_execucao":
                    verify_execution_csv(analysis.export, path, analysis.manifest["included"])
            (pending / "proveniencia.json").write_text(
                json.dumps(
                    {
                        "snapshot": snapshot,
                        "checksums_sha256": analysis.digest,
                        "execucoes_no_snapshot": analysis.manifest["included"],
                        "tables": analysis.tables,
                        "region": args.region,
                        "workgroup": args.workgroup,
                        "queries": receipts,
                    },
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )
            pending.rename(target)
        print(target.resolve())
        return 0
    except (ClientError, OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
