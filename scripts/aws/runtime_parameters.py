"""Compose CloudFormation parameters for the runtime stack from build outputs and overrides.

Usage: python scripts/aws/runtime_parameters.py build-output.json [overrides.json [parameter-keys.json]]
Overrides (optional JSON object) carry operator choices such as EnableStreaming or
MonthlyBudgetUsd; image digests, Git SHA and the control Lambda come only from the build.
When parameter keys are provided, overrides must be declared by the deployment template.
"""

import json
import sys
from pathlib import Path

BENCHMARK_PROFILE = {"BenchmarkVcpus": "1", "BenchmarkMemoryMiB": "2048"}
PINNED = {"GitSha", "RuntimeImage", "MlImage", "ControlCodeKey", "ControlCodeSha256"}


def compose(build: dict, overrides: dict | None = None, parameter_keys: set[str] | None = None) -> list[dict]:
    images = build["images"]
    values = {
        "GitSha": build["git_sha"],
        "RuntimeImage": f"{images['runtime']['repository']}@{images['runtime']['digest']}",
        "MlImage": f"{images['ml']['repository']}@{images['ml']['digest']}",
        "ControlCodeKey": build["control"]["key"],
        "ControlCodeSha256": build["control"]["code_sha256"],
    }
    for key, value in (overrides or {}).items():
        if key in PINNED:
            raise SystemExit(f"{key} is pinned by the build and cannot be overridden")
        if parameter_keys is not None and key not in parameter_keys:
            print(f"Ignoring runtime override absent from deployment template: {key}", file=sys.stderr)
            continue
        values[key] = str(value)
    # Normalize older S3 runtime overrides to the profile required by this deployment.
    values.update(BENCHMARK_PROFILE)
    return [{"ParameterKey": k, "ParameterValue": v} for k, v in sorted(values.items())]


if __name__ == "__main__":
    build = json.loads(Path(sys.argv[1]).read_text())
    overrides = json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else None
    parameter_keys = set(json.loads(Path(sys.argv[3]).read_text())) if len(sys.argv) > 3 else None
    print(json.dumps(compose(build, overrides, parameter_keys), indent=2))
