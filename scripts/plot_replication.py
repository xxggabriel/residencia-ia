"""Draw the replication figures from the result JSON files. Usage:

    python scripts/plot_replication.py reports/replication/upf-*.json reports/replication/cara-*.json \
        --output reports/replication/plots
"""

import argparse
import json
from pathlib import Path

from continual_bench.evaluation.replication_plots import (
    cara_figures,
    oracle_comparison_figures,
    schedule_figure,
    upf_figures,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/replication/plots"))
    args = parser.parse_args()
    upf, cara, schedules, comparisons = {}, {}, [], []
    for path in args.results:
        for entry in json.loads(path.read_text()):
            if "comparison" in entry:
                comparisons.append(entry)
            elif "accuracy_mean" in entry:
                schedules.append(entry)
            else:
                (upf if "trials" in entry else cara)[entry["dataset"]] = entry
    args.output.mkdir(parents=True, exist_ok=True)
    figures = [schedule_figure(entry) for entry in schedules]
    for entry in comparisons:
        figures += oracle_comparison_figures(entry)
    if upf:
        figures += upf_figures(list(upf.values()))
    if cara:
        figures += cara_figures(list(cara.values()))
    for name, figure in figures:
        figure.savefig(args.output / name, dpi=170, bbox_inches="tight")
        print(args.output / name)


if __name__ == "__main__":
    main()
