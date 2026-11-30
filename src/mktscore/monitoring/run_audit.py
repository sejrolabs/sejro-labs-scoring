"""Compare les distributions RFM d’une référence et d’une fenêtre observée."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from mktscore.models.temporal import FEATURES
from mktscore.monitoring.psi import population_stability


def run_audit(reference_path: Path, observed_path: Path, output: Path) -> None:
    reference = pd.read_csv(reference_path, usecols=FEATURES)
    observed = pd.read_csv(observed_path, usecols=FEATURES)
    report = {
        "reference": {"file": reference_path.name, "rows": len(reference)},
        "observed": {"file": observed_path.name, "rows": len(observed)},
        "features": {
            name: asdict(
                population_stability(
                    reference[name].to_numpy(dtype="float64"),
                    observed[name].to_numpy(dtype="float64"),
                )
            )
            for name in FEATURES
        },
    }
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--observed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_audit(args.reference, args.observed, args.output)


if __name__ == "__main__":
    main()
