"""Computational study of shared learned fluxes for viscous Burgers' equation."""

import argparse
from pathlib import Path
import json
from burgers.config import ExperimentConfig
from burgers.study import ComputationStudy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Reduced verification configuration.")
    parser.add_argument("--output", type=Path, default=Path("results/computation_study"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--write-config", type=Path)
    args = parser.parse_args()
    config = ExperimentConfig.quick() if args.quick else ExperimentConfig()
    if args.write_config:
        args.write_config.write_text(json.dumps(config.to_dict(), indent=2) + "\n")
        return
    ComputationStudy(config, args.output, args.resume).run()


if __name__ == "__main__":
    main()
