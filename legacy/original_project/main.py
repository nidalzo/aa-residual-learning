"""Command-line entry point for the learned-flux Burgers experiment."""
import argparse
from pathlib import Path

from burgers.config import ExperimentConfig
from burgers.experiment import BurgersExperiment


def main():
    parser = argparse.ArgumentParser(description='Compare Burgers solvers with and without learned fluxes.')
    parser.add_argument('--quick', action='store_true', help='Run a small smoke test, not the full experiment.')
    parser.add_argument('--output', type=Path, help='Output directory (default: burgers_results or burgers_quick_results).')
    parser.add_argument('--no-plots', action='store_true', help='Skip saving plots.')
    args = parser.parse_args()
    config = ExperimentConfig.quick() if args.quick else ExperimentConfig()
    output = args.output or Path('burgers_quick_results' if args.quick else 'burgers_results')
    if args.quick:
        print('QUICK RUN: reduced data, grid, training, and step candidates; not comparable to the full experiment.', flush=True)
    BurgersExperiment(config, output, make_plots=not args.no_plots).run()


if __name__ == '__main__':
    main()
