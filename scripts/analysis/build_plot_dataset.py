from __future__ import annotations

import argparse
from pathlib import Path

from common import DEFAULT_BUILD_ROOTS, build_plot_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Scan experiment outputs and build a plot-ready summary dataset.')
    parser.add_argument(
        '--roots',
        nargs='+',
        default=DEFAULT_BUILD_ROOTS,
        help='Experiment roots to scan. Defaults to output_1 ... output_5.')
    parser.add_argument(
        '--out-dir',
        required=True,
        help='Directory that will receive plot_ready_summary.{csv,json} and epoch_cache/.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, warnings, csv_path, json_path = build_plot_dataset(args.roots, args.out_dir)
    print(f'Collected {len(rows)} records')
    print(f'CSV: {Path(csv_path).resolve()}')
    print(f'JSON: {Path(json_path).resolve()}')
    print(f'Warnings: {len(warnings)} -> {(Path(args.out_dir) / "plotting_warnings.txt").resolve()}')


if __name__ == '__main__':
    main()
