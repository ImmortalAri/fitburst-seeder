"""Estimate resolved peaks in a fast radio burst and run upstream fitburst."""
import argparse
from pathlib import Path

from .fitting import fit


def main():
    parser = argparse.ArgumentParser(prog="seeder", description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)

    demo = actions.add_parser("demo", help="Generate and fit a synthetic burst")
    demo.add_argument("--case", choices=["pair", "tail", "blend"], default="pair")
    demo.add_argument("--out", type=Path, default=Path("seeder-demo"), help="New demo directory")

    run = actions.add_parser("fit", help="Fit a prepared NPZ or public Catalog 2 intensity HDF5 file")
    run.add_argument("path", type=Path)
    run.add_argument("--out", type=Path, required=True, help="New run directory")
    noise = run.add_mutually_exclusive_group(required=True)
    noise.add_argument("--offpulse", nargs=2, type=int, metavar=("START", "STOP"),
                       help="Signal-free columns, zero-based, stop excluded")
    noise.add_argument("--unit-noise", action="store_true",
                       help="Each good channel already has unit off-pulse RMS")
    run.add_argument("--upsample", nargs=2, type=int, required=True, metavar=("FREQ", "TIME"),
                     help="fitburst integration factors in frequency and time")
    run.add_argument("--components", dest="count", type=int, help="Override the detected peak count")
    run.add_argument("--initial", type=Path, help="Fit with a complete edited seed JSON")
    run.add_argument("--scatter", action="store_true", help="Compare fixed and free scattering")

    check = actions.add_parser("replay", help="Refit a saved run directly with fitburst and verify it")
    check.add_argument("folder", type=Path)
    args = vars(parser.parse_args())
    action = args.pop("action")
    try:
        if action == "demo":
            from .demo import make_demo
            make_demo(**args)
        elif action == "replay":
            from .replay import replay
            replay(**args)
        else:
            fit(**args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"seeder: {exc}\n")


if __name__ == "__main__":
    main()
