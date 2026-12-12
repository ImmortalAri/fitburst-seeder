"""Estimate resolved peaks in a fast radio burst and run upstream fitburst."""
import argparse
import json
from pathlib import Path

from .fitting import compare, fit
from .replay import replay


def replay_run(folder):
    """Verify each saved trial directly, then check the scattering choice."""
    replay(folder)
    choice = folder / "choice.json"
    other = folder / "scattered"
    if not choice.exists() and not other.exists():
        return
    saved = json.loads(choice.read_text(encoding="utf-8"))
    if saved["nominal_p"] is None:
        raise RuntimeError("Gaussian replay passed. No valid scattering comparison was saved.")
    replay(other)
    trials = [json.loads((d / "result.json").read_text(encoding="utf-8")) for d in (folder, other)]
    if compare(*trials) != saved:
        raise ValueError("Scattering choice differs from the verified trial statistics")
    print("Verified scattering comparison. Selected", saved["selected"])


def main():
    parser = argparse.ArgumentParser(prog="seeder", description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)

    demo = actions.add_parser("demo", help="Generate and fit a synthetic burst")
    demo.add_argument("--case", choices=["pair", "train", "tail", "blend"], default="pair")
    demo.add_argument("--out", type=Path, default=Path("seeder-demo"), help="New demo directory")
    demo.add_argument("--input-only", action="store_true", help="Write a fresh observation without fitting it")

    run = actions.add_parser("fit", help="Fit a prepared NPZ or public Catalog 2 intensity HDF5 file")
    run.add_argument("path", type=Path)
    run.add_argument("--out", type=Path, help="New run directory (default: <input stem>-fit)")
    noise = run.add_mutually_exclusive_group()
    noise.add_argument("--offpulse", nargs=2, type=int, metavar=("START", "STOP"),
                       help="Signal-free columns, zero-based, stop excluded")
    noise.add_argument("--unit-noise", action="store_true",
                       help="Each good channel already has unit off-pulse RMS")
    run.add_argument("--upsample", nargs=2, type=int, metavar=("FREQ", "TIME"),
                     help="fitburst sub-bins per pixel (default: 8 in frequency, 4 in time)")
    run.add_argument("--components", dest="count", type=int, help="Override the detected peak count")
    run.add_argument("--fast", action="store_true",
                     help="Use fitburst's analytic Jacobian for a preview. Check with a standard fit.")
    run.add_argument("--initial", type=Path, help="Fit with a complete edited seed JSON")
    run.add_argument("--scatter", action=argparse.BooleanOptionalAction,
                     help="Compare fixed and free scattering (default unless using --initial)")

    check = actions.add_parser("replay", help="Refit a saved run directly with fitburst and verify it")
    check.add_argument("folder", type=Path)
    args = vars(parser.parse_args())
    action = args.pop("action")
    try:
        if action == "demo":
            from .demo import make_demo
            make_demo(**args)
        elif action == "replay":
            replay_run(**args)
        else:
            fit(**args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"seeder: {exc}\n")


if __name__ == "__main__":
    main()
