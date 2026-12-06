"""Download verified models and run XChroma from one command."""
import argparse
import sys
from pathlib import Path

from . import __version__


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="xchroma", description="Cell-type-specific 3D genome prediction",
        epilog="Use xchroma predict --help to predict directly from DNA and a cell type.")
    parser.add_argument("--version", action="version", version=f"XChroma {__version__}")
    parser.add_argument("command", choices=("predict", "download", "cells", "atac", "weights"), nargs="?",
                        help="predict: automatic weights + inference; download: cache weights; cells: list available cell types")
    # Pass subcommand arguments intact, including --help and --version errors.
    if not argv or argv[0] in ("-h", "--help", "--version"):
        parser.parse_args(argv)
        if not argv:
            parser.print_help()
        return
    args = parser.parse_args(argv[:1])
    remaining = argv[1:]
    if args.command == "predict":
        from .inference import main as predict
        return predict(remaining)
    if args.command in ("download", "cells"):
        return models_main(args.command, remaining)
    if args.command == "atac":
        from xatac.predict import main as predict_atac
        return predict_atac(remaining)
    # Preserve verify.main's original interface without changing scientific files.
    from xtrain.checkpoints.verify import main as verify
    original = sys.argv
    try:
        sys.argv = ["xchroma weights", *remaining]
        return verify()
    finally:
        sys.argv = original


def models_main(command, argv):
    parser = argparse.ArgumentParser(prog=f"xchroma {command}")
    parser.add_argument("--profile", choices=("mean", "ensemble"), default="mean",
                        help="mean: one averaged checkpoint per model (default); ensemble: original ten checkpoints")
    if command == "download":
        parser.add_argument("--cell-type", help="Also download this cell type's DNA-to-accessibility model")
        parser.add_argument("--cache-dir", type=Path)
        parser.add_argument("--offline", action="store_true", help="Verify cached files without network access")
    args = parser.parse_args(argv)
    from .weights import available_cell_types, ensure_contact_weights, ensure_cell_weights, canonical_cell_type
    try:
        if command == "cells":
            # The single-command predictor exposes the five calibrated website cells.
            # Other original xATAC ensembles remain available to advanced download users.
            print("\n".join(available_cell_types(profile="mean")))
            return
        if args.cell_type:
            canonical_cell_type(args.cell_type, profile=args.profile)
        records = [ensure_contact_weights(args.cache_dir, args.offline, profile=args.profile)]
        if args.cell_type:
            records.append(ensure_cell_weights(args.cell_type, args.cache_dir, args.offline, profile=args.profile))
        for record in records:
            print(f"Ready: {record['model_id']}")
            for path in record['paths']:
                print(path)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
