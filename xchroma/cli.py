"""Thin command dispatcher; the verified prediction implementations are unchanged."""
import argparse
import sys

from . import __version__


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="xchroma", description="Cell-type-specific 3D genome prediction",
        epilog="Use xchroma COMMAND --help for the existing inference arguments.")
    parser.add_argument("--version", action="version", version=f"XChroma {__version__}")
    parser.add_argument("command", choices=("predict", "atac", "weights"), nargs="?",
                        help="predict: DNA + accessibility; atac: DNA-to-accessibility; weights: verify the contact ensemble")
    # Pass subcommand arguments intact, including --help and --version errors.
    if not argv or argv[0] in ("-h", "--help", "--version"):
        parser.parse_args(argv)
        if not argv:
            parser.print_help()
        return
    args = parser.parse_args(argv[:1])
    remaining = argv[1:]
    if args.command == "predict":
        from xtrain.predict import main as predict
        return predict(remaining)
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
