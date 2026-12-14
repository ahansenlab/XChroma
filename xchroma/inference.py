"""Validated one-command inference using the unchanged XChroma implementations."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time


NATIVE_BP = 1_048_576
CONTACT_BP = 1_000_000
CROP_START = (NATIVE_BP - CONTACT_BP) // 2
CONTIG = "submitted_sequence"
from .weights import available_cell_types, canonical_cell_type

CELLS = available_cell_types()


def cell_type(value):
    try:
        return canonical_cell_type(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_sequence(path):
    """Read one exact native context, without padding, trimming or ambiguity conversion."""
    path = Path(path)
    if path.stat().st_size > NATIVE_BP * 4:
        raise ValueError("Sequence input exceeds the maximum file size")
    raw = path.read_bytes()
    lines = [line for line in raw.splitlines() if line]
    if not lines:
        raise ValueError("Sequence input is empty")
    header = None
    if lines[0].startswith(b">"):
        try:
            header = lines.pop(0)[1:].decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise ValueError("FASTA header must be UTF-8") from exc
        if not header:
            raise ValueError("FASTA requires a nonempty header")
    if any(line.startswith(b">") for line in lines):
        raise ValueError("Supply exactly one FASTA record, with its header before the sequence")
    sequence = b"".join(lines).upper()
    if len(sequence) != NATIVE_BP:
        raise ValueError(f"Sequence-only input must contain exactly {NATIVE_BP:,} DNA bases; no padding or trimming")
    _validate_bases(sequence)
    return sequence, {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
                      "format": "fasta" if header is not None else "plain_dna", "header": header,
                      "native_length_bp": len(sequence),
                      "sequence_sha256": hashlib.sha256(sequence).hexdigest()}


def _validate_bases(sequence):
    if set(sequence) - set(b"ACGTN"):
        raise ValueError("DNA must contain only A, C, G, T or N; internal spaces and other symbols are not accepted")


def _region(value):
    match = re.fullmatch(r"([^:\s]+):(\d+)-(\d+)", value.replace(",", ""))
    if not match:
        raise argparse.ArgumentTypeError("Use chrom:start-end in 0-based, half-open coordinates")
    chrom, start, end = match[1], int(match[2]), int(match[3])
    if end - start != CONTACT_BP:
        raise argparse.ArgumentTypeError("The requested interval must span exactly 1,000,000 bp")
    return chrom, start, end


def build_parser():
    parser = argparse.ArgumentParser(prog="xchroma predict",
        description="Predict a cell-type-specific 3D genome map from DNA, optionally with supplied ATAC.",
        epilog="Batch: xchroma predict --genes genes.txt --cell-type K562; or --bed regions.bed "
               "--genome-fa ref.fa --assembly hg38 --cell-type K562. Add --help to either command for batch options.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fasta", "--genome-fa", dest="fasta", type=Path,
                        help="One 1,048,576-base FASTA/plain-DNA sequence, or an indexed reference FASTA with --region")
    source.add_argument("--gene", help="Human or mouse gene, centered on its canonical TSS; or an assembly-qualified point such as 'mm10 chr8:127736230'")
    parser.add_argument("--center", choices=("midpoint", "tss"), default=None,
                        help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cell-type", type=cell_type, choices=CELLS, help="Predict accessibility from DNA; names are case-insensitive")
    mode.add_argument("--atac-dir", type=Path, help="Native log1p ATAC directory; requires --region and --assembly")
    mode.add_argument("--atac-npz", type=Path, help="Normalized xatac NPZ plus JSON sidecar; requires --region and --assembly")
    parser.add_argument("--out", type=Path,
                        help="Output directory (default: GENE_CELL or filename_CELL; adds _2, _3 if needed)")
    parser.add_argument("--region", type=_region, help="Exactly 1 Mb, 0-based half-open chrom:start-end")
    parser.add_argument("--assembly", help="Reference assembly, required with --region; gene defaults: human hg38, mouse mm39")
    parser.add_argument("--profile", choices=("mean", "ensemble"), default=None,
                        help="mean (default): published averaged weights; ensemble: ten original members per model")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true", help="Use only already verified local cached weights")
    parser.add_argument("--weights-dir", type=Path, help="Existing locked ten-member contact ensemble (implies --profile ensemble)")
    parser.add_argument("--global-p99", type=float, help="Source-global normalization, for --atac-dir only")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--no-plot", action="store_true", help="Save numerical prediction without a PNG image")
    parser.add_argument("--no-cache", action="store_true", help="Run inference without reading or saving the local result cache")
    parser.add_argument("--no-open", action="store_true", help="Do not open the result folder after prediction")
    return parser


def _safe_label(value):
    # Labels name one filesystem entry, never a path or a shell command.
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")[:120] or "prediction"


def _output_prefix(args, prepared=None):
    source = args.gene.strip().upper() if args.gene is not None else args.fasta.stem
    if prepared is not None:
        if "gene" in prepared:
            source = prepared["gene"]["symbol"]
        elif "position" in prepared:
            point = prepared["position"]
            source = f"{point['assembly']}_{prepared['output_coordinates']['chrom']}_{point['position']}"
        elif args.region is not None:
            chrom, start, end = args.region
            source = f"{source}_{args.assembly}_{chrom}_{start}-{end}"
    return f"{_safe_label(source)}_{args.cell_type or 'ATAC'}"


def _default_output(args):
    base = _output_prefix(args)
    candidate = Path(base)
    suffix = 2
    while os.path.lexists(candidate):
        candidate = Path(f"{base}_{suffix}")
        suffix += 1
    return candidate


def _open_output_directory(directory):
    """Ask the local desktop to open results; never fail a completed prediction."""
    import subprocess

    if any(os.environ.get(name) for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")):
        return False
    path = str(Path(directory).resolve())
    try:
        if sys.platform == "win32":
            os.startfile(path)
            return True
        if sys.platform == "darwin":
            command = ["open", path]
        elif sys.platform.startswith("linux") and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            command = ["xdg-open", path]
        else:
            return False
        subprocess.run(command, check=True, timeout=5, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except (OSError, subprocess.SubprocessError):
        print(f"Results are saved; could not open the folder automatically: {path}", file=sys.stderr)
        return False


def validate_inputs(args):
    """Fully validate user inputs before importing inference models or downloading weights."""
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    if args.weights_dir is not None and args.profile == "mean":
        raise ValueError("--weights-dir supplies the original ten-member ensemble; use --profile ensemble")
    args.profile = args.profile or ("ensemble" if args.weights_dir is not None else "mean")
    if args.global_p99 is not None:
        if args.atac_dir is None:
            raise ValueError("--global-p99 applies only to --atac-dir")
        if not math.isfinite(args.global_p99) or args.global_p99 <= 1e-6:
            raise ValueError("--global-p99 must be finite and greater than 1e-6")
    if args.out is None:
        args.out = _default_output(args)
    if os.path.lexists(args.out):
        raise FileExistsError(f"Output path already exists: {args.out}")
    ancestor = args.out.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise ValueError(f"Output parent is not a directory: {ancestor}")
    if args.gene is not None:
        if args.region is not None:
            raise ValueError("--gene determines its genomic interval and cannot be combined with --region")
        if args.cell_type is None:
            raise ValueError("--gene requires --cell-type; supplied ATAC modes require --fasta")
        if not args.gene.strip():
            raise ValueError("--gene requires a nonempty gene or coordinate query")
        from .genes import prepare_gene, prepare_position, reference_spec, parse_reference_query
        from .weights import model_identity
        default_reference = model_identity(args.cell_type, profile=args.profile).get("metadata", {}).get("default_reference", "hg38")
        query = parse_reference_query(args.gene, args.assembly or default_reference)
        if args.assembly is not None and reference_spec(args.assembly)["assembly"] != query["assembly"]:
            raise ValueError("Coordinate query and --assembly specify different reference builds")
        center = args.center or "tss"
        print(f"Resolving {args.gene} and its {query['assembly']} DNA context…", file=sys.stderr, flush=True)
        if query["kind"] == "position":
            if args.center is not None:
                raise ValueError("--center applies only to gene names")
            bundle = prepare_position(query["chrom"], query["position"], assembly=query["assembly"],
                                      cache_dir=args.cache_dir, offline=args.offline)
            metadata_key = "position"
        else:
            bundle = prepare_gene(query["gene"], center=center, assembly=query["assembly"],
                                  cache_dir=args.cache_dir, offline=args.offline)
            metadata_key = "gene"
        sequence, metadata, coordinates = bundle["sequence"], bundle[metadata_key], bundle["output_coordinates"]
        if not isinstance(sequence, bytes) or len(sequence) != NATIVE_BP:
            raise ValueError("Reference context must contain exactly 1,048,576 DNA bases")
        _validate_bases(sequence)
        spec = reference_spec(query["assembly"])
        allowed = {"chrM" if name == "MT" else "chr" + name for name in spec["primary"]}
        if (coordinates.get("assembly") != spec["assembly"] or coordinates.get("chrom") not in allowed
                or not all(type(coordinates.get(key)) is int for key in ("start", "end"))
                or coordinates["start"] < CROP_START or coordinates["end"] - coordinates["start"] != CONTACT_BP):
            raise ValueError("Reference output coordinates must describe a complete 1-Mb interval")
        if metadata.get("center0") != coordinates["start"] + CONTACT_BP // 2:
            raise ValueError("Reference center and output coordinates disagree")
        if metadata_key == "gene" and (metadata.get("center") != center or metadata.get("strand") not in (-1, 1)
                                      or not isinstance(metadata.get("symbol"), str) or not metadata["symbol"]):
            raise ValueError("Gene metadata and output coordinates disagree")
        context = metadata.get("native_context", {})
        expected_context = {"assembly": spec["assembly"], "chrom": coordinates["chrom"],
                            "start": coordinates["start"] - CROP_START, "end": coordinates["end"] + CROP_START}
        if not isinstance(context, dict) or any(context.get(key) != value for key, value in expected_context.items()):
            raise ValueError("Native reference context and predicted interval disagree")
        receipt = {"format": metadata_key + "_context", "requested_gene": args.gene,
            "sequence_sha256": hashlib.sha256(sequence).hexdigest(), "native_length_bp": len(sequence),
            "native_genomic_context": metadata["native_context"], "sequence_orientation": "genomic plus strand"}
        return {"sequence": sequence, "fasta": None, "assembly": "user_sequence", "chrom": CONTIG,
                "start": CROP_START, "end": CROP_START + CONTACT_BP, "input": receipt, "x": None,
                metadata_key: metadata, "output_coordinates": coordinates}
    if args.center is not None:
        raise ValueError("--center applies only to --gene")
    if not args.fasta.is_file():
        raise ValueError(f"Input file does not exist: {args.fasta}")
    if args.region is None:
        if args.cell_type is None:
            raise ValueError("Supplied ATAC requires --region and --assembly")
        if args.assembly is not None:
            raise ValueError("--assembly requires --region; standalone sequences use user_sequence coordinates")
        sequence, receipt = parse_sequence(args.fasta)
        return {"sequence": sequence, "fasta": None, "assembly": "user_sequence", "chrom": CONTIG,
                "start": CROP_START, "end": CROP_START + CONTACT_BP, "input": receipt, "x": None}
    if not args.assembly or not args.assembly.strip():
        raise ValueError("--assembly is required with --region")
    from xtrain.inputs import read_fasta_region, prepare_input, prepare_predicted_input
    chrom, start, end = args.region
    left, right = (start - CROP_START, end + CROP_START) if args.cell_type else (start, end)
    if left < 0:
        raise ValueError("Full DNA-to-accessibility context extends before the reference; no implicit padding")
    sequence, length = read_fasta_region(args.fasta, chrom, left, right)
    _validate_bases(sequence)
    receipt = {"path": str(args.fasta.resolve()), "format": "indexed_reference",
               "fasta_index_sha256": sha256(str(args.fasta) + ".fai"),
               "context": {"chrom": chrom, "start": left, "end": right}, "chromosome_length": length,
               "sequence_sha256": hashlib.sha256(sequence).hexdigest()}
    x = None
    if args.atac_dir is not None:
        x, prepared = prepare_input(args.fasta, args.atac_dir, chrom, start, end, args.global_p99)
        receipt["prepared"] = prepared
    elif args.atac_npz is not None:
        x, prepared = prepare_predicted_input(args.fasta, args.atac_npz, args.assembly, chrom, start, end)
        receipt["prepared"] = prepared
    if x is not None:
        _validate_tensor(x)
    if args.cell_type:
        # Freeze the selected native context. Inference must use the same bytes
        # that were hashed for cache identity, even if the reference is edited.
        coordinates = {"assembly": args.assembly, "chrom": chrom, "start": start, "end": end}
        return {"sequence": sequence, "fasta": None, "assembly": "user_sequence", "chrom": CONTIG,
                "start": CROP_START, "end": CROP_START + CONTACT_BP, "input": receipt, "x": None,
                "output_coordinates": coordinates}
    return {"sequence": None, "fasta": args.fasta.resolve(), "assembly": args.assembly,
            "chrom": chrom, "start": start, "end": end, "input": receipt, "x": x}


def _validate_tensor(x):
    import numpy as np
    if x.shape != (5, CONTACT_BP) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Prepared input must be finite float32 with shape (5, 1000000)")


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _save_record(path, record):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_jsonable(record), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _source_hashes():
    base = Path(__file__).resolve().parent.parent
    files = ("xchroma/inference.py", "xchroma/runtime.py", "xtrain/model.py", "xtrain/inputs.py", "xtrain/predict.py",
             "xtrain/checkpoints/verify.py", "xtrain/checkpoints/current_model.json",
             "xatac/predict.py", "xatac/model.py", "xatac/io.py", "xatac/loss.py", "xatac/config.json")
    return {name: sha256(base / name) for name in files}


def _write_fasta(fasta, sequence):
    heading = (">" + CONTIG + "\n").encode("ascii")
    fasta.write_bytes(heading + sequence + b"\n")
    Path(str(fasta) + ".fai").write_text(f"{CONTIG}\t{len(sequence)}\t{len(heading)}\t{len(sequence)}\t{len(sequence) + 1}\n")
    return fasta


def _contact_weights(args):
    if args.weights_dir is None:
        from .weights import ensure_contact_weights
        return ensure_contact_weights(cache_dir=args.cache_dir, offline=args.offline, profile=args.profile)
    from xtrain.checkpoints.verify import read_manifest, verify_weights
    manifest = read_manifest()
    members = verify_weights(args.weights_dir, manifest)
    return {"directory": args.weights_dir.resolve(), "paths": [Path(m["path"]) for m in members],
            "model_id": manifest["release_id"], "profile": "ensemble", "assets": members,
            "cell_type": None, "calibration": None}


def _check_members(bundle, profile):
    expected = 1 if profile == "mean" else 10
    if len(bundle["paths"]) != expected:
        raise ValueError(f"Profile {profile!r} requires {expected} checkpoints, got {len(bundle['paths'])}")


def _contact_forward(x, bundle, device, record, save):
    import numpy as np
    import torch
    from xtrain.model import build_net
    from xtrain.predict import clean_state_dict
    net = tensor = prediction = None
    try:
        net = build_net().float().to(device).eval()
        tensor = torch.from_numpy(x[None].copy()).to(device)
        total = np.zeros((1000, 1000), dtype=np.float64)
        for checkpoint in bundle["paths"]:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            net.load_state_dict(clean_state_dict(payload), strict=True)
            del payload
            started = time.monotonic()
            with torch.inference_mode(), torch.autocast(device_type=device, enabled=False):
                prediction = net(tensor)
            record["inference_executed"] = True
            if prediction.shape != (1, 1, 1000, 1000) or prediction.dtype != torch.float32:
                raise ValueError("Unexpected contact-model output shape or dtype")
            values = prediction.detach().cpu().numpy()[0, 0]
            if not np.isfinite(values).all():
                raise ValueError("Contact-model output contains nonfinite values")
            total += values.astype(np.float64)
            record["completed_members"].append({"path": str(checkpoint), "strict_load": True,
                "elapsed_seconds": time.monotonic() - started})
            prediction = None
            del values
            save()
        return total / len(bundle["paths"])
    finally:
        del net, tensor, prediction
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


def _run_inference(args, prepared, runtime=None):
    prefix = _output_prefix(args, prepared)
    files = {"prediction": f"{prefix}_prediction.npz", "manifest": f"{prefix}_manifest.json"}
    if not args.no_plot:
        files["plot"] = f"{prefix}_3D_genome.png"
    if prepared["sequence"] is not None:
        files["native_context"] = f"{prefix}_DNA.fasta"
    if args.cell_type:
        files["accessibility"] = f"{prefix}_accessibility.npz"
    import numpy as np
    import torch
    from xtrain.checkpoints.verify import read_manifest
    sources = _source_hashes()
    if "gene" in prepared:
        sources["xchroma/genes.py"] = sha256(Path(__file__).with_name("genes.py"))
    if sources["xtrain/model.py"] != read_manifest()["architecture"]["sha256"]:
        raise ValueError("Contact model source differs from the architecture bound to the weights")
    device = runtime.initialize() if runtime is not None else (("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=False)
    internal_coordinates = {key: prepared[key] for key in ("assembly", "chrom", "start", "end")}
    output_coordinates = prepared.get("output_coordinates", internal_coordinates)
    record = {"status": "INPUTS_VERIFIED", "started_utc": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile, "cell_type": args.cell_type, "source_sha256": sources, "files": files,
        **output_coordinates, "coordinate_convention": "0-based half-open",
        "resolution_bp": 1000, "input": prepared["input"], "inference_executed": False,
        "completed_members": [], "runtime": {"python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "device": device, "threads": args.threads,
            "forward_dtype": "float32", "accumulation_dtype": "float64", "autocast": False, "tf32": False}}
    if "gene" in prepared:
        record["gene"] = prepared["gene"]
        record["internal_sequence_coordinates"] = internal_coordinates
        record["internal_coordinate_convention"] = f"0-based half-open offsets in {files['native_context']}"
    if "position" in prepared:
        record["position"] = prepared["position"]
        record["internal_sequence_coordinates"] = internal_coordinates
    receipt_path = args.out / files["manifest"]
    save = lambda: _save_record(receipt_path, record)
    save()
    try:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if prepared["sequence"] is not None:
            prepared["fasta"] = _write_fasta(args.out / files["native_context"], prepared.pop("sequence"))
            record["input"]["canonical_fasta_sha256"] = sha256(prepared["fasta"])
            record["input"]["coordinates_note"] = (
                f"Accessibility and prepared-input metadata use local sequence offsets; {files['prediction']} and this manifest use {output_coordinates['assembly']} genomic coordinates"
                if "output_coordinates" in prepared else "Offsets in the submitted sequence, not genomic coordinates")
        record["status"] = "RESOLVING_WEIGHTS"
        save()
        print(f"Resolving verified {args.profile} weights…", file=sys.stderr, flush=True)
        contact = _contact_weights(args)
        _check_members(contact, args.profile)
        record["contact_weights"] = _jsonable(contact)
        record["model_id"] = contact["model_id"]
        if args.cell_type:
            from .weights import ensure_cell_weights
            from xatac.predict import predict as predict_atac
            from xtrain.inputs import prepare_predicted_input
            cell = ensure_cell_weights(args.cell_type, cache_dir=args.cache_dir,
                                       offline=args.offline, profile=args.profile)
            _check_members(cell, args.profile)
            calibration = cell.get("calibration")
            if not isinstance(calibration, dict):
                raise ValueError("This cell profile needs an unambiguous registered calibration")
            scale, gp99 = calibration.get("xchroma_scale"), calibration.get("gp99")
            if not all(isinstance(v, (float, int)) and math.isfinite(v) and v > 0 for v in (scale, gp99)):
                raise ValueError("Registered xchroma_scale and gp99 must be finite and positive")
            record["accessibility_weights"] = _jsonable(cell)
            record["calibration"] = _jsonable(calibration)
            record["status"] = "PREDICTING_ACCESSIBILITY"
            save()
            print(f"Predicting {args.cell_type} accessibility on {device}…", file=sys.stderr, flush=True)
            atac_path = args.out / files["accessibility"]
            with torch.autocast(device_type=device, enabled=False):
                predict_accessibility = runtime.predict_atac if runtime is not None else predict_atac
                signal = predict_accessibility(cell["paths"], prepared["fasta"], prepared["chrom"],
                    prepared["start"], prepared["end"], atac_path, device_name=device,
                    assembly=prepared["assembly"], xchroma_scale=scale, gp99=gp99)
            del signal
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            prepared["x"], input_receipt = prepare_predicted_input(prepared["fasta"], atac_path,
                prepared["assembly"], prepared["chrom"], prepared["start"], prepared["end"])
            record["input"]["prepared"] = input_receipt
        _validate_tensor(prepared["x"])
        record["status"] = "PREDICTING_3D_GENOME"
        save()
        print(f"Predicting the 3D genome on {device}…", file=sys.stderr, flush=True)
        mean = (runtime.contact_forward(prepared.pop("x"), contact, record, save) if runtime is not None
                else _contact_forward(prepared.pop("x"), contact, device, record, save))
        record["inference_executed"] = True
        output = args.out / files["prediction"]
        temporary = output.with_name(f".{output.name}.tmp")
        gene_arrays = {}
        if "gene" in prepared:
            gene = prepared["gene"]
            gene_arrays = {"gene_symbol": np.array(gene["symbol"]), "center_mode": np.array(gene["center"]),
                "center_position": np.int64(gene["center0"]), "gene_strand": np.int8(gene["strand"])}
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, prediction=mean, chrom=np.array(output_coordinates["chrom"]),
                start=np.array(output_coordinates["start"]), end=np.array(output_coordinates["end"]), bin_bp=np.array(1000),
                assembly=np.array(output_coordinates["assembly"]), value_space=np.array("native ln(O/E)"),
                model_id=np.array(contact["model_id"]), profile=np.array(args.profile),
                cell=np.array(args.cell_type or ""), **gene_arrays)
        temporary.replace(output)
        record["output"] = {"file": output.name, "sha256": sha256(output), "shape": list(mean.shape),
            "dtype": str(mean.dtype), "value_space": "native ln(O/E)",
            "contact_forward_count": len(contact["paths"]),
            "aggregation": "single published averaged checkpoint" if args.profile == "mean" else "arithmetic mean of ten output maps"}
        del mean
        if not args.no_plot:
            from .render import render_prediction
            png = args.out / files["plot"]
            display = render_prediction(output, png)
            record["plot"] = {"file": png.name, "sha256": sha256(png), "display": display}
        record["status"] = "COMPLETE"
        record["completed_utc"] = datetime.now(timezone.utc).isoformat()
    except BaseException as exc:
        record.update(status="FAILED", error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        if device == "cuda":
            record["runtime"]["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            record["runtime"]["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        save()
    return record


def prediction_identity(cell, profile="mean"):
    """Return the registered scientific identity without loading model weights."""
    from .weights import model_identity
    return {"schema_version": 1, "models": model_identity(cell, profile=profile),
            "source_sha256": _source_hashes(), "value_space": "native ln(O/E)",
            "forward_dtype": "float32", "accumulation_dtype": "float64", "tf32": False}


def _cache_identity(args, prepared):
    coordinates = prepared.get("output_coordinates", {key: prepared[key] for key in ("assembly", "chrom", "start", "end")})
    return {"prediction": prediction_identity(args.cell_type, args.profile),
            "sequence_sha256": prepared["input"]["sequence_sha256"],
            "coordinates": coordinates,
            "native_context": prepared["input"].get("native_genomic_context", prepared["input"].get("context")),
            "native_length_bp": NATIVE_BP, "contact_bin_bp": 1000}


def _cached_result(args, prepared, matrix, producer, identity, key):
    """Write fresh request metadata around a verified cached numerical map."""
    import numpy as np
    prefix = _output_prefix(args, prepared)
    files = {"prediction": f"{prefix}_prediction.npz", "manifest": f"{prefix}_manifest.json"}
    args.out.mkdir(parents=True, exist_ok=False)
    internal = {name: prepared[name] for name in ("assembly", "chrom", "start", "end")}
    coordinates = prepared.get("output_coordinates", internal)
    record = {"status": "WRITING_CACHED_RESULT", "started_utc": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile, "cell_type": args.cell_type, "files": files, **coordinates,
        "source_sha256": identity["prediction"]["source_sha256"],
        "coordinate_convention": "0-based half-open", "resolution_bp": 1000,
        "input": prepared["input"], "inference_executed": False, "completed_members": [],
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "device": "cache"},
        "model_id": producer["model_id"], "calibration": identity["prediction"]["models"]["accessibility"]["calibration"],
        "cache": {"hit": True, "key": key, "producer": producer,
                  "note": "Reused the final numerical prediction; accessibility was not recomputed."}}
    receipt = args.out / files["manifest"]
    try:
        if prepared["sequence"] is not None:
            files["native_context"] = f"{prefix}_DNA.fasta"
            fasta = _write_fasta(args.out / files["native_context"], prepared["sequence"])
            record["input"]["canonical_fasta_sha256"] = sha256(fasta)
        extra = {}
        if "gene" in prepared:
            gene = prepared["gene"]
            record["gene"] = gene
            record["internal_sequence_coordinates"] = internal
            extra = {"gene_symbol": np.array(gene["symbol"]), "center_mode": np.array(gene["center"]),
                     "center_position": np.int64(gene["center0"]), "gene_strand": np.int8(gene["strand"])}
        if "position" in prepared:
            record["position"] = prepared["position"]
            record["internal_sequence_coordinates"] = internal
        output = args.out / files["prediction"]
        temporary = output.with_name("." + output.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, prediction=matrix, **{name: np.array(value) for name, value in coordinates.items()},
                bin_bp=np.array(1000), value_space=np.array("native ln(O/E)"), model_id=np.array(producer["model_id"]),
                profile=np.array(args.profile), cell=np.array(args.cell_type), **extra)
        temporary.replace(output)
        record["output"] = {"file": output.name, "sha256": sha256(output), "shape": list(matrix.shape),
            "dtype": str(matrix.dtype), "value_space": "native ln(O/E)", "contact_forward_count": 0,
            "aggregation": producer["aggregation"]}
        if not args.no_plot:
            from .render import render_prediction
            files["plot"] = f"{prefix}_3D_genome.png"
            png = args.out / files["plot"]
            display = render_prediction(output, png)
            record["plot"] = {"file": png.name, "sha256": sha256(png), "display": display}
        record.update(status="COMPLETE", completed_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        record.update(status="FAILED", error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        _save_record(receipt, record)
    return record


def run(args, *, runtime=None):
    """Validate, reuse a verified local map or run inference, and save results."""
    prepared = validate_inputs(args)
    cache_enabled = (args.cell_type is not None and args.weights_dir is None
                     and not getattr(args, "no_cache", False))
    if not cache_enabled:
        return _run_inference(args, prepared, runtime=runtime)
    from .result_cache import ResultCache
    identity = _cache_identity(args, prepared)
    with ResultCache(args.cache_dir).locked(identity) as entry:
        cached = entry.read()
        if cached is not None:
            print("Reusing verified local prediction…", file=sys.stderr, flush=True)
            return _cached_result(args, prepared, *cached, identity, entry.key)
        record = _run_inference(args, prepared, runtime=runtime)
        # Cache only scientifically complete numerical results; plotting and
        # request labels are regenerated on each hit and are never replayed.
        import numpy as np
        with np.load(args.out / record["output"]["file"], allow_pickle=False) as arrays:
            matrix = arrays["prediction"].copy()
        provenance = {name: record[name] for name in ("model_id", "profile", "cell_type", "runtime", "completed_utc")}
        provenance.update(calibration=record.get("calibration"), aggregation=record["output"]["aggregation"],
                          scientific_identity=identity["prediction"])
        try:
            entry.write(matrix, provenance)
            record["cache"] = {"hit": False, "key": entry.key, "stored": True}
        except OSError as exc:
            record["cache"] = {"hit": False, "key": entry.key, "stored": False, "error": str(exc)}
            print(f"Prediction completed; local result cache could not be written: {exc}", file=sys.stderr)
        _save_record(args.out / record["files"]["manifest"], record)
        return record


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        record = run(args)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        print(f"xchroma predict: {exc}", file=sys.stderr)
        return 1
    directory = args.out.resolve()
    print(f"Result folder: {directory}")
    print(f"Prediction: {directory / record['output']['file']}")
    if "plot" in record:
        print(f"3D genome image: {directory / record['plot']['file']}")
    print(f"Provenance: {directory / record['files']['manifest']}")
    if not args.no_open:
        _open_output_directory(directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
