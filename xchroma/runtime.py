"""Bounded, reusable inference models; numerical rules match xtrain and xatac."""
import gc
from pathlib import Path
import time


class InferenceRuntime:
    """Keep at most one contact model and one accessibility model resident.

    Construction is lazy. In particular, reading a cached prediction never loads
    Torch or allocates GPU memory. Ensemble members replace weights in the same
    model slot, rather than retaining ten models in memory.
    """

    def __init__(self, device="auto", threads=8):
        if device not in ("auto", "cpu", "cuda") or not isinstance(threads, int) or threads < 1:
            raise ValueError("Use device='auto', 'cpu' or 'cuda' and positive threads")
        self.requested_device = device
        self.threads = threads
        self.device = None
        self._contact = self._atac = None
        self._contact_key = self._atac_key = None
        self._atac_config = self._atac_metadata = None
        self.closed = False

    def initialize(self):
        if self.closed:
            raise RuntimeError("Predictor is closed")
        import torch
        if self.device is None:
            self.device = ("cuda" if torch.cuda.is_available() else "cpu") if self.requested_device == "auto" else self.requested_device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        torch.set_num_threads(self.threads)
        torch.set_default_dtype(torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return self.device

    @staticmethod
    def _key(path):
        # Weights have already been verified against the registry by the caller.
        path = Path(path).resolve()
        stat = path.stat()
        return (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def contact_forward(self, x, bundle, record, save):
        import numpy as np
        import torch
        from xtrain.model import build_net
        from xtrain.predict import clean_state_dict
        device = self.initialize()
        if self._contact is None:
            self._contact = build_net().float().to(device).eval()
        tensor = torch.from_numpy(x[None].copy()).to(device)
        total = np.zeros((1000, 1000), dtype=np.float64)
        try:
            for checkpoint in bundle["paths"]:
                key = self._key(checkpoint)
                if key != self._contact_key:
                    self._contact_key = None
                    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    self._contact.load_state_dict(clean_state_dict(payload), strict=True)
                    del payload
                    self._contact_key = key
                started = time.monotonic()
                with torch.inference_mode(), torch.autocast(device_type=device, enabled=False):
                    prediction = self._contact(tensor)
                record["inference_executed"] = True
                if prediction.shape != (1, 1, 1000, 1000) or prediction.dtype != torch.float32:
                    raise ValueError("Unexpected contact-model output shape or dtype")
                values = prediction.detach().cpu().numpy()[0, 0]
                if not np.isfinite(values).all():
                    raise ValueError("Contact-model output contains nonfinite values")
                total += values.astype(np.float64)
                record["completed_members"].append({"path": str(checkpoint), "strict_load": True,
                    "elapsed_seconds": time.monotonic() - started})
                del prediction, values
                save()
            return total / len(bundle["paths"])
        finally:
            del tensor

    def _load_atac(self, checkpoint):
        import torch
        from xatac.model import DNA2ATAC, load_weights
        from xatac.io import sha256
        key = self._key(checkpoint)
        if self._atac_key == key:
            return self._atac, self._atac_metadata
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = dict(state["config"]["model"])
        config["grad_checkpoint"] = False
        self._atac_key = None
        if self._atac is None or config != self._atac_config:
            self._atac = None
            gc.collect()
            self._atac = DNA2ATAC(**config).eval().to(self.device)
            self._atac_config = config
        discarded = load_weights(self._atac, state["model"])
        metadata = dict(path=str(Path(checkpoint)), sha256=sha256(checkpoint), step=state.get("step"),
                        model_config=config, legacy_unused_head_keys_discarded=discarded)
        del state
        self._atac_metadata = metadata
        self._atac_key = key
        return self._atac, metadata

    def predict_atac(self, checkpoints, fasta, chrom, start, end, output,
                     device_name=None, assembly=None, xchroma_scale=None, gp99=None):
        """The xatac.predict recipe, with weights retained between calls."""
        import numpy as np
        import pysam
        import torch
        from xatac.io import DNA_LUT, encode_dna, sha256, write_json, write_npz
        from xatac.loss import predictions_scaling
        device = self.initialize()
        if device_name is not None and device_name != device:
            raise ValueError("Runtime device differs from the requested inference device")
        if start < 0 or end <= start:
            raise ValueError("Use a nonempty 0-based half-open interval")
        output = Path(output)
        if output.exists() or Path(str(output) + ".json").exists():
            raise FileExistsError(output)
        if (xchroma_scale is None) != (gp99 is None):
            raise ValueError("Provide both a fixed training-derived XChroma scale and gp99, or neither")
        if xchroma_scale is not None and (not np.isfinite([xchroma_scale, gp99]).all() or min(xchroma_scale, gp99) <= 0):
            raise ValueError("Input conversion parameters must be finite and positive")
        total, members, context = None, [], None
        with pysam.FastaFile(str(fasta)) as fa:
            for path in checkpoints:
                model, metadata = self._load_atac(path)
                seq_len = model.seq_len
                if end - start > seq_len:
                    raise ValueError("Requested interval exceeds native model context; no implicit tiling")
                left = start - (seq_len - (end - start)) // 2
                right = left + seq_len
                if left < 0 or chrom not in fa.references or right > fa.get_reference_length(chrom):
                    raise ValueError("Full model context extends beyond the reference")
                current = dict(chrom=chrom, start=left, end=right, display_offset=start - left)
                if context is not None and current != context:
                    raise ValueError("Ensemble members must share the same native DNA context")
                context = current
                code = encode_dna(fa.fetch(chrom, left, right))
                with torch.inference_mode(), torch.autocast(device_type=device, enabled=False):
                    native, _ = model(torch.from_numpy(DNA_LUT[code][None]).to(device))
                    counts = predictions_scaling(native[0, :, 0], model.track_mean).cpu().numpy()
                if not np.isfinite(counts).all() or (counts < 0).any():
                    raise FloatingPointError(f"Invalid inverse-scaled prediction from {path}")
                signal = counts[start - left:end - left].astype(np.float64)
                total = signal if total is None else total + signal
                members.append(dict(metadata))
                del native, counts, code
        if not members:
            raise ValueError("At least one checkpoint is required")
        signal = (total / len(members)).astype(np.float32)
        arrays = dict(signal=signal, valid=np.isfinite(signal), start=np.int64(start), end=np.int64(end))
        if xchroma_scale is not None:
            arrays["xchroma_input"] = (np.log1p(signal.astype(np.float64) * xchroma_scale) / gp99).astype(np.float32)
        write_npz(output, **arrays)
        write_json(Path(str(output) + ".json"), dict(
            status="PASS", assembly=assembly, chrom=chrom, start=start, end=end,
            coordinate_convention="0-based half-open", resolution_bp=1, context=context,
            units="insertion-site target signal after inverse model scaling",
            ensemble="Arithmetic mean of inverse-scaled per-base signals, not weights or scaled head values",
            precision="FP32 forward, FP64 ensemble accumulation, TF32 off", members=members,
            fasta=str(fasta), fasta_sha256=sha256(fasta), output_sha256=sha256(output),
            xchroma_conversion=None if xchroma_scale is None else dict(
                formula="log1p(signal * fixed_training_scale) / gp99", fixed_training_scale=xchroma_scale,
                gp99=gp99, signal_definition="Scaled predicted sites; not measured fragment coverage")))
        return signal

    def close(self):
        if self.closed:
            return
        was_initialized = self.device is not None
        self._contact = self._atac = None
        self._contact_key = self._atac_key = None
        self._atac_metadata = self._atac_config = None
        self.closed = True
        if was_initialized:
            gc.collect()
            if self.device == "cuda":
                import torch
                torch.cuda.empty_cache()
