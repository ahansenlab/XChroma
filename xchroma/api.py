"""Simple Python predictions with persistent models and local result reuse."""
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import SimpleNamespace


@dataclass(frozen=True)
class PredictionResult:
    output_dir: Path
    manifest: dict
    cache_hit: bool = False

    @property
    def matrix(self):
        """The 1000 × 1000 prediction in native ln(O/E), loaded on demand."""
        import numpy as np
        with np.load(self.output_dir / self.manifest["output"]["file"], allow_pickle=False) as data:
            return data["prediction"].copy()


class Predictor:
    """Predict multiple inputs while retaining one cell's models in memory.

    Use as a context manager, or call close() when finished. Models and weights
    are loaded only on a cache miss. A Predictor serializes its calls, so it never
    performs concurrent GPU forwards. No method opens a desktop folder.
    """

    def __init__(self, cell_type, *, device="auto", profile="mean", cache_dir=None,
                 offline=False, threads=8, cache_results=True):
        from .weights import canonical_cell_type
        from .runtime import InferenceRuntime
        self.cell_type = canonical_cell_type(cell_type, profile=profile)
        self.profile = profile
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.offline = bool(offline)
        self.cache_results = bool(cache_results)
        self.device = device
        self.threads = threads
        self._runtime = InferenceRuntime(device, threads)
        self._lock = Lock()
        self._closed = False

    @property
    def identity(self):
        """Registered model/calibration/code identity, without loading weights."""
        from .inference import prediction_identity
        return prediction_identity(self.cell_type, self.profile)

    def predict_gene(self, gene, *, assembly=None, out=None, no_plot=False):
        """Predict a gene's canonical TSS context (or an explicit reference point)."""
        return self.predict(gene=gene, assembly=assembly, out=out, no_plot=no_plot)

    def predict_fasta(self, path, *, out=None, no_plot=False):
        """Predict one exact 1,048,576-base FASTA/plain-DNA sequence."""
        return self.predict(fasta=path, out=out, no_plot=no_plot)

    def predict_region(self, genome_fa, region, *, assembly, out=None, no_plot=False):
        """Predict a 1-Mb 0-based half-open interval from an indexed reference."""
        return self.predict(fasta=genome_fa, region=region, assembly=assembly, out=out, no_plot=no_plot)

    def predict(self, *, gene=None, fasta=None, region=None, assembly=None, out=None, no_plot=False):
        from .inference import run, _region
        if (gene is None) == (fasta is None):
            raise ValueError("Provide exactly one gene or FASTA input")
        if gene is not None and not isinstance(gene, str):
            raise ValueError("Gene or coordinate input must be a string")
        if region is not None:
            if isinstance(region, str):
                region = _region(region)
            elif (isinstance(region, (tuple, list)) and len(region) == 3
                  and isinstance(region[0], str) and type(region[1]) is int and type(region[2]) is int):
                region = _region(f"{region[0]}:{region[1]}-{region[2]}")
            else:
                raise ValueError("Region must be chrom:start-end or a (chrom, start, end) tuple")
        args = SimpleNamespace(gene=gene, fasta=Path(fasta) if fasta is not None else None,
            region=region, assembly=assembly, center=None, cell_type=self.cell_type,
            out=Path(out) if out is not None else None, profile=self.profile,
            cache_dir=self.cache_dir, offline=self.offline, device=self.device, threads=self.threads,
            no_plot=bool(no_plot), no_open=True, no_cache=not self.cache_results,
            weights_dir=None, atac_dir=None, atac_npz=None, global_p99=None)
        with self._lock:
            if self._closed:
                raise RuntimeError("Predictor is closed")
            manifest = run(args, runtime=self._runtime)
        return PredictionResult(args.out.resolve(), manifest, bool(manifest.get("cache", {}).get("hit")))

    def close(self):
        with self._lock:
            if not self._closed:
                self._runtime.close()
                self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Predictor is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
