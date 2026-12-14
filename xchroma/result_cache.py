"""Content-addressed local numerical results with locking and integrity checks."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def identity_key(identity):
    return hashlib.sha256(_canonical(identity)).hexdigest()


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class CacheEntry:
    def __init__(self, directory, identity):
        self.directory = directory
        self.identity = identity
        self.key = identity_key(identity)

    def read(self):
        """Return verified map and producer provenance; a damaged entry is a miss."""
        import numpy as np
        receipt_path, data_path = self.directory / "manifest.json", self.directory / "matrix.npy"
        try:
            if any(path.is_symlink() or not path.is_file() for path in (receipt_path, data_path)):
                return None
            if receipt_path.stat().st_size > 2_000_000 or data_path.stat().st_size > 8_100_000:
                return None
            receipt = json.loads(receipt_path.read_bytes())
            if not isinstance(receipt, dict):
                return None
            if (receipt.get("schema_version") != 1 or receipt.get("key") != self.key
                    or receipt.get("identity") != self.identity or receipt.get("bytes") != data_path.stat().st_size
                    or receipt.get("sha256") != _hash(data_path)):
                return None
            # Inspect the on-disk shape before allocating an array. A corrupted
            # header must not turn an 8-MB cache file into an enormous allocation.
            matrix = np.load(data_path, allow_pickle=False, mmap_mode="r")
            if (not isinstance(matrix, np.ndarray) or matrix.shape != (1000, 1000)
                    or matrix.dtype != np.float64 or not np.isfinite(matrix).all()):
                return None
            provenance = receipt.get("provenance")
            if not isinstance(provenance, dict):
                return None
            if "prediction" in self.identity:
                models = self.identity["prediction"]["models"]
                aggregation = ("single published averaged checkpoint" if models["profile"] == "mean"
                               else "arithmetic mean of ten output maps")
                if (provenance.get("model_id") != models["contact"]["model_id"]
                        or provenance.get("profile") != models["profile"]
                        or provenance.get("cell_type") != models["cell_type"]
                        or provenance.get("aggregation") != aggregation):
                    return None
                if ("scientific_identity" in provenance
                        and provenance["scientific_identity"] != self.identity["prediction"]):
                    return None
            return matrix.copy(), provenance
        except (OSError, ValueError, TypeError, KeyError, EOFError):
            return None

    def write(self, matrix, provenance):
        """Publish a numerical result atomically while the caller holds the lock."""
        import numpy as np
        if matrix.shape != (1000, 1000) or matrix.dtype != np.float64 or not np.isfinite(matrix).all():
            raise ValueError("Only finite float64 1000×1000 predictions may enter the result cache")
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.directory.is_symlink():
            raise ValueError("Prediction cache directory must not be a symbolic link")
        temporary = []
        try:
            fd, name = tempfile.mkstemp(prefix=".matrix-", suffix=".npy", dir=self.directory)
            data = Path(name)
            temporary.append(data)
            with os.fdopen(fd, "wb") as stream:
                np.save(stream, matrix, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            receipt = {"schema_version": 1, "key": self.key, "identity": self.identity,
                       "bytes": data.stat().st_size, "sha256": _hash(data), "provenance": provenance}
            fd, name = tempfile.mkstemp(prefix=".manifest-", suffix=".json", dir=self.directory)
            metadata = Path(name)
            temporary.append(metadata)
            with os.fdopen(fd, "wb") as stream:
                stream.write(_canonical(receipt) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            data.replace(self.directory / "matrix.npy")
            metadata.replace(self.directory / "manifest.json")
        finally:
            for path in temporary:
                path.unlink(missing_ok=True)


class ResultCache:
    def __init__(self, cache_dir=None):
        from .weights import cache_root
        self.root = cache_root(cache_dir) / "predictions" / "v1"

    @contextmanager
    def locked(self, identity):
        # Hold one key lock across check, inference and publication so concurrent
        # requests for the same result do not duplicate GPU work.
        from .weights import _file_lock
        key = identity_key(identity)
        locks = self.root / "locks"
        locks.mkdir(parents=True, exist_ok=True)
        directory = self.root / key[:2] / key
        if directory.is_symlink():
            raise ValueError("Prediction cache directory must not be a symbolic link")
        with _file_lock(locks / (key + ".lock")):
            yield CacheEntry(directory, identity)
