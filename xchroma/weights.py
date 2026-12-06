"""Download and verify the published checkpoints in a reusable local cache.

Only manifest-bound public GitHub Release assets are accepted. This module uses
the standard library and never imports PyTorch or opens a checkpoint with pickle.
"""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request


_CHUNK = 1 << 20
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_RELEASE_PREFIX = "/ahansenlab/XChroma/releases/download/"
_ASSETS = Path(__file__).with_name("assets")


class WeightDownloadError(RuntimeError):
    """A checkpoint was unavailable or failed its registered integrity check."""


def cache_root(cache_dir=None):
    """Resolve the explicit cache, XCHROMA_CACHE_DIR, or ~/.cache/xchroma."""
    value = cache_dir if cache_dir is not None else os.environ.get("XCHROMA_CACHE_DIR")
    return Path(value if value else Path.home() / ".cache" / "xchroma").expanduser().resolve()


def _name(value, label="filename"):
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value):
        raise ValueError(f"Unsafe checkpoint {label}")
    return value


def _https_url(url, *, initial=False, filename=None):
    if not isinstance(url, str):
        raise ValueError("A checkpoint requires a public HTTPS download URL")
    parsed = urllib.parse.urlsplit(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid checkpoint download URL") from exc
    host = (parsed.hostname or "").lower()
    if (parsed.scheme != "https" or parsed.username or parsed.password
            or port not in (None, 443) or parsed.fragment):
        raise ValueError("Checkpoint downloads require credential-free HTTPS")
    if initial:
        parts = urllib.parse.unquote(parsed.path).split("/")
        if (host != "github.com" or not parsed.path.startswith(_RELEASE_PREFIX)
                or len(parts) != 7 or parts[-1] != filename or parsed.query):
            raise ValueError("Checkpoint URL is not a registered XChroma release asset")
        _name(parts[-2], "release tag")
    elif not (host == "github.com" or host.endswith(".githubusercontent.com")):
        raise ValueError("Checkpoint redirect left GitHub's download hosts")
    return url


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        _https_url(newurl)
        return super().redirect_request(request, fp, code, message, headers, newurl)


def _open_url(url):
    request = urllib.request.Request(url, headers={
        "User-Agent": "XChroma-checkpoint-downloader", "Accept-Encoding": "identity"})
    return urllib.request.build_opener(_SafeRedirect()).open(request, timeout=60)


def _asset(item):
    filename = _name(item.get("filename"))
    size, sha = item.get("bytes"), item.get("sha256")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("Checkpoint byte count must be a positive integer")
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha):
        raise ValueError("Checkpoint manifest requires a SHA256 digest")
    url = _https_url(item.get("download_url"), initial=True, filename=filename)
    return {"filename": filename, "bytes": size, "sha256": sha, "download_url": url}


def _valid_file(path, asset):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_size != asset["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest() == asset["sha256"]


@contextmanager
def _file_lock(path):
    try:
        import fcntl
    except ImportError as exc:
        raise WeightDownloadError("Automatic checkpoint caching currently requires Linux or macOS") from exc
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _download(asset, target):
    print(f"Downloading {asset['filename']} ({asset['bytes'] / 2**20:.1f} MiB)…", file=sys.stderr, flush=True)
    temporary = None
    try:
        with _open_url(asset["download_url"]) as response:
            _https_url(response.geturl())
            length = response.headers.get("Content-Length")
            if length is not None and int(length) != asset["bytes"]:
                raise WeightDownloadError(f"Unexpected download size for {asset['filename']}")
            with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent,
                    prefix="." + target.name + ".", suffix=".partial", delete=False) as stream:
                temporary = Path(stream.name)
                digest, received = hashlib.sha256(), 0
                for chunk in iter(lambda: response.read(_CHUNK), b""):
                    received += len(chunk)
                    if received > asset["bytes"]:
                        raise WeightDownloadError(f"Download exceeded expected size for {asset['filename']}")
                    digest.update(chunk)
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            if received != asset["bytes"] or digest.hexdigest() != asset["sha256"]:
                raise WeightDownloadError(f"Checkpoint integrity check failed for {asset['filename']}; retry the command")
            os.replace(temporary, target)
            temporary = None
            print(f"Verified {asset['filename']}", file=sys.stderr, flush=True)
    except (urllib.error.URLError, OSError) as exc:
        raise WeightDownloadError(f"Could not download {asset['filename']}; check the connection and retry") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _ensure_files(directory, members, offline=False):
    assets = [_asset(item) for item in members]
    if not assets or len({a["filename"] for a in assets}) != len(assets):
        raise ValueError("Checkpoint manifest must contain distinct member filenames")
    if offline:
        invalid = [a["filename"] for a in assets if not _valid_file(directory / a["filename"], a)]
        if invalid:
            raise WeightDownloadError("Offline mode: missing or invalid cached checkpoints: " + ", ".join(invalid)
                                      + ". Run once online to download them.")
        return [directory / a["filename"] for a in assets]
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for asset in assets:
        path = directory / asset["filename"]
        with _file_lock(directory / ("." + asset["filename"] + ".lock")):
            if not _valid_file(path, asset):
                _download(asset, path)
            # Recheck completed files before returning them to a model loader.
            if not _valid_file(path, asset):
                raise WeightDownloadError(f"Cached checkpoint verification failed: {asset['filename']}")
        paths.append(path)
    return paths


def ensure_assets(members, targetdir, offline=False):
    """Fetch manifest-bound assets into targetdir and return verified local paths."""
    return _ensure_files(Path(targetdir).expanduser().resolve(), members, offline=offline)


def _profile(profile):
    if profile not in ("mean", "ensemble"):
        raise ValueError("Checkpoint profile must be 'mean' or 'ensemble'")
    return profile


def _read_registry(filename):
    try:
        raw = (_ASSETS / filename).read_bytes()
    except FileNotFoundError as exc:
        raise WeightDownloadError(f"The installed XChroma package is missing {filename}; reinstall it") from exc
    digest = hashlib.sha256(raw).hexdigest()
    if filename == "xatac_models.json":
        matches = []
        for line in (_ASSETS / "SHA256SUMS").read_text().splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[1].lstrip("*") == filename:
                matches.append(fields[0])
        if matches != [digest]:
            raise WeightDownloadError("Packaged xATAC registry failed its SHA256 check; reinstall XChroma")
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise WeightDownloadError(f"Invalid packaged registry: {filename}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise WeightDownloadError(f"Unsupported packaged registry: {filename}")
    data["_registry_sha256"] = digest
    return data


def _mean_registry():
    registry = _read_registry("mean_models.json")
    if registry.get("profile") != "weight_mean_10" or not isinstance(registry.get("cells"), dict):
        raise WeightDownloadError("Invalid parameter-average model registry")
    return registry


def _ensemble_registry():
    registry = _read_registry("xatac_models.json")
    if registry.get("repository") != "ahansenlab/XChroma":
        raise WeightDownloadError("Unexpected xATAC release repository")
    _name(registry.get("release_tag"), "release tag")
    return registry


def available_cell_types(profile="mean"):
    """List cells with registered weights for a profile, without downloading them."""
    if _profile(profile) == "mean":
        return tuple(_mean_registry()["cells"])
    return tuple(item["cell_type"] for item in _ensemble_registry()["ensembles"])


def _cell_token(value):
    if not isinstance(value, str):
        raise ValueError("Cell type must be a name such as 'GM12878' or 'THP-1'")
    return re.sub(r"[\s_-]", "", value).casefold()


def canonical_cell_type(cell_type, profile="mean"):
    """Resolve capitalization and separator variants to a registered cell name."""
    choices = available_cell_types(profile)
    token = _cell_token(cell_type)
    matches = [cell for cell in choices if _cell_token(cell) == token]
    if len(matches) != 1:
        raise ValueError(f"Unknown cell type {cell_type!r} for {profile}: choose " + ", ".join(choices))
    return matches[0]


def _calibration(item):
    if not isinstance(item, dict):
        raise ValueError("A cell-specific model requires registered accessibility calibration")
    for key in ("xchroma_scale", "gp99"):
        value = item.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid registered accessibility calibration: {key}")
    return dict(item)


def _source(registry, filename):
    keys = ("release_tag", "repository", "software_commit", "architecture_sha256", "calibration_scope")
    return {"registry": filename, "registry_sha256": registry.get("_registry_sha256"),
            **{key: registry[key] for key in keys if key in registry}}


def _ensure_model(entry, cache_dir, offline, profile, *, cell_type=None, calibration=None,
                  calibrations=(), source=None):
    model_id = _name(entry["model_id"], "model ID")
    members = []
    for item in entry["members"]:
        member = _asset(item)
        for key in ("source_members", "source_mean_sha256", "averaging_policy", "tensor_equality_verified"):
            if key in item:
                member[key] = item[key]
        members.append(member)
    if profile == "mean" and len(members) != 1:
        raise ValueError("The mean profile requires exactly one preaveraged checkpoint")
    namespace = "contact" if cell_type is None else _name(cell_type, "cell type")
    directory = cache_root(cache_dir) / profile / namespace / model_id
    paths = _ensure_files(directory, members, offline=offline)
    return {"directory": directory, "paths": paths, "model_id": model_id,
            "cell_type": cell_type, "profile": profile, "assets": members,
            "calibration": calibration, "calibrations": list(calibrations), "source": source or {}}


def ensure_contact_weights(cache_dir=None, offline=False, profile="mean"):
    """Return verified contact weights; the default downloads one preaveraged model."""
    if _profile(profile) == "mean":
        registry = _mean_registry()
        entry = registry["contact"]
        source = _source(registry, "mean_models.json")
    else:
        from xtrain.checkpoints.verify import read_manifest
        manifest = read_manifest()
        entry = {"model_id": manifest["release_id"], "members": manifest["members"]}
        source = {"registry": "xtrain/checkpoints/current_model.json", "release_id": manifest["release_id"]}
    return _ensure_model(entry, cache_dir, offline, profile, source=source)


def ensure_cell_weights(cell_type, cache_dir=None, offline=False, profile="mean"):
    """Return verified cell weights and the unchanged registered calibration metadata.

    The original ensemble registry contains several locus-specific calibrations
    for HAP1 and mESC. Their ``calibration`` is None and ``calibrations`` lists the
    alternatives, so callers must select explicitly instead of guessing a locus.
    """
    cell = canonical_cell_type(cell_type, profile=profile)
    if profile == "mean":
        registry = _mean_registry()
        entry = registry["cells"][cell]
        calibrations = [_calibration(entry["calibration"])]
        source = _source(registry, "mean_models.json")
    else:
        registry = _ensemble_registry()
        ensemble = next(item for item in registry["ensembles"] if item["cell_type"] == cell)
        files = {item["filename"]: item for item in registry["files"]}
        if len(files) != len(registry["files"]):
            raise ValueError("Duplicate xATAC checkpoint filenames in registry")
        members = []
        for filename in ensemble["members"]:
            member = dict(files[filename])
            member["download_url"] = "https://github.com" + _RELEASE_PREFIX + registry["release_tag"] + "/" + filename
            members.append(member)
        entry = {"model_id": ensemble["id"], "members": members}
        calibrations = [_calibration(item) for item in registry["calibrations"] if item["ensemble"] == ensemble["id"]]
        source = _source(registry, "xatac_models.json")
    calibration = calibrations[0] if len(calibrations) == 1 else None
    return _ensure_model(entry, cache_dir, offline, profile, cell_type=cell,
                         calibration=calibration, calibrations=calibrations, source=source)
