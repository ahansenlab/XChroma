"""Small streamed fixtures only; tests never download scientific checkpoints."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error

from xchroma import weights


class Response(io.BytesIO):
    def __init__(self, data, *, url="https://release-assets.githubusercontent.com/test/asset", length=None):
        super().__init__(data)
        self.url = url
        self.headers = {} if length is None else {"Content-Length": str(length)}

    def geturl(self):
        return self.url


def asset(filename="member.pt", data=b"verified fixture"):
    return {"filename": filename, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "download_url": "https://github.com/ahansenlab/XChroma/releases/download/test-release/" + filename}


class WeightCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name) / "weights"
        self.payload = b"verified fixture"
        self.asset = asset(data=self.payload)
        self.messages = io.StringIO()
        self.redirect = redirect_stderr(self.messages)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)

    def test_download_verified_atomic_and_cache_reused(self):
        with patch.object(weights, "_open_url", return_value=Response(self.payload)) as download:
            paths = weights.ensure_assets([self.asset], self.directory)
            self.assertEqual(paths[0].read_bytes(), self.payload)
            self.assertEqual(weights.ensure_assets([self.asset], self.directory), paths)
            download.assert_called_once_with(self.asset["download_url"])
        self.assertFalse(list(self.directory.glob("*.partial")))
        self.assertIn("Verified member.pt", self.messages.getvalue())

    def test_download_only_corrupt_or_missing_members(self):
        self.directory.mkdir()
        good = asset("good.pt", b"good bytes")
        bad = asset("bad.pt", b"right bytes")
        (self.directory / "good.pt").write_bytes(b"good bytes")
        # Equal size corruption must be caught by SHA, not just file length.
        (self.directory / "bad.pt").write_bytes(b"wrong bytes")
        with patch.object(weights, "_open_url", return_value=Response(b"right bytes")) as download:
            paths = weights.ensure_assets([good, bad], self.directory)
        download.assert_called_once_with(bad["download_url"])
        self.assertEqual([p.read_bytes() for p in paths], [b"good bytes", b"right bytes"])

    def test_offline_checks_actual_bytes_and_does_not_create_missing_cache(self):
        with patch.object(weights, "_open_url") as download:
            with self.assertRaisesRegex(weights.WeightDownloadError, "Offline mode"):
                weights.ensure_assets([self.asset], self.directory, offline=True)
            self.assertFalse(self.directory.exists())
            self.directory.mkdir()
            (self.directory / "member.pt").write_bytes(self.payload)
            self.assertEqual(len(weights.ensure_assets([self.asset], self.directory, offline=True)), 1)
            (self.directory / "member.pt").write_bytes(b"corruptd fixture")
            with self.assertRaisesRegex(weights.WeightDownloadError, "invalid cached"):
                weights.ensure_assets([self.asset], self.directory, offline=True)
            download.assert_not_called()

    def test_truncated_or_wrong_hash_download_leaves_no_completed_file(self):
        for data in (self.payload[:-1], b"wrong content!!!"):
            with self.subTest(data=data), patch.object(weights, "_open_url", return_value=Response(data)):
                with self.assertRaises(weights.WeightDownloadError):
                    weights.ensure_assets([self.asset], self.directory)
            self.assertFalse((self.directory / "member.pt").exists())
            self.assertFalse(list(self.directory.glob(".*.partial")))

    def test_network_failure_removes_partial_and_preserves_old_file(self):
        class Broken(Response):
            count = 0
            def read(self, size):
                self.count += 1
                if self.count == 1:
                    return b"partial"
                raise urllib.error.URLError("connection interrupted")
        self.directory.mkdir()
        target = self.directory / "member.pt"
        target.write_bytes(b"old invalid cache")
        with patch.object(weights, "_open_url", return_value=Broken(b"")):
            with self.assertRaisesRegex(weights.WeightDownloadError, "check the connection"):
                weights.ensure_assets([self.asset], self.directory)
        self.assertEqual(target.read_bytes(), b"old invalid cache")
        self.assertFalse(list(self.directory.glob(".*.partial")))

    def test_declared_or_streaming_size_overrun_rejected(self):
        for response in (Response(self.payload, length=len(self.payload)+1), Response(self.payload+b"extra")):
            with patch.object(weights, "_open_url", return_value=response), self.assertRaises(weights.WeightDownloadError):
                weights.ensure_assets([self.asset], self.directory)
        self.assertFalse((self.directory / "member.pt").exists())

    def test_two_callers_download_a_missing_asset_only_once(self):
        calls = []
        def open_url(url):
            calls.append(url)
            time.sleep(.1)
            return Response(self.payload)
        with patch.object(weights, "_open_url", side_effect=open_url), ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(weights.ensure_assets, [self.asset], self.directory) for _ in range(2)]
            results = [f.result(timeout=3) for f in futures]
        self.assertEqual(results[0], results[1])
        self.assertEqual(len(calls), 1)

    def test_manifest_filename_digest_and_url_validation_precedes_io(self):
        invalid = [
            {"filename": "../member.pt"}, {"filename": "bad\\member.pt"},
            {"bytes": True}, {"bytes": -1}, {"sha256": "no"},
            {"download_url": "http://github.com/ahansenlab/XChroma/releases/download/test-release/member.pt"},
            {"download_url": "https://example.org/member.pt"},
            {"download_url": "https://github.com/attacker/XChroma/releases/download/test-release/member.pt"},
            {"download_url": self.asset["download_url"] + "?token=private"},
        ]
        with patch.object(weights, "_open_url") as download:
            for replacement in invalid:
                with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                    weights.ensure_assets([{**self.asset, **replacement}], self.directory)
            with self.assertRaisesRegex(ValueError, "distinct"):
                weights.ensure_assets([self.asset, self.asset], self.directory)
            download.assert_not_called()
        self.assertFalse(self.directory.exists())

    def test_redirects_cannot_downgrade_or_leave_github_hosts(self):
        for url in ("http://release-assets.githubusercontent.com/a", "https://evil.example/a",
                    "https://github.com.evil.example/a", "https://user:pass@github.com/a"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                weights._https_url(url)
        self.assertEqual(weights._https_url("https://objects.githubusercontent.com/a?signature=public"),
                         "https://objects.githubusercontent.com/a?signature=public")

    def test_symlinked_file_is_not_trusted_or_followed(self):
        self.directory.mkdir()
        outside = Path(self.tmp.name) / "external.pt"
        outside.write_bytes(self.payload)
        (self.directory / "member.pt").symlink_to(outside)
        with self.assertRaises(weights.WeightDownloadError):
            weights.ensure_assets([self.asset], self.directory, offline=True)
        with patch.object(weights, "_open_url", return_value=Response(self.payload)):
            weights.ensure_assets([self.asset], self.directory)
        self.assertFalse((self.directory / "member.pt").is_symlink())
        self.assertEqual(outside.read_bytes(), self.payload)

    def test_cache_environment_and_explicit_override(self):
        with patch.dict(os.environ, {"XCHROMA_CACHE_DIR": str(self.directory)}):
            self.assertEqual(weights.cache_root(), self.directory.resolve())
            explicit = Path(self.tmp.name) / "explicit"
            self.assertEqual(weights.cache_root(explicit), explicit.resolve())

    def test_contact_model_identity_selects_cache_subdirectory(self):
        manifest = {"release_id": "verified-release", "members": [self.asset]}
        with patch("xtrain.checkpoints.verify.read_manifest", return_value=manifest), \
                patch.object(weights, "_open_url", return_value=Response(self.payload)):
            result = weights.ensure_contact_weights(self.directory, profile="ensemble")
        self.assertEqual(result["directory"], self.directory.resolve() / "ensemble" / "contact" / "verified-release")
        self.assertEqual(result["paths"][0].read_bytes(), self.payload)
        self.assertEqual(result["model_id"], "verified-release")

    def mean_registry(self):
        return {"schema_version": 1, "profile": "weight_mean_10",
                "architecture_sha256": "b" * 64,
                "contact": {"model_id": "contact-weight-mean", "members": [self.asset]},
                "cells": {"THP-1": {"model_id": "thp1-weight-mean", "members": [self.asset],
                    "calibration": {"gp99": 4.8, "xchroma_scale": 256.8,
                        "scope": "WT-derived scalar for PPIF, fixed across edits."}}}}

    def test_default_mean_downloads_one_member_and_returns_provenance(self):
        registry = self.mean_registry()
        with patch.object(weights, "_mean_registry", return_value=registry), \
                patch.object(weights, "_open_url", return_value=Response(self.payload)) as download:
            result = weights.ensure_contact_weights(self.directory)
        self.assertEqual(len(result["paths"]), 1)
        self.assertEqual(result["profile"], "mean")
        self.assertEqual(result["assets"][0]["sha256"], self.asset["sha256"])
        self.assertEqual(result["source"]["architecture_sha256"], "b" * 64)
        self.assertEqual(result["directory"], self.directory.resolve() / "mean" / "contact" / "contact-weight-mean")
        download.assert_called_once()

    def test_cell_aliases_preserve_calibration_and_scope(self):
        registry = self.mean_registry()
        with patch.object(weights, "_mean_registry", return_value=registry), \
                patch.object(weights, "_open_url", return_value=Response(self.payload)):
            self.assertEqual(weights.available_cell_types(), ("THP-1",))
            self.assertEqual(weights.canonical_cell_type(" thp1 "), "THP-1")
            result = weights.ensure_cell_weights("thp_1", self.directory)
        self.assertEqual(result["cell_type"], "THP-1")
        self.assertEqual(result["calibration"], registry["cells"]["THP-1"]["calibration"])
        self.assertEqual(result["calibrations"], [result["calibration"]])

    def test_mean_profile_never_falls_back_to_multiple_checkpoints(self):
        registry = self.mean_registry()
        registry["contact"]["members"].append(asset("second.pt"))
        with patch.object(weights, "_mean_registry", return_value=registry), \
                patch.object(weights, "_open_url") as download:
            with self.assertRaisesRegex(ValueError, "one preaveraged"):
                weights.ensure_contact_weights(self.directory)
            download.assert_not_called()
        self.assertFalse(self.directory.exists())

    def test_ensemble_ambiguous_calibration_is_not_silently_selected(self):
        calibrations = [{"ensemble": "hap1_avg10", "id": str(i), "gp99": 3.7,
                         "xchroma_scale": 200.0+i, "scope": "locus " + str(i)} for i in range(2)]
        registry = {"schema_version": 1, "repository": "ahansenlab/XChroma", "release_tag": "test-release",
                    "files": [self.asset], "ensembles": [{"id": "hap1_avg10", "cell_type": "HAP1",
                    "members": [self.asset["filename"]]}], "calibrations": calibrations}
        with patch.object(weights, "_ensemble_registry", return_value=registry), \
                patch.object(weights, "_open_url", return_value=Response(self.payload)):
            result = weights.ensure_cell_weights("hap1", self.directory, profile="ensemble")
        self.assertIsNone(result["calibration"])
        self.assertEqual(result["calibrations"], calibrations)
        self.assertEqual(result["assets"][0]["download_url"], self.asset["download_url"])

    def test_packaged_xatac_registry_checked_against_sha256sums(self):
        assets = Path(self.tmp.name) / "registry"
        assets.mkdir()
        raw = json.dumps({"schema_version": 1}).encode()
        (assets / "xatac_models.json").write_bytes(raw)
        (assets / "SHA256SUMS").write_text(hashlib.sha256(raw).hexdigest() + "  xatac_models.json\n")
        with patch.object(weights, "_ASSETS", assets):
            self.assertEqual(weights._read_registry("xatac_models.json")["schema_version"], 1)
            (assets / "xatac_models.json").write_bytes(raw + b" ")
            with self.assertRaisesRegex(weights.WeightDownloadError, "SHA256"):
                weights._read_registry("xatac_models.json")

    def test_unknown_profile_cell_and_bad_calibration_do_not_download(self):
        registry = self.mean_registry()
        with patch.object(weights, "_mean_registry", return_value=registry), \
                patch.object(weights, "_open_url") as download:
            with self.assertRaisesRegex(ValueError, "profile"):
                weights.ensure_contact_weights(self.directory, profile="automatic")
            with self.assertRaisesRegex(ValueError, "Unknown cell"):
                weights.ensure_cell_weights("unknown", self.directory)
            registry["cells"]["THP-1"]["calibration"]["gp99"] = float("nan")
            with self.assertRaisesRegex(ValueError, "calibration"):
                weights.ensure_cell_weights("THP-1", self.directory)
            download.assert_not_called()

    def test_shipped_registries_resolve_complete_model_bundles_without_download(self):
        self.assertEqual(set(weights.available_cell_types()), {"GM12878", "K562", "HCT116", "HepG2", "THP-1"})
        self.assertEqual(len(weights.available_cell_types("ensemble")), 12)
        def verified_paths(directory, members, offline=False):
            return [directory / member["filename"] for member in members]
        with patch.object(weights, "_ensure_files", side_effect=verified_paths), \
                patch.object(weights, "_open_url") as download:
            for profile, count in (("mean", 1), ("ensemble", 10)):
                contact = weights.ensure_contact_weights(self.directory, profile=profile)
                self.assertEqual(len(contact["paths"]), count)
                for name in weights.available_cell_types(profile):
                    cell = weights.ensure_cell_weights(name, self.directory, profile=profile)
                    self.assertEqual(len(cell["paths"]), count)
                    self.assertEqual(cell["cell_type"], name)
                    self.assertTrue(cell["calibrations"])
                    if profile == "mean":
                        self.assertEqual(len(cell["assets"][0]["source_members"]), 10)
                        self.assertTrue(cell["assets"][0]["tensor_equality_verified"])
            download.assert_not_called()
        self.assertFalse(self.directory.exists())


if __name__ == "__main__":
    unittest.main()
