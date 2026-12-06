"""CPU-only wrapper tests: tiny checkpoint fixtures, no network or scientific model execution."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from xchroma import inference, weights


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.sequence = self.base / "input.txt"
        self.sequence.write_bytes(b"ACGT" * (inference.NATIVE_BP // 4))
        self.out = self.base / "result"
        self.cache = self.base / "cache"

    def args(self, *extra):
        return inference.build_parser().parse_args([
            "--fasta", str(self.sequence), "--cell-type", "THP-1", "--out", str(self.out),
            "--device", "cpu", "--threads", "1", "--no-plot", *extra])

    def test_help_is_lightweight_without_importing_torch_or_download_modules(self):
        code = """import sys
from xchroma.inference import main
try:
    main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
assert 'torch' not in sys.modules
assert 'xchroma.weights' not in sys.modules
assert 'xchroma.genes' not in sys.modules
"""
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                cwd=Path(inference.__file__).resolve().parents[1], timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--cell-type", result.stdout)

    def test_plain_and_fasta_sequences_are_equivalent_without_padding(self):
        plain, plain_info = inference.parse_sequence(self.sequence)
        fasta = self.base / "input.fa"
        fasta.write_bytes(b">my edited sequence\n" + plain[:1000].lower() + b"\n" + plain[1000:] + b"\n")
        sequence, info = inference.parse_sequence(fasta)
        self.assertEqual(sequence, plain)
        self.assertEqual(info["header"], "my edited sequence")
        self.assertEqual(info["sequence_sha256"], plain_info["sequence_sha256"])
        self.assertNotEqual(info["sha256"], plain_info["sha256"])
        prepared = inference.validate_inputs(self.args())
        self.assertEqual((prepared["start"], prepared["end"]), (24288, 1024288))
        self.assertEqual(prepared["assembly"], "user_sequence")
        self.assertFalse(self.out.exists())

    def test_invalid_sequences_never_download_or_create_output(self):
        good = self.sequence.read_bytes()
        cases = [b"", good[:-1], good + b"A", b">first\n" + good + b"\n>second\nA",
                 b">\n" + good, b"A" * 100 + b"\n>misplaced\n" + good[100:],
                 b" " + good[1:], b"R" + good[1:]]
        with patch.object(weights, "ensure_contact_weights") as contact, patch.object(weights, "ensure_cell_weights") as cell:
            for content in cases:
                with self.subTest(length=len(content)):
                    self.sequence.write_bytes(content)
                    with self.assertRaises(ValueError):
                        inference.run(self.args())
                    self.assertFalse(self.out.exists())
            contact.assert_not_called()
            cell.assert_not_called()

    def test_existing_output_or_bad_options_fail_before_download(self):
        cases = [("--threads", "0"), ("--assembly", "hg38"), ("--global-p99", "2"),
                 ("--weights-dir", str(self.cache), "--profile", "mean"),
                 ("--region", "chr1:25000-1025000")]
        with patch.object(weights, "ensure_contact_weights") as contact:
            for extra in cases:
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    inference.run(self.args(*extra))
            self.out.mkdir()
            with self.assertRaises(FileExistsError):
                inference.run(self.args())
            self.out.rmdir()
            self.out.symlink_to(self.base / "absent")
            with self.assertRaises(FileExistsError):
                inference.run(self.args())
            contact.assert_not_called()

    def reference(self):
        reference = self.base / "reference.fa"
        data = b"ACGT" * 300_000
        reference.write_bytes(b">chr1\n" + data + b"\n")
        Path(str(reference) + ".fai").write_text(f"chr1\t{len(data)}\t6\t{len(data)}\t{len(data)+1}\n")
        return reference

    def test_reference_requires_full_native_context_before_download(self):
        reference = self.reference()
        with patch.object(weights, "ensure_contact_weights") as contact:
            for interval in ("chr1:0-1000000", "chr1:200000-1200000", "missing:25000-1025000"):
                with self.subTest(interval=interval), self.assertRaises(ValueError):
                    inference.run(self.args("--fasta", str(reference), "--region", interval, "--assembly", "hg38"))
            prepared = inference.validate_inputs(self.args("--fasta", str(reference),
                "--region", "chr1:25000-1025000", "--assembly", "hg38"))
            self.assertEqual(prepared["input"]["context"], {"chrom": "chr1", "start": 712, "end": 1049288})
            contact.assert_not_called()

    def test_bad_region_or_conflicting_modes_are_argparse_errors(self):
        with redirect_stderr(io.StringIO()):
            for extra in (("--region", "chr1:0-999999"), ("--atac-dir", "/tmp/unused"),
                          ("--cell-type", "unknown")):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    self.args(*extra)

    def test_cell_aliases_are_canonical_before_any_registry_download(self):
        for spelling, expected in (("gm12878", "GM12878"), ("thp1", "THP-1"),
                                   ("THP_1", "THP-1"), ("hepg2", "HepG2")):
            with self.subTest(spelling=spelling):
                self.assertEqual(self.args("--cell-type", spelling).cell_type, expected)

    def bundles(self, profile="mean"):
        import torch
        count = 1 if profile == "mean" else 10
        paths = []
        for index in range(count):
            path = self.base / f"contact-{index}.pt"
            torch.save({"model": {"module._orig_mod.value": torch.tensor(float(index + 1))}}, path)
            paths.append(path)
        assets = [{"filename": path.name, "bytes": path.stat().st_size, "sha256": inference.sha256(path)} for path in paths]
        contact = {"paths": paths, "directory": self.base, "model_id": "contact-" + profile,
                   "profile": profile, "assets": assets, "cell_type": None}
        cell = {"paths": paths, "directory": self.base, "model_id": "thp1-" + profile,
                "profile": profile, "assets": assets, "cell_type": "THP-1",
                "calibration": {"xchroma_scale": 2.0, "gp99": 3.0,
                                "scope": "registered PPIF calibration"}}
        return contact, cell

    def fake_atac(self, checkpoints, fasta, chrom, start, end, output, **kwargs):
        signal = np.full(end - start, 0.5, dtype=np.float32)
        scale, gp99 = kwargs["xchroma_scale"], kwargs["gp99"]
        normalized = (np.log1p(signal.astype(np.float64) * scale) / gp99).astype(np.float32)
        np.savez_compressed(output, signal=signal, valid=np.ones(len(signal), dtype=np.bool_),
                            start=np.int64(start), end=np.int64(end), xchroma_input=normalized)
        metadata = {"status": "PASS", "assembly": kwargs["assembly"], "chrom": chrom,
            "start": start, "end": end, "coordinate_convention": "0-based half-open", "resolution_bp": 1,
            "output_sha256": inference.sha256(output), "fasta_sha256": inference.sha256(fasta),
            "xchroma_conversion": {"formula": "log1p(signal * fixed_training_scale) / gp99",
                                   "fixed_training_scale": scale, "gp99": gp99}}
        Path(str(output) + ".json").write_text(json.dumps(metadata))
        return signal

    def runtime(self, profile="mean", bad_output=False):
        import torch
        contact, cell = self.bundles(profile)
        calls = []
        class TinyNet:
            def float(self):
                return self
            def to(self, device):
                assert device == "cpu"
                return self
            def eval(self):
                return self
            def load_state_dict(self, state, strict):
                assert strict is True and set(state) == {"value"}
                self.value = state["value"].item()
            def __call__(self, tensor):
                assert tensor.shape == (1, 5, 1_000_000) and tensor.dtype == torch.float32
                assert not torch.is_grad_enabled()
                assert not torch.backends.cuda.matmul.allow_tf32
                calls.append(self.value)
                return torch.full((1, 1, 1000, 1000), float("nan") if bad_output else self.value, dtype=torch.float32)
        stack = ExitStack()
        self.addCleanup(stack.close)
        contact_mock = stack.enter_context(patch.object(weights, "ensure_contact_weights", return_value=contact))
        cell_mock = stack.enter_context(patch.object(weights, "ensure_cell_weights", return_value=cell))
        atac = stack.enter_context(patch("xatac.predict.predict", side_effect=self.fake_atac))
        stack.enter_context(patch("xtrain.model.build_net", return_value=TinyNet()))
        return calls, contact_mock, cell_mock, atac

    def test_mean_pipeline_one_forward_offline_calibration_and_original_input_preparation(self):
        calls, contact, cell, atac = self.runtime()
        record = inference.run(self.args("--offline", "--cache-dir", str(self.cache)))
        self.assertEqual(calls, [1.0])
        contact.assert_called_once_with(cache_dir=self.cache, offline=True, profile="mean")
        cell.assert_called_once_with("THP-1", cache_dir=self.cache, offline=True, profile="mean")
        self.assertEqual(len(atac.call_args.args[0]), 1)
        self.assertEqual(atac.call_args.kwargs["xchroma_scale"], 2.0)
        self.assertEqual(record["calibration"]["scope"], "registered PPIF calibration")
        self.assertEqual(record["status"], "COMPLETE")
        self.assertEqual(record["output"]["contact_forward_count"], 1)
        self.assertIn("xchroma/inference.py", record["source_sha256"])
        self.assertEqual(record["input"]["prepared"]["dna_channel_order"], "ACGT")
        from xtrain.inputs import read_fasta_region
        actual, length = read_fasta_region(self.out / "native_context.fasta", inference.CONTIG, 0, inference.NATIVE_BP)
        self.assertEqual(actual, self.sequence.read_bytes())
        with np.load(self.out / "prediction.npz", allow_pickle=False) as arrays:
            self.assertEqual(arrays["prediction"].dtype, np.float64)
            self.assertTrue(np.all(arrays["prediction"] == 1))
            self.assertEqual(arrays["profile"].item(), "mean")
            self.assertEqual(arrays["model_id"].item(), "contact-mean")
            self.assertEqual(arrays["cell"].item(), "THP-1")
        self.assertEqual(json.loads((self.out / "manifest.json").read_text())["status"], "COMPLETE")

    def test_ensemble_ten_strict_loads_arithmetic_output_mean(self):
        calls, contact, cell, atac = self.runtime("ensemble")
        record = inference.run(self.args("--profile", "ensemble"))
        self.assertEqual(calls, list(range(1, 11)))
        self.assertEqual(len(atac.call_args.args[0]), 10)
        self.assertEqual(record["output"]["contact_forward_count"], 10)
        with np.load(self.out / "prediction.npz", allow_pickle=False) as arrays:
            self.assertTrue(np.all(arrays["prediction"] == 5.5))

    def test_nonfinite_output_creates_failed_receipt_not_prediction(self):
        calls, *_ = self.runtime(bad_output=True)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            inference.run(self.args())
        record = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(record["status"], "FAILED")
        self.assertEqual(record["error_type"], "ValueError")
        self.assertTrue(record["inference_executed"])
        self.assertFalse((self.out / "prediction.npz").exists())

    def test_wrong_member_count_is_not_silently_run(self):
        _, contact, _, atac = self.runtime()
        contact.return_value["paths"] = contact.return_value["paths"] * 2
        with self.assertRaisesRegex(ValueError, "requires 1 checkpoints"):
            inference.run(self.args())
        atac.assert_not_called()
        self.assertEqual(json.loads((self.out / "manifest.json").read_text())["status"], "FAILED")

    def test_offline_missing_weights_leaves_failed_receipt_and_no_prediction(self):
        with patch.object(weights, "ensure_contact_weights", side_effect=weights.WeightDownloadError("Offline mode: missing")) as contact:
            with self.assertRaisesRegex(weights.WeightDownloadError, "Offline mode"):
                inference.run(self.args("--offline"))
        self.assertTrue(contact.call_args.kwargs["offline"])
        record = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(record["status"], "FAILED")
        self.assertFalse(record["inference_executed"])

    def measured_args(self):
        reference = self.reference()
        directory = self.base / "atac"
        directory.mkdir()
        (directory / "manifest.json").write_text(json.dumps({"chroms": {"chr1": {"length": 1_200_000}}}))
        (directory / ".global_p99").write_text("2.0\n")
        np.full(1_200_000, 2, dtype=np.float16).tofile(directory / "chr1.atac.log1p.f16.memmap")
        args = inference.build_parser().parse_args(["--genome-fa", str(reference), "--atac-dir", str(directory),
            "--region", "chr1:0-1000000", "--assembly", "hg38", "--out", str(self.out),
            "--device", "cpu", "--threads", "1", "--no-plot"])
        return args

    def test_supplied_atac_skips_accessibility_model(self):
        calls, contact, cell, atac = self.runtime()
        args = self.measured_args()
        record = inference.run(args)
        self.assertEqual(calls, [1.0])
        cell.assert_not_called()
        atac.assert_not_called()
        self.assertEqual(record["input"]["prepared"]["global_p99"], 2)
        self.assertNotIn("accessibility_weights", record)

    def test_malformed_measured_atac_rejected_before_download(self):
        args = self.measured_args()
        (args.atac_dir / "chr1.atac.log1p.f16.memmap").write_bytes(b"bad")
        with patch.object(weights, "ensure_contact_weights") as contact, self.assertRaisesRegex(ValueError, "memmap size"):
            inference.run(args)
        contact.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_provided_predicted_atac_binding_validated_before_download(self):
        reference = self.reference()
        atac = self.base / "predicted.npz"
        self.fake_atac([], reference, "chr1", 25000, 1025000, atac,
                       assembly="hg38", xchroma_scale=2, gp99=3)
        args = inference.build_parser().parse_args(["--fasta", str(reference), "--atac-npz", str(atac),
            "--region", "chr1:25000-1025000", "--assembly", "hg38", "--out", str(self.out)])
        prepared = inference.validate_inputs(args)
        self.assertEqual(prepared["x"].shape, (5, 1_000_000))
        # A still-well-formed FASTA containing a changed sequence must fail its source binding.
        content = reference.read_bytes()
        reference.write_bytes(content[:100] + b"N" + content[101:])
        with patch.object(weights, "ensure_contact_weights") as contact, self.assertRaisesRegex(ValueError, "FASTA differs"):
            inference.run(args)
        contact.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_verified_local_legacy_weights_never_download_contact(self):
        calls, contact, cell, atac = self.runtime("ensemble")
        args = self.measured_args()
        args.weights_dir = self.base
        members = [{"path": str(path), "sha256": inference.sha256(path), "step": i}
                   for i, path in enumerate(contact.return_value["paths"])]
        with patch("xtrain.checkpoints.verify.verify_weights", return_value=members) as verify:
            record = inference.run(args)
        verify.assert_called_once()
        contact.assert_not_called()
        cell.assert_not_called()
        self.assertEqual(record["profile"], "ensemble")
        self.assertEqual(len(calls), 10)

    def test_default_plot_is_saved_and_bound_to_prediction(self):
        self.runtime()
        args = self.args()
        args.no_plot = False
        def render(npz_path, png_path):
            with np.load(npz_path, allow_pickle=False) as arrays:
                self.assertTrue(np.all(arrays["prediction"] == 1))
            png_path.write_bytes(b"test image fixture")
            return {"palette": "YlOrRd", "value_space": "native ln(O/E)"}
        with patch("xchroma.render.render_prediction", side_effect=render) as renderer:
            record = inference.run(args)
        renderer.assert_called_once_with(self.out / "prediction.npz", self.out / "map.png")
        self.assertEqual(record["plot"]["sha256"], inference.sha256(self.out / "map.png"))
        self.assertEqual(record["status"], "COMPLETE")

    def gene_args(self, *extra):
        return inference.build_parser().parse_args(["--gene", "MYC", "--cell-type", "K562",
            "--out", str(self.out), "--device", "cpu", "--threads", "1", "--no-plot", *extra])

    def gene_bundle(self, *, strand=1, center="midpoint", sequence=None):
        # Deliberately asymmetric sequence exposes unintended reverse complementation.
        sequence = sequence or (b"A" * 100_000 + b"C" * (inference.NATIVE_BP - 100_000))
        position = 127_735_434 if center == "midpoint" else 127_739_101
        start, end = position - 500_000, position + 500_000
        return {"sequence": sequence,
            "gene": {"symbol": "MYC", "center": center, "center0": position, "strand": strand,
                "ensembl_id": "ENSG_FIXTURE", "version": 1,
                "gene_coordinates": {"start": position - 20_000, "end": position + 20_000},
                "native_context": {"assembly": "hg38", "chrom": "chr8",
                    "start": start - inference.CROP_START, "end": end + inference.CROP_START}},
            "output_coordinates": {"assembly": "hg38", "chrom": "chr8", "start": start, "end": end}}

    def test_gene_mode_arguments_fail_before_gene_or_weight_network(self):
        bad_args = [("--region", "chr8:127235434-128235434"), ("--assembly", "mm39"),
                    ("--threads", "0"), ("--global-p99", "1"), ("--gene", " "),
                    ("--weights-dir", str(self.cache), "--profile", "mean")]
        with patch("xchroma.genes.prepare_gene") as gene, patch.object(weights, "ensure_contact_weights") as contact:
            for extra in bad_args:
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    inference.run(self.gene_args(*extra))
            self.out.mkdir()
            with self.assertRaises(FileExistsError):
                inference.run(self.gene_args())
            self.out.rmdir()
            parent_file = self.base / "not-a-directory"
            parent_file.write_text("keep")
            with self.assertRaisesRegex(ValueError, "parent is not a directory"):
                inference.run(self.gene_args("--out", str(parent_file / "result")))
            with self.assertRaisesRegex(ValueError, "only to --gene"):
                inference.run(self.args("--center", "midpoint"))
            for option in ("--atac-dir", "--atac-npz"):
                supplied = inference.build_parser().parse_args(["--gene", "MYC", option, str(self.base), "--out", str(self.out)])
                with self.assertRaisesRegex(ValueError, "requires --cell-type"):
                    inference.run(supplied)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.gene_args("--fasta", str(self.sequence))
            gene.assert_not_called()
            contact.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_gene_defaults_and_offline_pass_through(self):
        bundle = self.gene_bundle()
        with patch("xchroma.genes.prepare_gene", return_value=bundle) as gene:
            prepared = inference.validate_inputs(self.gene_args("--offline", "--cache-dir", str(self.cache)))
        gene.assert_called_once_with("MYC", center="midpoint", assembly=None, cache_dir=self.cache, offline=True)
        self.assertEqual(prepared["sequence"], bundle["sequence"])
        self.assertEqual(prepared["output_coordinates"], bundle["output_coordinates"])
        self.assertEqual((prepared["chrom"], prepared["start"], prepared["end"]),
                         (inference.CONTIG, 24288, 1024288))
        self.assertEqual(prepared["input"]["sequence_orientation"], "genomic plus strand")
        self.assertFalse(self.out.exists())

    def test_malformed_gene_provider_data_does_not_download_weights(self):
        with patch.object(weights, "ensure_contact_weights") as contact:
            bundle = self.gene_bundle(sequence=b"A" * 1000)
            with patch("xchroma.genes.prepare_gene", return_value=bundle), self.assertRaisesRegex(ValueError, "exactly"):
                inference.run(self.gene_args())
            bundle = self.gene_bundle()
            bundle["output_coordinates"]["end"] += 1000
            with patch("xchroma.genes.prepare_gene", return_value=bundle), self.assertRaisesRegex(ValueError, "1-Mb"):
                inference.run(self.gene_args())
            bundle = self.gene_bundle()
            bundle["gene"]["center0"] += 1
            with patch("xchroma.genes.prepare_gene", return_value=bundle), self.assertRaisesRegex(ValueError, "disagree"):
                inference.run(self.gene_args())
            contact.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_gene_and_direct_dna_have_identical_model_input_negative_strand_keeps_genomic_orientation(self):
        self.runtime()
        bundle = self.gene_bundle(strand=-1, center="tss")
        self.sequence.write_bytes(bundle["sequence"])
        arrays = []
        original_forward = inference._contact_forward
        def capture(x, *args):
            arrays.append(x.copy())
            return original_forward(x, *args)
        with patch.object(inference, "_contact_forward", side_effect=capture):
            direct = inference.run(self.args("--cell-type", "K562"))
            gene_out = self.base / "gene-result"
            with patch("xchroma.genes.prepare_gene", return_value=bundle) as provider:
                record = inference.run(self.gene_args("--center", "tss", "--assembly", "GRCh38", "--out", str(gene_out)))
        provider.assert_called_once_with("MYC", center="tss", assembly="GRCh38", cache_dir=None, offline=False)
        np.testing.assert_array_equal(arrays[0], arrays[1])
        self.assertEqual(record["input"]["prepared"]["input_sha256"], direct["input"]["prepared"]["input_sha256"])
        coords = bundle["output_coordinates"]
        for key, value in coords.items():
            self.assertEqual(record[key], value)
        self.assertEqual(record["internal_sequence_coordinates"], {"assembly": "user_sequence", "chrom": inference.CONTIG,
            "start": 24288, "end": 1024288})
        self.assertEqual(record["gene"]["strand"], -1)
        self.assertEqual(record["input"]["native_genomic_context"], bundle["gene"]["native_context"])
        with np.load(gene_out / "prediction.npz", allow_pickle=False) as result:
            for key, value in coords.items():
                self.assertEqual(result[key].item(), value)
            self.assertEqual(result["gene_symbol"].item(), "MYC")
            self.assertEqual(result["center_mode"].item(), "tss")
            self.assertEqual(result["center_position"].item(), bundle["gene"]["center0"])
            self.assertEqual(result["gene_strand"].item(), -1)
        atac_metadata = json.loads((gene_out / "accessibility.npz.json").read_text())
        self.assertEqual((atac_metadata["chrom"], atac_metadata["start"], atac_metadata["end"]),
                         (inference.CONTIG, 24288, 1024288))
        self.assertEqual(record["status"], "COMPLETE")

    def test_gene_midpoint_full_pipeline_reports_actual_genomic_coordinates(self):
        self.runtime()
        bundle = self.gene_bundle()
        with patch("xchroma.genes.prepare_gene", return_value=bundle):
            record = inference.run(self.gene_args())
        with np.load(self.out / "prediction.npz", allow_pickle=False) as result:
            self.assertEqual(result["center_mode"].item(), "midpoint")
            self.assertEqual(result["start"].item(), bundle["gene"]["center0"] - 500_000)
            self.assertEqual(result["end"].item(), bundle["gene"]["center0"] + 500_000)
            self.assertEqual(result["assembly"].item(), "hg38")
        self.assertEqual(record["input"]["native_length_bp"], inference.NATIVE_BP)


if __name__ == "__main__":
    unittest.main()
