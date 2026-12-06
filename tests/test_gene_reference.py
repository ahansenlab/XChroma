"""Small mocked Ensembl responses; no model loads or network calls."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse

from xchroma import genes


GENE_ID = "ENSG00000136997"
OTHER_ID = "ENSG00000141510"


def gene_annotation(strand=1):
    return {"id": GENE_ID, "version": 17, "object_type": "Gene", "species": "homo_sapiens",
        "assembly_name": "GRCh38", "display_name": "MYC", "seq_region_name": "8",
        "start": 1_000_001, "end": 1_000_100, "strand": strand,
        "canonical_transcript": "ENST00000621592.8", "Transcript": [
            {"id": "ENST00000621592", "version": 8, "object_type": "Transcript",
             "start": 1_000_011, "end": 1_000_090, "strand": strand,
             "seq_region_name": "8", "is_canonical": 1}]}


class GeneReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cache = Path(self.temp.name) / "cache"
        self.annotation = gene_annotation()
        self.annotations = {GENE_ID: self.annotation}
        self.calls = []
        self.length = 3_000_000
        self.payload = "A" * (genes.NATIVE_BP - 1) + "C"

    def response(self, url):
        self.calls.append(url)
        path = urllib.parse.urlsplit(url).path
        if path.startswith("/xrefs/symbol/"):
            return [{"id": identifier, "type": "gene"} for identifier in self.annotations] + [{"id": "LRG_1397", "type": "gene"}]
        if path.startswith("/lookup/id/"):
            return copy.deepcopy(self.annotations[path.split("/")[-1]])
        if path.startswith("/info/assembly/"):
            # The live Ensembl endpoint currently returns null name/coord_system.
            return {"name": None, "length": self.length, "coord_system": None, "assembly_name": "GRCh38"}
        if path.startswith("/sequence/region/"):
            chrom, interval, strand = path.split("/")[-1].split(":")
            start, end = interval.split("..")
            return {"id": f"chromosome:GRCh38:{chrom}:{start}:{end}:{strand}", "seq": self.payload}
        raise AssertionError(url)

    def prepare(self, query="MYC", **kwargs):
        with patch.object(genes, "_request_json", side_effect=self.response):
            return genes.prepare_gene(query, cache_dir=self.cache, **kwargs)

    def test_midpoint_and_rest_conversion_are_exact(self):
        result = self.prepare()
        self.assertEqual(result["gene"]["center0"], 1_000_050)
        self.assertEqual(result["output_coordinates"], {"assembly": "hg38", "chrom": "chr8", "start": 500_050, "end": 1_500_050})
        self.assertEqual(result["gene"]["native_context"]["start"], 475_762)
        self.assertEqual(result["gene"]["native_context"]["end"], 1_524_338)
        self.assertIn("/8:475763..1524338:1?", self.calls[-1])
        self.assertEqual(len(result["sequence"]), genes.NATIVE_BP)
        self.assertEqual(result["gene"]["sequence_sha256"], hashlib.sha256(result["sequence"]).hexdigest())
        self.assertTrue(result["gene"]["annotation"]["fetched_at"])
        self.assertEqual(result["gene"]["version"], 17)

    def test_negative_strand_tss_uses_canonical_end_but_plus_strand_dna(self):
        self.annotation.update(gene_annotation(-1))
        result = self.prepare(center="tss")
        self.assertEqual(result["gene"]["center0"], 1_000_089)
        self.assertEqual(result["gene"]["strand"], -1)
        self.assertEqual(result["gene"]["sequence_strand"], 1)
        self.assertEqual(result["sequence"], self.payload.encode())
        self.assertIn(":1?", self.calls[-1])
        self.assertEqual(result["gene"]["canonical_transcript"]["ensembl_id"], "ENST00000621592")

    def test_positive_tss_and_odd_length_midpoint(self):
        result = self.prepare(center="tss")
        self.assertEqual(result["gene"]["center0"], 1_000_010)
        self.annotation["end"] = 1_000_101
        with tempfile.TemporaryDirectory() as fresh, patch.object(genes, "_request_json", side_effect=self.response):
            odd = genes.prepare_gene(GENE_ID, cache_dir=fresh)
        self.assertEqual(odd["gene"]["center0"], 1_000_050)

    def test_gene_ids_and_versions_bypass_symbol_lookup(self):
        result = self.prepare(GENE_ID + ".17", assembly="GRCh38")
        self.assertEqual(result["gene"]["ensembl_id"], GENE_ID)
        self.assertFalse(any("/xrefs/" in url for url in self.calls))
        with self.assertRaisesRegex(genes.GeneReferenceError, "version"):
            self.prepare(GENE_ID + ".16")

    def test_invalid_queries_and_assemblies_fail_before_network(self):
        with patch.object(genes, "_request_json") as request:
            for query in ("", " ", "../MYC", "MYC; rm", "MYC/TP53", "ENST00000621592", "MYC?x=1", None):
                with self.subTest(query=query), self.assertRaises(genes.GeneReferenceError):
                    genes.prepare_gene(query, cache_dir=self.cache)
            for assembly in ("hg19", "mm39", "GRCh37"):
                with self.assertRaisesRegex(genes.GeneReferenceError, "GRCh38"):
                    genes.prepare_gene("MYC", assembly=assembly, cache_dir=self.cache)
            with self.assertRaisesRegex(genes.GeneReferenceError, "center"):
                genes.prepare_gene("MYC", center="promoter", cache_dir=self.cache)
            request.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_ambiguous_symbol_lists_gene_ids_without_selecting_one(self):
        other = gene_annotation()
        other["id"] = OTHER_ID
        self.annotations[OTHER_ID] = other
        with self.assertRaisesRegex(genes.GeneReferenceError, "Ambiguous") as error:
            self.prepare()
        self.assertIn(GENE_ID, str(error.exception))
        self.assertIn(OTHER_ID, str(error.exception))
        self.assertFalse(any("/sequence/" in url for url in self.calls))

    def test_alias_is_not_silently_accepted_as_an_official_symbol(self):
        self.annotation["display_name"] = "TP53"
        with self.assertRaisesRegex(genes.GeneReferenceError, "No exact"):
            self.prepare("P53")

    def test_gene_symbol_starting_with_ens_is_not_mistaken_for_an_id(self):
        self.annotation["display_name"] = "ENSA"
        self.assertEqual(self.prepare("ENSA")["gene"]["symbol"], "ENSA")

    def test_wrong_assembly_species_type_and_nonprimary_contigs_rejected(self):
        for replacement in ({"assembly_name": "GRCh37"}, {"species": "mus_musculus"},
                            {"object_type": "Transcript"}, {"seq_region_name": "KI270728.1"}):
            with self.subTest(replacement=replacement), tempfile.TemporaryDirectory() as cache:
                self.annotation.update(gene_annotation())
                self.annotation.update(replacement)
                with patch.object(genes, "_request_json", side_effect=self.response), self.assertRaises(genes.GeneReferenceError):
                    genes.prepare_gene(GENE_ID, cache_dir=cache)
        self.assertFalse(any("/sequence/" in url for url in self.calls))

    def test_both_chromosome_edges_fail_before_sequence_download(self):
        self.annotation["start"], self.annotation["end"] = 1, 100
        with self.assertRaisesRegex(genes.GeneReferenceError, "before the chromosome"):
            self.prepare()
        self.annotation.update(gene_annotation())
        self.length = 1_100_000
        with tempfile.TemporaryDirectory() as cache, patch.object(genes, "_request_json", side_effect=self.response):
            with self.assertRaisesRegex(genes.GeneReferenceError, "beyond the chromosome"):
                genes.prepare_gene(GENE_ID, cache_dir=cache)
        self.assertFalse(any("/sequence/" in url for url in self.calls))

    def test_missing_or_conflicting_canonical_transcript_rejected(self):
        self.annotation["canonical_transcript"] = "ENST00000000000.1"
        with self.assertRaisesRegex(genes.GeneReferenceError, "canonical transcript"):
            self.prepare(center="tss")
        self.assertFalse(any("/sequence/" in url for url in self.calls))

    def test_cache_reuse_and_offline_never_call_network(self):
        first = self.prepare()
        with patch.object(genes, "_request_json") as request:
            for offline in (False, True):
                again = genes.prepare_gene("MYC", cache_dir=self.cache, offline=offline)
                self.assertEqual(again, first)
            request.assert_not_called()
        self.assertFalse(list(self.cache.rglob("*.partial")))

    def test_corrupted_cached_dna_is_rejected_offline_and_refetched_online(self):
        first = self.prepare()
        path = Path(first["gene"]["sequence_reference"]["cache_path"])
        cached = json.loads(path.read_text())
        cached["response"]["seq"] = "T" + cached["response"]["seq"][1:]
        path.write_text(json.dumps(cached))
        with patch.object(genes, "_request_json") as request:
            with self.assertRaisesRegex(genes.GeneReferenceError, "Offline mode"):
                genes.prepare_gene("MYC", cache_dir=self.cache, offline=True)
            request.assert_not_called()
        self.calls.clear()
        again = self.prepare()
        self.assertEqual(first["sequence"], again["sequence"])
        self.assertEqual(len(self.calls), 1)
        self.assertIn("/sequence/", self.calls[0])

    def test_offline_missing_cache_creates_nothing(self):
        with patch.object(genes, "_request_json") as request:
            with self.assertRaisesRegex(genes.GeneReferenceError, "Offline mode"):
                genes.prepare_gene("MYC", cache_dir=self.cache, offline=True)
            request.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_sequence_response_wrong_coordinates_strand_or_length_is_rejected(self):
        for override in ({"id": "chromosome:GRCh38:8:475763:1524338:-1"},
                         {"id": "chromosome:GRCh37:8:475763:1524338:1"}, {"seq": "ACGT"}):
            def altered(url):
                response = self.response(url)
                if "/sequence/" in url:
                    response.update(override)
                return response
            with self.subTest(override=override), tempfile.TemporaryDirectory() as cache, \
                    patch.object(genes, "_request_json", side_effect=altered):
                with self.assertRaises(genes.GeneReferenceError):
                    genes.prepare_gene("MYC", cache_dir=cache)

    def test_failed_network_response_does_not_create_partial_cache(self):
        with patch.object(genes, "_request_json", side_effect=genes.GeneReferenceError("offline")):
            with self.assertRaises(genes.GeneReferenceError):
                genes.prepare_gene("MYC", cache_dir=self.cache)
        self.assertFalse(list(self.cache.rglob("*.json")))
        self.assertFalse(list(self.cache.rglob("*.partial")))

    def test_transient_http_error_retries_are_bounded(self):
        url = genes._url("/lookup/id/" + GENE_ID)
        class Response(io.BytesIO):
            def geturl(self):
                return url
        error = urllib.error.HTTPError(url, 429, "rate limited", {"Retry-After": "0"}, None)
        with patch.object(genes.urllib.request, "build_opener") as opener, patch.object(genes.time, "sleep"):
            opener.return_value.open.side_effect = [error, Response(b'{"ok":true}')]
            self.assertEqual(genes._request_json(url), {"ok": True})
            self.assertEqual(opener.return_value.open.call_count, 2)
            opener.return_value.open.reset_mock()
            opener.return_value.open.side_effect = error
            with self.assertRaisesRegex(genes.GeneReferenceError, "HTTP 429"):
                genes._request_json(url)
            self.assertEqual(opener.return_value.open.call_count, 3)


if __name__ == "__main__":
    unittest.main()
