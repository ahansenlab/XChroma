"""Resolve a gene to a verified, assembly-specific plus-strand DNA context.

Ensembl JSON responses, including the regional DNA sequence, are stored as
atomic SHA256-checked cache records. No model weights or ML packages are used.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from .weights import cache_root, _file_lock


NATIVE_BP = 1_048_576
OUTPUT_BP = 1_000_000
_BASE = "https://rest.ensembl.org"
_GENE_ID = re.compile(r"ENSG[0-9]{11}(?:\.([0-9]+))?\Z", re.I)
_SYMBOL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_PRIMARY = {str(i) for i in range(1, 23)} | {"X", "Y", "MT"}
_MAX_JSON = 8 * 1024 * 1024

_REFERENCES = {
    'hg38': dict(assembly='hg38', ensembl='GRCh38', annotation='GRCh38', species='homo_sapiens',
                 label='human', gene_prefix='ENSG', transcript_prefix='ENST', primary=_PRIMARY),
    'mm39': dict(assembly='mm39', ensembl='GRCm39', annotation='GRCm39', species='mus_musculus',
                 label='mouse', gene_prefix='ENSMUSG', transcript_prefix='ENSMUST',
                 primary={str(i) for i in range(1, 20)} | {'X', 'Y', 'MT'}),
    'mm10': dict(assembly='mm10', ensembl='GRCm38', annotation='GRCm39', species='mus_musculus',
                 label='mouse', gene_prefix='ENSMUSG', transcript_prefix='ENSMUST',
                 primary={str(i) for i in range(1, 20)} | {'X', 'Y', 'MT'}),
}


def reference_spec(assembly=None):
    alias = str(assembly or 'hg38').casefold()
    alias = {'grch38': 'hg38', 'grcm39': 'mm39', 'grcm38': 'mm10'}.get(alias, alias)
    if alias not in _REFERENCES:
        raise GeneReferenceError('Gene lookup requires hg38, mm39 or mm10 reference DNA')
    return _REFERENCES[alias]


class GeneReferenceError(ValueError):
    """A requested gene or reference context could not be resolved reliably."""


def _position_chromosome(chrom, spec):
    if not isinstance(chrom, str):
        raise GeneReferenceError('Invalid reference coordinate chromosome')
    match = re.fullmatch(r'(?:chr)?([0-9]{1,2}|X|Y|MT|M)', chrom.strip(), re.I)
    if match is None:
        raise GeneReferenceError('Invalid reference coordinate chromosome')
    name = match.group(1).upper()
    if name == 'M':
        name = 'MT'
    if name not in spec['primary']:
        raise GeneReferenceError('Only primary ' + spec['ensembl'] + ' chromosomes are supported for coordinates')
    return name, 'chrM' if name == 'MT' else 'chr' + name


def parse_reference_query(query, default_assembly='hg38'):
    """Distinguish a gene from an explicitly assembly-qualified 1-based point."""
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 128:
        raise GeneReferenceError('Coordinate input requires a gene name or assembly, chromosome and 1-based position')
    query = query.strip()
    if any(ord(char) < 32 or ord(char) == 127 for char in query):
        raise GeneReferenceError('Invalid reference coordinate or gene name')
    match = re.fullmatch(r'(hg38|GRCh38|mm39|GRCm39|mm10|GRCm38)\s+'
                         r'((?:chr)?(?:[0-9]{1,2}|X|Y|MT|M))'
                         r'(?:\s*:\s*|\s+)([0-9][0-9, ]*)', query, re.I)
    if match:
        spec = reference_spec(match.group(1))
        _, chrom = _position_chromosome(match.group(2), spec)
        if not re.fullmatch(r'[0-9]+|[0-9]{1,3}(?:[ ,]+[0-9]{3})+', match.group(3).strip()):
            raise GeneReferenceError('Invalid reference coordinate: use digits or groups of three separated by commas or spaces')
        position = int(re.sub(r'[, ]', '', match.group(3)))
        if position < 1:
            raise GeneReferenceError('Invalid reference coordinate: the position must be a positive 1-based integer')
        return {'kind': 'position', 'assembly': spec['assembly'], 'chrom': chrom, 'position': position}
    if _SYMBOL.fullmatch(query):
        return {'kind': 'gene', 'gene': query, 'assembly': reference_spec(default_assembly)['assembly']}
    raise GeneReferenceError('Coordinate input requires an explicit assembly and one 1-based position, for example mm10 chr8:127736230')


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _url(path, **params):
    params["content-type"] = "application/json"
    return _BASE + path + "?" + urllib.parse.urlencode(params)


def _check_url(url):
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname != "rest.ensembl.org" or
            parsed.username or parsed.password or parsed.port not in (None, 443) or parsed.fragment):
        raise GeneReferenceError("Reference requests must stay on the official HTTPS Ensembl endpoint")


class _EnsemblRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(request, fp, code, message, headers, newurl)


def _request_json(url):
    """Bounded HTTPS requests; transient HTTP failures get at most two retries."""
    _check_url(url)
    for attempt in range(3):
        request = urllib.request.Request(url, headers={"Accept": "application/json",
            "Content-Type": "application/json", "Accept-Encoding": "identity",
            "User-Agent": "XChroma-gene-reference"})
        try:
            with urllib.request.build_opener(_EnsemblRedirect()).open(request, timeout=15) as response:
                _check_url(response.geturl())
                raw = response.read(_MAX_JSON + 1)
            if len(raw) > _MAX_JSON:
                raise GeneReferenceError("Ensembl response exceeds the supported size")
            value = json.loads(raw)
            if isinstance(value, dict) and "error" in value:
                raise GeneReferenceError("Ensembl: " + str(value["error"]))
            return value
        except urllib.error.HTTPError as exc:
            retry = exc.code == 429 or 500 <= exc.code < 600
            if retry and attempt < 2:
                try:
                    delay = float(exc.headers.get("Retry-After", 1 + attempt))
                except (TypeError, ValueError):
                    delay = 1 + attempt
                if not 0 <= delay <= 5:
                    raise GeneReferenceError("Ensembl is busy; retry later (rate-limit wait exceeds five seconds)") from exc
                time.sleep(delay)
                continue
            raise GeneReferenceError(f"Ensembl returned HTTP {exc.code}; check the gene name or retry later") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise GeneReferenceError("Could not reach Ensembl; check the connection or use a previously cached gene with --offline") from exc
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise GeneReferenceError("Ensembl returned an invalid JSON response; retry later") from exc
    raise GeneReferenceError("Ensembl is unavailable; retry later")


def _read_cached(path, url):
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_JSON + 4096:
            return None
        record = json.loads(path.read_bytes())
        if (record.get("schema_version") != 1 or record.get("url") != url or
                not isinstance(record.get("fetched_at"), str) or
                record.get("response_sha256") != _digest(_json_bytes(record["response"]))):
            return None
        return record
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _cached_json(url, root, offline):
    path = root / (_digest(url.encode("utf-8")) + ".json")
    record = _read_cached(path, url)
    if record is None and offline:
        raise GeneReferenceError("Offline mode: missing or invalid cached gene/reference response; resolve this gene once online")
    if record is None:
        root.mkdir(parents=True, exist_ok=True)
        with _file_lock(path.with_suffix(".lock")):
            record = _read_cached(path, url)
            if record is None:
                value = _request_json(url)
                record = {"schema_version": 1, "url": url,
                    "fetched_at": datetime.now(timezone.utc).isoformat(), "response": value,
                    "response_sha256": _digest(_json_bytes(value))}
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(dir=root, prefix=".reference-", suffix=".partial", delete=False) as stream:
                        temporary = Path(stream.name)
                        stream.write(_json_bytes(record))
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, path)
                    temporary = None
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
    return record["response"], {"url": url, "cache_path": str(path),
        "fetched_at": record["fetched_at"], "response_sha256": record["response_sha256"]}


def _positive_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise GeneReferenceError(f"Invalid Ensembl {label}")
    return value


def _gene_annotation(annotation, spec):
    if not isinstance(annotation, dict) or str(annotation.get("object_type", "")).lower() != "gene":
        raise GeneReferenceError("The Ensembl result is not a gene")
    if annotation.get("species") != spec['species'] or annotation.get("assembly_name") != spec['annotation']:
        raise GeneReferenceError("Gene annotation has a different species or reference assembly")
    identifier = annotation.get("id", "")
    if not isinstance(identifier, str) or not re.fullmatch(spec['gene_prefix'] + r"[0-9]{11}", identifier):
        raise GeneReferenceError("Ensembl returned an invalid gene identifier")
    _positive_int(annotation.get("version"), "gene version")
    first, last = _positive_int(annotation.get("start"), "gene start"), _positive_int(annotation.get("end"), "gene end")
    if last < first or annotation.get("strand") not in (-1, 1):
        raise GeneReferenceError("Invalid Ensembl gene coordinates or strand")
    if not isinstance(annotation.get("display_name"), str) or not annotation["display_name"]:
        raise GeneReferenceError("Ensembl did not supply an official gene symbol")
    return annotation


def _resolve_gene(query, fetch, spec):
    identifier = re.fullmatch(spec['gene_prefix'] + r"[0-9]{11}(?:\.([0-9]+))?", query, re.I)
    if identifier:
        base = query.split(".")[0].upper()
        annotation, receipt = fetch(_url("/lookup/id/" + base, expand=1))
        annotation = _gene_annotation(annotation, spec)
        if annotation["id"] != base or (identifier.group(1) and annotation["version"] != int(identifier.group(1))):
            raise GeneReferenceError("Requested Ensembl gene version does not match current annotation; use an unversioned ID for the current version")
        return annotation, receipt
    candidates, _ = fetch(_url("/xrefs/symbol/" + spec['species'] + "/" + urllib.parse.quote(query, safe=""), object_type="gene"))
    if not isinstance(candidates, list):
        raise GeneReferenceError("Invalid Ensembl symbol lookup response")
    identifiers = sorted({item["id"] for item in candidates if isinstance(item, dict) and
        str(item.get("type", "")).lower() == "gene" and isinstance(item.get("id"), str) and
        re.fullmatch(spec['gene_prefix'] + r"[0-9]{11}", item["id"])})
    if not identifiers:
        raise GeneReferenceError(f"No {spec['label']} gene found for {query!r}")
    if len(identifiers) > 12:
        raise GeneReferenceError("Ambiguous symbol; supply an Ensembl gene ID: " + ", ".join(identifiers))
    matching, primary_candidates, alternatives = [], [], []
    for identifier in identifiers:
        annotation, receipt = fetch(_url("/lookup/id/" + identifier, expand=1))
        annotation = _gene_annotation(annotation, spec)
        if annotation["id"] != identifier:
            raise GeneReferenceError("Ensembl lookup returned a different gene identifier")
        alternatives.append(annotation["display_name"] + " (" + annotation["id"] + ")")
        if annotation.get("seq_region_name") in spec['primary']:
            primary_candidates.append((annotation, receipt))
            if annotation["display_name"].casefold() == query.casefold():
                matching.append((annotation, receipt))
    # Ensembl's symbol endpoint includes registered aliases. Prefer an exact
    # official symbol; otherwise resolve only one unambiguous primary locus.
    # Alternative haplotypes/patches do not create a second primary-gene match.
    if len(matching) == 1:
        return matching[0]
    if not matching and len(primary_candidates) == 1:
        return primary_candidates[0]
    reason = "Ambiguous gene symbol" if len(matching) > 1 or len(primary_candidates) > 1 else "No exact primary-chromosome gene symbol match"
    raise GeneReferenceError(reason + "; use the official symbol or Ensembl ID: " + ", ".join(alternatives))


def _center(annotation, choice, spec):
    start, end = annotation["start"] - 1, annotation["end"]
    if choice == "midpoint":
        return (start + end) // 2, None
    canonical = annotation.get("canonical_transcript")
    transcripts = annotation.get("Transcript", [])
    if canonical:
        if not isinstance(canonical, str) or not re.fullmatch(spec['transcript_prefix'] + r"[0-9]{11}(?:\.[0-9]+)?", canonical):
            raise GeneReferenceError("Ensembl returned an invalid canonical transcript identifier")
        candidates = [t for t in transcripts if t.get("id") == canonical.split(".")[0]]
    else:
        candidates = [t for t in transcripts if t.get("is_canonical") == 1]
    if len(candidates) != 1:
        raise GeneReferenceError("Gene-centered prediction requires a unique canonical transcript")
    transcript = candidates[0]
    if canonical and "." in canonical and transcript.get("version") != int(canonical.split(".")[1]):
        raise GeneReferenceError("Canonical transcript version does not match its annotation")
    first, last = _positive_int(transcript.get("start"), "transcript start"), _positive_int(transcript.get("end"), "transcript end")
    if (transcript.get("strand") != annotation["strand"] or first < annotation["start"] or
            last > end or last < first or transcript.get("seq_region_name") != annotation["seq_region_name"]):
        raise GeneReferenceError("Canonical transcript does not match the gene's coordinates and strand")
    center = first - 1 if annotation["strand"] == 1 else last - 1
    return center, {"ensembl_id": transcript["id"], "version": transcript.get("version"),
                    "start": first - 1, "end": last, "strand": transcript["strand"]}


def _map_transcript(annotation, transcript, fetch, spec):
    """Project the current canonical transcript only when one complete block maps."""
    chromosome = annotation['seq_region_name']
    first, last = transcript['start'] + 1, transcript['end']
    mapping, _ = fetch(_url(f"/map/{spec['species']}/{spec['annotation']}/{chromosome}:{first}..{last}:1/{spec['ensembl']}"))
    blocks = mapping.get('mappings') if isinstance(mapping, dict) else None
    message = 'The canonical transcript cannot be mapped uniquely to mm10; supply mm10 DNA instead.'
    if not isinstance(blocks, list) or len(blocks) != 1:
        raise GeneReferenceError(message)
    original, mapped = blocks[0].get('original'), blocks[0].get('mapped')
    if (not isinstance(original, dict) or not isinstance(mapped, dict)
            or original.get('assembly') != spec['annotation']
            or original.get('seq_region_name') != chromosome
            or original.get('start') != first or original.get('end') != last
            or original.get('strand') != 1 or mapped.get('assembly') != spec['ensembl']
            or mapped.get('seq_region_name') != chromosome or mapped.get('strand') not in (-1, 1)
            or type(mapped.get('start')) is not int or type(mapped.get('end')) is not int
            or mapped['start'] < 1 or mapped['end'] - mapped['start'] != last - first):
        raise GeneReferenceError(message)
    target = dict(transcript, start=mapped['start'] - 1, end=mapped['end'],
                  strand=transcript['strand'] * mapped['strand'])
    source = {'source_assembly': spec['annotation'], 'target_assembly': spec['ensembl'],
              'source_transcript': transcript, 'mapping': blocks[0]}
    return target, source


def prepare_gene(gene, center="tss", assembly=None, cache_dir=None, offline=False):
    """Return one 1,048,576-base context and its central 1-Mb genomic coordinates."""
    spec = reference_spec(assembly)
    if center not in ("midpoint", "tss"):
        raise GeneReferenceError("Gene center must be 'midpoint' or 'tss'")
    if not isinstance(gene, str) or not _SYMBOL.fullmatch(gene.strip()):
        raise GeneReferenceError(f"Supply a single official {spec['label']} gene symbol or {spec['gene_prefix']} gene ID")
    query = gene.strip()
    if re.match(r"ENS[A-Z]*[0-9]", query.upper()) and not re.fullmatch(spec['gene_prefix'] + r'[0-9]{11}(?:\.[0-9]+)?', query, re.I):
        raise GeneReferenceError(f"Supply an {spec['gene_prefix']} gene ID for the selected species, not a transcript/protein ID")
    root, receipts = cache_root(cache_dir) / "references" / "ensembl" / spec['ensembl'], []
    def fetch(url):
        response, receipt = _cached_json(url, root, offline)
        receipts.append(receipt)
        return response, receipt
    annotation, annotation_receipt = _resolve_gene(query, fetch, spec)
    chromosome = annotation.get("seq_region_name")
    if chromosome not in spec['primary']:
        raise GeneReferenceError(f"Only primary {spec['ensembl']} chromosomes are supported for --gene")
    center0, transcript = _center(annotation, center, spec)
    mapping = None
    if spec['assembly'] == 'mm10':
        if center != 'tss':
            raise GeneReferenceError('Mouse mm10 gene lookup requires the canonical TSS')
        transcript, mapping = _map_transcript(annotation, transcript, fetch, spec)
        center0 = transcript['start'] if transcript['strand'] == 1 else transcript['end'] - 1
    left, right = center0 - NATIVE_BP // 2, center0 + NATIVE_BP // 2
    if left < 0:
        raise GeneReferenceError("Gene-centered context extends before the chromosome; no padding or shifted window is applied")
    region_params = {'coord_system_version': spec['ensembl']} if mapping else {}
    region_info, _ = fetch(_url("/info/assembly/" + spec['species'] + "/" + chromosome, **region_params))
    if not isinstance(region_info, dict) or region_info.get("name") not in (None, chromosome):
        raise GeneReferenceError("Ensembl chromosome metadata does not match the requested reference")
    if region_info.get("assembly_name") != spec['ensembl']:
        raise GeneReferenceError("Ensembl chromosome assembly differs from the selected cell reference")
    chromosome_length = _positive_int(region_info.get("length"), "chromosome length")
    if right > chromosome_length:
        raise GeneReferenceError("Gene-centered context extends beyond the chromosome; no padding or shifted window is applied")
    sequence_species = 'human' if spec['assembly'] == 'hg38' else spec['species']
    sequence_url = _url(f"/sequence/region/{sequence_species}/{chromosome}:{left + 1}..{right}:1", coord_system_version=spec['ensembl'])
    sequence_response, sequence_receipt = fetch(sequence_url)
    expected_id = f"chromosome:{spec['ensembl']}:{chromosome}:{left + 1}:{right}:1"
    if not isinstance(sequence_response, dict) or sequence_response.get("id") != expected_id:
        raise GeneReferenceError("Ensembl sequence coordinates/assembly/strand do not match the requested context")
    try:
        sequence = sequence_response["seq"].upper().encode("ascii")
    except (KeyError, AttributeError, UnicodeError) as exc:
        raise GeneReferenceError("Ensembl returned invalid DNA sequence") from exc
    if len(sequence) != NATIVE_BP or set(sequence) - set(b"ACGTN"):
        raise GeneReferenceError("Reference sequence must contain exactly 1,048,576 A/C/G/T/N bases; no padding is applied")
    chrom = "chrM" if chromosome == "MT" else "chr" + chromosome
    coordinates = {"assembly": spec['assembly'], "chrom": chrom, "start": center0 - OUTPUT_BP // 2,
                   "end": center0 + OUTPUT_BP // 2}
    metadata = {"query": gene, "symbol": annotation["display_name"], "ensembl_id": annotation["id"],
        "version": annotation["version"], "strand": transcript['strand'] if mapping else annotation["strand"], "center": center, "center0": center0,
        "coordinate_convention": "0-based half-open", "assembly": spec['assembly'], "ensembl_assembly": spec['ensembl'],
        "gene_coordinates": {"chrom": chrom, "start": annotation["start"] - 1, "end": annotation["end"]},
        "canonical_transcript": transcript, "sequence_strand": 1,
        "native_context": {"assembly": spec['assembly'], "chrom": chrom, "start": left, "end": right},
        "chromosome_length": chromosome_length, "sequence_sha256": _digest(sequence),
        "annotation": annotation_receipt, "sequence_reference": sequence_receipt,
        "reference_requests": receipts, "ensembl_urls": [receipt["url"] for receipt in receipts]}
    if mapping:
        metadata['assembly_mapping'] = mapping
        metadata['gene_coordinates']['assembly'] = 'mm39'
    return {"sequence": sequence, "gene": metadata, "output_coordinates": coordinates}


def prepare_position(chrom, position, *, assembly, cache_dir=None, offline=False):
    """Fetch the chosen build directly around a 1-based point, without liftover."""
    spec = reference_spec(assembly)
    chromosome, chrom = _position_chromosome(chrom, spec)
    if type(position) is not int or position < 1:
        raise GeneReferenceError('Invalid reference coordinate: the position must be a positive 1-based integer')
    center0 = position - 1
    left, right = center0 - NATIVE_BP // 2, center0 + NATIVE_BP // 2
    if left < 0:
        raise GeneReferenceError('Coordinate-centered context extends before the chromosome; no padding or shifted window is applied')
    root = cache_root(cache_dir) / 'references' / 'ensembl' / spec['ensembl']
    receipts = []

    def fetch(url):
        response, receipt = _cached_json(url, root, offline)
        receipts.append(receipt)
        return response, receipt

    region_info, _ = fetch(_url('/info/assembly/' + spec['species'] + '/' + chromosome,
                                coord_system_version=spec['ensembl']))
    if (not isinstance(region_info, dict) or region_info.get('name') not in (None, chromosome)
            or region_info.get('assembly_name') != spec['ensembl']):
        raise GeneReferenceError('Ensembl chromosome metadata differs from the selected coordinate reference')
    chromosome_length = _positive_int(region_info.get('length'), 'chromosome length')
    if right > chromosome_length:
        raise GeneReferenceError('Coordinate-centered context extends beyond the chromosome; no padding or shifted window is applied')
    sequence_species = 'human' if spec['assembly'] == 'hg38' else spec['species']
    sequence_url = _url(f'/sequence/region/{sequence_species}/{chromosome}:{left + 1}..{right}:1',
                        coord_system_version=spec['ensembl'])
    response, sequence_receipt = fetch(sequence_url)
    expected_id = f'chromosome:{spec["ensembl"]}:{chromosome}:{left + 1}:{right}:1'
    if not isinstance(response, dict) or response.get('id') != expected_id:
        raise GeneReferenceError('Ensembl sequence coordinates/assembly/strand do not match the requested context')
    try:
        sequence = response['seq'].upper().encode('ascii')
    except (KeyError, AttributeError, UnicodeError) as exc:
        raise GeneReferenceError('Ensembl returned invalid DNA sequence') from exc
    if len(sequence) != NATIVE_BP or set(sequence) - set(b'ACGTN'):
        raise GeneReferenceError('Reference sequence must contain exactly 1,048,576 A/C/G/T/N bases; no padding is applied')
    native = {'assembly': spec['assembly'], 'chrom': chrom, 'start': left, 'end': right}
    metadata = {'query': f'{spec["assembly"]} {chrom}:{position}', 'position': position,
                'center': 'position', 'center0': center0, 'coordinate_convention': '0-based half-open',
                'assembly': spec['assembly'], 'ensembl_assembly': spec['ensembl'], 'sequence_strand': 1,
                'native_context': native, 'chromosome_length': chromosome_length,
                'sequence_sha256': _digest(sequence), 'sequence_reference': sequence_receipt,
                'reference_requests': receipts, 'ensembl_urls': [receipt['url'] for receipt in receipts]}
    coordinates = {'assembly': spec['assembly'], 'chrom': chrom,
                   'start': center0 - OUTPUT_BP // 2, 'end': center0 + OUTPUT_BP // 2}
    return {'sequence': sequence, 'position': metadata, 'output_coordinates': coordinates}
