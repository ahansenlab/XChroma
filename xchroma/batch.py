"""Sequential, resumable gene-list and BED prediction using one resident model pair."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

WINDOW_BP = 1_000_000
FLANK_BP = 24_288


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _name(value):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value)).strip('._')[:100] or 'region'


def read_genes(path):
    """Read one symbol/Ensembl ID per line; comments and one optional header are allowed."""
    rows = []
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line_no, line in enumerate(stream, 1):
            value = line.strip()
            if not value or value.startswith('#'):
                continue
            if not rows and value.lower() in ('gene', 'gene_symbol', 'gene_id'):
                continue
            if len(value) > 256 or re.search(r'\s|[\x00-\x1f]', value):
                raise ValueError(f'Gene list line {line_no}: expected one gene symbol or ID per line')
            rows.append({'index': len(rows) + 1, 'line': line_no, 'name': value, 'gene': value})
    if not rows:
        raise ValueError('Gene list contains no genes')
    return rows


def read_bed(path):
    """Center the fixed 1-Mb output at the midpoint of each 0-based half-open BED interval."""
    rows = []
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line_no, line in enumerate(stream, 1):
            value = line.strip()
            if not value or value.startswith(('#', 'track ', 'browser ')):
                continue
            fields = value.split()
            if len(fields) < 3:
                raise ValueError(f'BED line {line_no}: expected chromosome, start and end')
            chrom = fields[0]
            if not re.fullmatch(r'[A-Za-z0-9_.-]+', chrom):
                raise ValueError(f'BED line {line_no}: invalid chromosome name')
            try:
                start, end = int(fields[1]), int(fields[2])
            except ValueError as exc:
                raise ValueError(f'BED line {line_no}: start/end must be integers') from exc
            if start < 0 or end <= start:
                raise ValueError(f'BED line {line_no}: require 0 <= start < end')
            center = (start + end) // 2
            output_start = center - WINDOW_BP // 2
            if output_start < FLANK_BP:
                raise ValueError(f'BED line {line_no}: center is too close to the chromosome start for the full DNA context')
            name = fields[3] if len(fields) > 3 else f'{chrom}_{start}_{end}'
            rows.append({'index': len(rows) + 1, 'line': line_no, 'name': name,
                         'chrom': chrom, 'start': start, 'end': end, 'center': center,
                         'region': f'{chrom}:{output_start}-{output_start + WINDOW_BP}'})
    if not rows:
        raise ValueError('BED contains no regions')
    return rows


def build_parser():
    parser = argparse.ArgumentParser(prog='xchroma predict',
        description='Predict a gene list or BED sequentially, reusing models and completed results.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--genes', type=Path, help='One gene symbol or Ensembl ID per line')
    source.add_argument('--bed', type=Path, help='BED intervals; each midpoint centers a fixed 1-Mb output')
    parser.add_argument('--genome-fa', type=Path, help='Indexed reference FASTA (required with --bed)')
    parser.add_argument('--assembly', help='Reference assembly; hg38, mm10 or mm39 for genes')
    parser.add_argument('--cell-type', required=True)
    parser.add_argument('--out', type=Path, help='Batch output directory (optional for a new batch)')
    parser.add_argument('--resume', action='store_true', help='Resume the identical batch in --out')
    parser.add_argument('--profile', choices=('mean', 'ensemble'), default='mean')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--no-cache', action='store_true', help='Disable numerical result caching; keep weight caching')
    parser.add_argument('--no-open', action='store_true', help=argparse.SUPPRESS)
    return parser


def _atomic_json(path, value):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix='.' + path.name,
                                      suffix='.tmp', encoding='utf-8', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            import os
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def _summary(directory, state):
    with tempfile.NamedTemporaryFile('w', dir=directory, prefix='.summary', suffix='.tmp',
                                      encoding='utf-8', newline='', delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['index', 'input', 'status', 'cache_hit', 'output_dir', 'prediction', 'error'])
        for row in state['rows']:
            writer.writerow([row['index'], row['name'], row['status'], row.get('cache_hit', ''),
                             row.get('output_dir', ''), row.get('prediction', ''), row.get('error', '')])
    temporary.replace(directory / 'summary.tsv')


def _save(directory, state):
    state['updated_utc'] = _now()
    _atomic_json(directory / 'batch_manifest.json', state)
    _summary(directory, state)


def _new_directory(base):
    if not base.exists():
        return base
    number = 2
    while base.with_name(base.name + f'_{number}').exists():
        number += 1
    return base.with_name(base.name + f'_{number}')


def _verified_output(directory, row):
    if row.get('status') != 'COMPLETE' or not row.get('checksums'):
        return False
    try:
        folder = (directory / row['output_dir']).resolve()
        if not folder.is_relative_to(directory) or not folder.is_dir():
            return False
        for name, expected in row['checksums'].items():
            path = (folder / name).resolve()
            if not path.is_relative_to(folder) or not path.is_file() or _sha256(path) != expected:
                return False
        return True
    except (KeyError, OSError, ValueError):
        return False


def _reference_identity(path, rows):
    """Validate every requested native window and hash only the reference bases actually used."""
    import pysam
    index = Path(str(path) + '.fai')
    if not index.is_file():
        raise ValueError(f'Indexed FASTA required; missing {index}. Create its index with samtools faidx.')
    contexts = []
    with pysam.FastaFile(str(path)) as fasta:
        for row in rows:
            start = row['center'] - (WINDOW_BP // 2 + FLANK_BP)
            end = start + WINDOW_BP + 2 * FLANK_BP
            if row['chrom'] not in fasta.references or end > fasta.get_reference_length(row['chrom']):
                raise ValueError(f"BED line {row['line']}: full DNA context is outside the reference chromosome")
            sequence = fasta.fetch(row['chrom'], start, end).upper()
            if len(sequence) != WINDOW_BP + 2 * FLANK_BP or re.search('[^ACGTN]', sequence):
                raise ValueError(f"BED line {row['line']}: reference context must contain only A/C/G/T/N")
            contexts.append(hashlib.sha256(sequence.encode('ascii')).hexdigest())
    return {'path': str(path), 'native_context_sha256': contexts}


def run(args):
    from .api import Predictor
    from .weights import canonical_cell_type
    if args.threads < 1:
        raise ValueError('--threads must be positive')
    if args.resume and args.out is None:
        raise ValueError('--resume requires --out pointing to the existing batch')
    if args.bed and (not args.genome_fa or not args.assembly):
        raise ValueError('--bed requires --genome-fa and --assembly')
    if args.genes and args.genome_fa:
        raise ValueError('--genome-fa is only used with --bed')
    source = (args.genes or args.bed).expanduser().resolve()
    rows = read_genes(source) if args.genes else read_bed(source)
    cell = canonical_cell_type(args.cell_type, profile=args.profile)
    reference = args.genome_fa.expanduser().resolve() if args.genome_fa else None
    reference_identity = _reference_identity(reference, rows) if reference else None
    with Predictor(cell, device=args.device, profile=args.profile, cache_dir=args.cache_dir,
                   offline=args.offline, threads=args.threads, cache_results=not args.no_cache) as predictor:
        identity = {'schema_version': 1, 'kind': 'genes' if args.genes else 'bed',
                    'input_sha256': _sha256(source), 'rows': rows, 'assembly': args.assembly,
                    'reference': reference_identity, 'predictor': predictor.identity,
                    'device': args.device, 'threads': args.threads, 'plots': not args.no_plot,
                    'reference_resolver_sha256': _sha256(Path(__file__).with_name('genes.py')),
                    'implementation_sha256': _sha256(Path(__file__))}
        # Normalize objects from third-party registries to the stored JSON representation.
        identity = json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))
        directory = (args.out or Path(f'{_name(source.stem)}_{_name(cell)}')).expanduser().resolve()
        if not args.resume:
            if args.out is None:
                directory = _new_directory(directory)
            directory.mkdir(parents=True, exist_ok=False)
        elif not directory.is_dir():
            raise ValueError('--resume directory does not exist')
        import fcntl
        with (directory / '.batch.lock').open('a') as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError('This batch is already running in another process') from exc
            state_path = directory / 'batch_manifest.json'
            if args.resume:
                try:
                    state = json.loads(state_path.read_text())
                except (OSError, ValueError) as exc:
                    raise ValueError('Cannot resume: missing or invalid batch_manifest.json') from exc
                if not isinstance(state, dict):
                    raise ValueError('Cannot resume: invalid batch manifest')
                if state.get('identity') != identity:
                    raise ValueError('Cannot resume: input, model, calibration, reference or prediction options differ; use a new output directory')
                if not isinstance(state.get('rows'), list) or len(state['rows']) != len(rows):
                    raise ValueError('Cannot resume: incomplete batch row records')
                if any(not isinstance(saved, dict) or any(saved.get(key) != value for key, value in original.items())
                       for saved, original in zip(state['rows'], rows)):
                    raise ValueError('Cannot resume: batch input rows were changed')
            else:
                state = {'schema_version': 1, 'identity': identity, 'source': str(source),
                         'created_utc': _now(), 'rows': [{**row, 'status': 'PENDING'} for row in rows]}
            state['status'] = 'RUNNING'
            _save(directory, state)
            try:
                for row in state['rows']:
                    if _verified_output(directory, row):
                        print(f"[{row['index']}/{len(rows)}] {row['name']}: already complete", flush=True)
                        continue
                    folder = _new_directory(directory / f"{row['index']:06d}_{_name(row['name'])}_{_name(cell)}")
                    row.update(status='RUNNING', output_dir=folder.name)
                    for key in ('error', 'cache_hit', 'prediction', 'checksums'):
                        row.pop(key, None)
                    _save(directory, state)
                    print(f"[{row['index']}/{len(rows)}] {row['name']}", flush=True)
                    try:
                        if args.genes:
                            result = predictor.predict_gene(row['gene'], assembly=args.assembly,
                                                            out=folder, no_plot=args.no_plot)
                        else:
                            result = predictor.predict_region(reference, row['region'], assembly=args.assembly,
                                                              out=folder, no_plot=args.no_plot)
                        output = Path(result.output_dir).resolve()
                        if output != folder:
                            raise RuntimeError('Predictor returned an unexpected result directory')
                        if result.manifest.get('status') != 'COMPLETE':
                            raise RuntimeError('Prediction did not finish successfully')
                        checksums = {file.name: _sha256(file) for file in output.iterdir() if file.is_file()}
                        prediction = result.manifest['files']['prediction']
                        if prediction not in checksums:
                            raise RuntimeError('Prediction output is missing')
                        row.update(status='COMPLETE', cache_hit=bool(result.cache_hit), checksums=checksums,
                                   prediction=str(Path(folder.name) / prediction), completed_utc=_now())
                    except Exception as exc:
                        row.update(status='FAILED', error=f'{type(exc).__name__}: {exc}')
                        print(f"  failed: {row['error']}", file=sys.stderr, flush=True)
                    _save(directory, state)
            except BaseException:
                state['status'] = 'INTERRUPTED'
                _save(directory, state)
                raise
            state['status'] = 'COMPLETE' if all(r['status'] == 'COMPLETE' for r in state['rows']) else 'PARTIAL'
            _save(directory, state)
    state['output_dir'] = str(directory)
    return state


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        state = run(args)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        print(f'xchroma predict: {exc}', file=sys.stderr)
        return 1
    completed = sum(row['status'] == 'COMPLETE' for row in state['rows'])
    print(f"Completed {completed}/{len(state['rows'])}. Results: {state['output_dir']}")
    print(f"Summary: {Path(state['output_dir']) / 'summary.tsv'}")
    return 0 if state['status'] == 'COMPLETE' else 1
