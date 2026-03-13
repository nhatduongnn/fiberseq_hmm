"""Data loading from parquet + FASTA, output to BED."""

import numpy as np
from pathlib import Path
from Bio import SeqIO
import pyarrow.parquet as pq

from .strand import get_observable_positions, build_observation_vector
from .emissions import get_position_kmer_rates


def load_reference_sequence(fasta_path: str) -> str:
    """Load first sequence from FASTA file, return uppercase string."""
    for rec in SeqIO.parse(fasta_path, 'fasta'):
        return str(rec.seq).upper()
    raise ValueError(f"No sequences found in {fasta_path}")


def load_reference_sequences(fasta_path: str) -> dict[str, str]:
    """Load all sequences from FASTA file, return {chrom: sequence} dict."""
    seqs = {}
    for rec in SeqIO.parse(fasta_path, 'fasta'):
        seqs[rec.id] = str(rec.seq).upper()
    if not seqs:
        raise ValueError(f"No sequences found in {fasta_path}")
    return seqs


def load_fibers_from_parquet(
    parquet_paths: list[str],
    fasta_path: str,
    region_start: int,
    region_end: int,
    chrom: str = 'chrIII',
    min_qual: float = 0.4,
    min_observable: int = 20,
    chunk_size: int = 2_000_000,
    kmer_rates: dict = None,
    ref_seq: str = None,
) -> list[dict]:
    """Load fibers overlapping a region, build binary observation vectors.

    Fibers only need to partially overlap the region. Each fiber's observation
    vector is clipped to the positions actually covered by the fiber's alignment.
    Fibers with fewer than min_observable positions in the region are dropped.

    Args:
        ref_seq: Pre-loaded reference sequence for this chromosome. If None,
                 loads from fasta_path (first sequence only — single-chrom use).

    Returns list of dicts with keys:
        read_id, strand, positions (observable A/T positions covered by fiber),
        observations (binary array), meth_positions (set of methylated positions),
        fiber_start, fiber_end (alignment bounds clipped to region)
    """
    if ref_seq is None:
        ref_seq = load_reference_sequence(fasta_path)
    region_seq = ref_seq[region_start:region_end]

    # Get observable positions for both strands (in genomic coords)
    watson_positions = get_observable_positions(region_seq, '+') + region_start
    crick_positions = get_observable_positions(region_seq, '-') + region_start

    # Load fibers from parquet (reuses pattern from plot_region_accessibility.py)
    fibers_raw = {}

    for path in parquet_paths:
        pf = pq.ParquetFile(path)
        columns = ['read_id', 'chrom', 'ref_position', 'ref_mod_strand',
                    'alignment_start', 'alignment_end', 'mod_qual']

        for batch in pf.iter_batches(batch_size=chunk_size, columns=columns):
            df = batch.to_pandas()
            df = df[(df['chrom'] == chrom) & (df['ref_position'] > 0)]

            if len(df) == 0:
                continue

            # Get fibers that overlap the region (any overlap)
            fiber_df = df.groupby('read_id', as_index=False).agg({
                'alignment_start': 'first',
                'alignment_end': 'first',
                'ref_mod_strand': 'first'
            })

            fiber_df = fiber_df[
                (fiber_df['alignment_start'] < region_end) &
                (fiber_df['alignment_end'] > region_start)
            ]

            if len(fiber_df) > 0:
                overlapping_reads = set(fiber_df['read_id'])

                for _, row in fiber_df.iterrows():
                    read_id = row['read_id']
                    if read_id not in fibers_raw:
                        fibers_raw[read_id] = {
                            'read_id': read_id,
                            'start': int(row['alignment_start']),
                            'end': int(row['alignment_end']),
                            'strand': row['ref_mod_strand'],
                            'meth_positions': set()
                        }

                # Get methylation calls
                meth_df = df[(df['read_id'].isin(overlapping_reads)) & (df['mod_qual'] >= min_qual)]
                for read_id, pos in zip(meth_df['read_id'], meth_df['ref_position']):
                    if read_id in fibers_raw:
                        fibers_raw[read_id]['meth_positions'].add(int(pos))

            del df

    # Build observation vectors, clipped to each fiber's actual coverage
    result = []
    for fiber in fibers_raw.values():
        strand = fiber['strand']
        all_positions = watson_positions if strand == '+' else crick_positions

        # Clip to positions within both the region AND the fiber's alignment
        fiber_start = max(fiber['start'], region_start)
        fiber_end = min(fiber['end'], region_end)
        mask = (all_positions >= fiber_start) & (all_positions < fiber_end)
        positions = all_positions[mask]

        if len(positions) < min_observable:
            continue

        observations = build_observation_vector(positions, fiber['meth_positions'])

        fiber_dict = {
            'read_id': fiber['read_id'],
            'strand': strand,
            'positions': positions,
            'observations': observations,
            'meth_positions': fiber['meth_positions'],
            'fiber_start': fiber_start,
            'fiber_end': fiber_end,
        }

        if kmer_rates is not None:
            fiber_dict['kmer_rates'] = get_position_kmer_rates(
                ref_seq, positions, strand, kmer_rates)

        result.append(fiber_dict)

    return result


def states_to_bed(states: np.ndarray, positions: np.ndarray,
                  fiber_id: str, chrom: str = 'chrIII') -> list[str]:
    """Convert state array to BED intervals.

    Merges consecutive positions with the same state into intervals.
    State 0 = OPEN, State 1 = PROTECTED.
    """
    state_names = {0: 'OPEN', 1: 'PROTECTED'}
    lines = []

    if len(states) == 0:
        return lines

    current_state = states[0]
    interval_start = positions[0]

    for i in range(1, len(states)):
        if states[i] != current_state:
            # End current interval
            interval_end = positions[i - 1] + 1  # BED is half-open
            lines.append(f"{chrom}\t{interval_start}\t{interval_end}\t{state_names[current_state]}\t{fiber_id}")
            current_state = states[i]
            interval_start = positions[i]

    # Final interval
    interval_end = positions[-1] + 1
    lines.append(f"{chrom}\t{interval_start}\t{interval_end}\t{state_names[current_state]}\t{fiber_id}")

    return lines
