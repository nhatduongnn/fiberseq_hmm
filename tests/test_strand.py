"""Tests for strand-aware position enumeration."""

import numpy as np
from fiberseq_hmm.strand import (
    get_observable_positions,
    build_observation_vector,
    get_inter_observation_distances,
)


def test_watson_positions():
    """Watson (+) strand observes A positions."""
    seq = "ACGTACGT"
    positions = get_observable_positions(seq, '+')
    np.testing.assert_array_equal(positions, [0, 4])


def test_crick_positions():
    """Crick (-) strand observes T positions (= A on reverse complement)."""
    seq = "ACGTACGT"
    positions = get_observable_positions(seq, '-')
    np.testing.assert_array_equal(positions, [3, 7])


def test_no_positions():
    """Sequence with no A or T."""
    seq = "GCGCGC"
    assert len(get_observable_positions(seq, '+')) == 0
    assert len(get_observable_positions(seq, '-')) == 0


def test_case_insensitive():
    """Lowercase sequence should work."""
    seq = "acgtacgt"
    positions = get_observable_positions(seq, '+')
    np.testing.assert_array_equal(positions, [0, 4])


def test_build_observation_vector():
    """Binary observation vector from methylated positions."""
    positions = np.array([0, 4, 8, 12])
    methylated = {4, 12}
    obs = build_observation_vector(positions, methylated)
    np.testing.assert_array_equal(obs, [0, 1, 0, 1])


def test_build_observation_vector_empty():
    """No methylation."""
    positions = np.array([0, 4, 8])
    obs = build_observation_vector(positions, set())
    np.testing.assert_array_equal(obs, [0, 0, 0])


def test_inter_observation_distances():
    """Distances between consecutive positions."""
    positions = np.array([0, 4, 8, 12])
    distances = get_inter_observation_distances(positions)
    np.testing.assert_array_equal(distances, [4, 4, 4])


def test_inter_observation_distances_single():
    """Single position has no distances."""
    positions = np.array([5])
    distances = get_inter_observation_distances(positions)
    assert len(distances) == 0


def test_realistic_sequence():
    """A more realistic yeast-like sequence."""
    seq = "ATATATGCATAT"
    watson = get_observable_positions(seq, '+')
    crick = get_observable_positions(seq, '-')

    # A's at 0, 2, 4, 8, 10
    np.testing.assert_array_equal(watson, [0, 2, 4, 8, 10])
    # T's at 1, 3, 5, 9, 11
    np.testing.assert_array_equal(crick, [1, 3, 5, 9, 11])
