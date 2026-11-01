
import numpy as np
import pytest

from spreading import (
    make_pn,
    capacity_bits,
    alpha_from_snr,
    spread,
    correlate,
    despread
)


# --------------------------------------------------
# Test 1: make_pn properties
# --------------------------------------------------

def test_make_pn_properties():
    pn = make_pn(42, 1000)

    assert len(pn) == 1000
    assert pn.dtype == np.float64
    assert np.all(np.isin(pn, [-1.0, 1.0]))


# --------------------------------------------------
# Test 2: Same seed and different seeds
# --------------------------------------------------

def test_make_pn_seed():
    pn1 = make_pn(42, 1000)
    pn2 = make_pn(42, 1000)
    pn3 = make_pn(123, 1000)

    assert np.array_equal(pn1, pn2)
    assert not np.array_equal(pn1, pn3)


# --------------------------------------------------
# Test 3: Prefix property
# --------------------------------------------------

def test_make_pn_prefix():
    pn_long = make_pn(42, 1000)
    pn_short = make_pn(42, 500)

    assert np.array_equal(pn_long[:500], pn_short)


# --------------------------------------------------
# Test 4: Capacity calculation
# --------------------------------------------------

def test_capacity_bits():
    result = capacity_bits(480000, 1024)

    assert result == 468


# --------------------------------------------------
# Test 5: Alpha calculation with known SNR
# --------------------------------------------------

def test_alpha_from_snr():
    cover = np.ones(1000, dtype=np.float64)

    alpha = alpha_from_snr(cover, 20)

    assert alpha == pytest.approx(0.1)


# --------------------------------------------------
# Test 6: Alpha calculation with zero cover
# --------------------------------------------------

def test_alpha_from_snr_zeros():
    cover = np.zeros(1000, dtype=np.float64)

    with pytest.raises(ValueError):
        alpha_from_snr(cover, 20)


# --------------------------------------------------
# Test 7: Spread output length and values
# --------------------------------------------------

def test_spread_output():
    bits = np.array([0, 1, 0, 1], dtype=np.uint8)

    L = 8
    alpha = 0.1

    pn = make_pn(42, len(bits) * L)

    output = spread(bits, pn, L, alpha)

    assert len(output) == len(bits) * L

    expected = (
        np.repeat(2 * bits.astype(np.float64) - 1, L)
        * pn
        * alpha
    )

    assert np.allclose(output, expected)


# --------------------------------------------------
# Test 8: Clean round trip without cover
# --------------------------------------------------

def test_clean_round_trip():
    bits = np.random.default_rng(10).integers(
        0, 2, size=500, dtype=np.uint8
    )

    L = 64
    alpha = 0.1

    pn = make_pn(42, len(bits) * L)

    spread_signal = spread(bits, pn, L, alpha)

    recovered_bits = despread(
        spread_signal, pn, L, len(bits)
    )

    errors = np.sum(bits != recovered_bits)

    assert errors == 0


# --------------------------------------------------
# Test 9: Round trip with noise cover
# --------------------------------------------------

def test_round_trip_with_noise():
    rng = np.random.default_rng(123)

    bits = rng.integers(
        0, 2, size=500, dtype=np.uint8
    )

    L = 64
    alpha = 0.1

    pn = make_pn(42, len(bits) * L)

    spread_signal = spread(bits, pn, L, alpha)

    # Add random noise with zero mean
    noise = rng.normal(
        loc=0.0,
        scale=0.01,
        size=len(spread_signal)
    )

    received_signal = spread_signal + noise

    recovered_bits = despread(
        received_signal, pn, L, len(bits)
    )

    errors = np.sum(bits != recovered_bits)

    assert errors == 0


# --------------------------------------------------
# Test 10: Wrong PN seed
# --------------------------------------------------

def test_wrong_seed():
    rng = np.random.default_rng(10)

    bits = rng.integers(
        0, 2, size=500, dtype=np.uint8
    )

    L = 64
    alpha = 0.1

    pn_correct = make_pn(42, len(bits) * L)
    pn_wrong = make_pn(123, len(bits) * L)

    spread_signal = spread(
        bits, pn_correct, L, alpha
    )

    recovered_bits = despread(
        spread_signal, pn_wrong, L, len(bits)
    )

    ber = np.mean(bits != recovered_bits)

    assert 0.4 <= ber <= 0.6


# --------------------------------------------------
# Test 11: Input length validation
# --------------------------------------------------

def test_short_pn_in_spread():
    bits = np.array([0, 1, 0, 1], dtype=np.uint8)

    L = 8
    alpha = 0.1

    short_pn = make_pn(42, 10)

    with pytest.raises(ValueError):
        spread(bits, short_pn, L, alpha)


def test_short_signal_in_despread():
    L = 8
    n_bits = 4

    short_signal = np.ones(10)
    pn = make_pn(42, n_bits * L)

    with pytest.raises(ValueError):
        despread(short_signal, pn, L, n_bits)


# --------------------------------------------------
# Test 12: Despread output properties
# --------------------------------------------------

def test_despread_output():
    bits = np.array([0, 1, 1, 0, 1], dtype=np.uint8)

    L = 16
    alpha = 0.1

    pn = make_pn(42, len(bits) * L)

    signal = spread(bits, pn, L, alpha)

    recovered_bits = despread(
        signal, pn, L, len(bits)
    )

    assert recovered_bits.dtype == np.uint8
    assert len(recovered_bits) == len(bits)
    assert np.all(np.isin(recovered_bits, [0, 1]))
    assert np.array_equal(recovered_bits, bits)
