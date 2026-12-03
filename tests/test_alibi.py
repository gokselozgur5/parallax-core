import numpy as np
import pytest
from parallax.alibi import alibi_causal_attention, build_alibi_bias_matrix, get_alibi_slopes


def test_get_alibi_slopes_shapes_and_values() -> None:
    slopes_4 = get_alibi_slopes(4)
    assert slopes_4.shape == (4,)
    assert slopes_4[0] > slopes_4[-1]
    assert np.all(slopes_4 > 0.0)


@pytest.mark.parametrize("num_heads", [3, 5, 6, 10, 12])
def test_get_alibi_slopes_non_power_of_2(num_heads: int) -> None:
    slopes = get_alibi_slopes(num_heads)
    assert slopes.shape == (num_heads,)
    assert np.all(slopes > 0.0)
    assert np.all(np.isfinite(slopes))

    closest_power_of_2 = 2 ** int(np.floor(np.log2(num_heads)))
    # First `closest_power_of_2` slopes match standard power-of-2 slopes
    base_slopes = get_alibi_slopes(closest_power_of_2)
    np.testing.assert_allclose(slopes[:closest_power_of_2], base_slopes)


def test_build_alibi_bias_matrix_diagonal() -> None:
    bias = build_alibi_bias_matrix(num_heads=2, seq_len=4)
    assert bias.shape == (2, 4, 4)
    # Diagonal should be 0 since relative distance is 0
    for h in range(2):
        assert np.all(np.diag(bias[h]) == 0.0)


def test_alibi_causal_attention_output() -> None:
    np.random.seed(42)
    num_heads, seq_len, head_dim = 2, 8, 16
    q = np.random.randn(num_heads, seq_len, head_dim)
    k = np.random.randn(num_heads, seq_len, head_dim)
    v = np.random.randn(num_heads, seq_len, head_dim)
    out = alibi_causal_attention(q, k, v)
    assert out.shape == (num_heads, seq_len, head_dim)
    assert np.all(np.isfinite(out))


def test_alibi_causal_attention_non_power_of_2() -> None:
    np.random.seed(42)
    num_heads, seq_len, head_dim = 6, 8, 16
    q = np.random.randn(num_heads, seq_len, head_dim)
    k = np.random.randn(num_heads, seq_len, head_dim)
    v = np.random.randn(num_heads, seq_len, head_dim)
    out = alibi_causal_attention(q, k, v)
    assert out.shape == (num_heads, seq_len, head_dim)
    assert np.all(np.isfinite(out))


def test_build_alibi_bias_causal_future_keys_masked() -> None:
    from parallax.dispatch.alibi import build_alibi_bias

    bias = build_alibi_bias(num_heads=8, q_len=2, k_len=2, causal=True)
    assert bias[0, 0, 1] <= -1e9


@pytest.mark.parametrize("bad_heads", [0, -1, -8])
def test_get_alibi_slopes_rejects_non_positive_heads(bad_heads: int) -> None:
    with pytest.raises(ValueError, match="num_heads"):
        get_alibi_slopes(bad_heads)


def test_build_alibi_bias_matrix_rejects_negative_seq_len() -> None:
    with pytest.raises(ValueError, match="seq_len"):
        build_alibi_bias_matrix(num_heads=4, seq_len=-1)


def test_alibi_single_head_and_zero_seq_len() -> None:
    slopes = get_alibi_slopes(1)
    assert slopes.shape == (1,)
    assert np.isfinite(slopes[0])
    empty_bias = build_alibi_bias_matrix(num_heads=1, seq_len=0)
    assert empty_bias.shape == (1, 0, 0)


def test_alibi_causal_attention_masks_future_tokens() -> None:
    rng = np.random.default_rng(7)
    q = rng.standard_normal((2, 4, 8))
    k = rng.standard_normal((2, 4, 8))
    v = rng.standard_normal((2, 4, 8))
    out_orig = alibi_causal_attention(q, k, v)
    v_future_changed = v.copy()
    v_future_changed[:, 2:, :] += 100.0
    out_changed = alibi_causal_attention(q, k, v_future_changed)
    np.testing.assert_allclose(out_orig[:, :2, :], out_changed[:, :2, :], atol=1e-6)


def test_alibi_causal_attention_rejects_mismatched_or_non_3d_shapes() -> None:
    q = np.zeros((2, 4, 8), dtype=np.float32)
    k_bad = np.zeros((2, 3, 8), dtype=np.float32)
    v = np.zeros((2, 4, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="matching 3D shapes"):
        alibi_causal_attention(q, k_bad, v)
    with pytest.raises(ValueError, match="matching 3D shapes"):
        alibi_causal_attention(np.zeros((4, 8)), np.zeros((4, 8)), np.zeros((4, 8)))


def test_alibi_causal_attention_zero_seq_len() -> None:
    empty = np.zeros((2, 0, 8), dtype=np.float32)
    out = alibi_causal_attention(empty, empty, empty)
    assert out.shape == (2, 0, 8)


def test_alibi_bias_matrix_decays_with_distance() -> None:
    bias = build_alibi_bias_matrix(num_heads=4, seq_len=5)
    for h in range(4):
        # Lower triangle (past keys) should be strictly decreasing as distance grows
        row = bias[h, 4, :]
        assert np.all(np.diff(row) > 0)
        assert row[-1] == 0.0


def test_alibi_causal_attention_rejects_zero_head_dim() -> None:
    empty = np.zeros((2, 4, 0), dtype=np.float32)
    with pytest.raises(ValueError, match="head_dim must be positive"):
        alibi_causal_attention(empty, empty, empty)


def test_alibi_bias_matrix_anti_symmetry() -> None:
    bias = build_alibi_bias_matrix(num_heads=4, seq_len=5)
    np.testing.assert_allclose(bias, -bias.swapaxes(-1, -2))


def test_alibi_causal_attention_single_token_returns_v() -> None:
    rng = np.random.default_rng(11)
    q = rng.standard_normal((2, 1, 8))
    k = rng.standard_normal((2, 1, 8))
    v = rng.standard_normal((2, 1, 8))
    out = alibi_causal_attention(q, k, v)
    np.testing.assert_allclose(out, v, atol=1e-6)
