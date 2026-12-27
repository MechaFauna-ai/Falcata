"""model_to_binary must reject a compress_level outside 0-9 with a clear message.

10 or 100 failed deep in zlib as "FALB: zlib compression failed (-2)", and a
negative level was silently treated as 0 (uncompressed).
"""

import struct
import zlib

import numpy as np
import pytest

import falcata as flc


@pytest.fixture(scope="module")
def booster():
    x = np.random.default_rng(0).standard_normal((200, 3))
    return flc.train({"verbose": -1, "num_threads": 1}, flc.Dataset(x, label=x[:, 0]), num_boost_round=2)


@pytest.mark.parametrize("level", [-1, 10, 100])
def test_out_of_range_compress_level_is_rejected(booster, level):
    with pytest.raises(flc.basic.FalcataError, match=r"compress_level must be in \[0, 9\]"):
        booster.model_to_binary(compress_level=level)


@pytest.mark.parametrize("level", [0, 1, 6, 9])
def test_valid_compress_levels_round_trip(booster, level):
    x = np.random.default_rng(1).standard_normal((20, 3))
    restored = flc.Booster(model_bin=booster.model_to_binary(compress_level=level))
    np.testing.assert_array_equal(restored.predict(x), booster.predict(x))


@pytest.mark.parametrize("level", list(range(1, 10)))
def test_falb_zlib_sections_decompress_with_stdlib_zlib(level):
    """Every compressed FALB section must be decodable by standard zlib across levels 1..9."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal((1500, 8))
    y = x @ rng.standard_normal(8) + 0.1 * rng.standard_normal(1500)
    bst = flc.train(
        {"objective": "regression", "num_leaves": 31, "verbose": -1, "num_threads": 1, "seed": 42},
        flc.Dataset(x, label=y),
        num_boost_round=20,
    )
    blob = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=level)
    assert blob[:4] == b"FALB"
    num_sections = struct.unpack_from("<I", blob, 24)[0]
    zlib_sections = 0
    for i in range(num_sections):
        off = 32 + i * 40
        _sid, _dtype, codec, _shuffle, sec_off, stored_len, raw_len = struct.unpack_from("<IIIIQQQ", blob, off)
        if codec == 2:  # FALB::kCodecZlib
            zlib_sections += 1
            raw = zlib.decompress(blob[sec_off : sec_off + stored_len])
            assert len(raw) == raw_len
    assert zlib_sections > 0
    np.testing.assert_array_equal(flc.Booster(model_bin=blob).predict(x), bst.predict(x))
