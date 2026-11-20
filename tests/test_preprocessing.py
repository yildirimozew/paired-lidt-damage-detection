import numpy as np

from lidt_detection.preprocessing import preprocess_pair


def test_channel_identity_and_padding():
    before = np.zeros((100, 120), dtype=np.uint8)
    after = before.copy()
    after[40:50, 60:70] = 32
    result = preprocess_pair(before, after)
    channels = result.tensor.numpy()
    assert channels.shape == (3, 224, 224)
    assert result.padded
    assert result.adaptive_scale >= 16


def test_mismatched_pair_is_rejected():
    before = np.zeros((100, 120), dtype=np.uint8)
    after = np.zeros((101, 120), dtype=np.uint8)
    try:
        preprocess_pair(before, after)
    except ValueError as error:
        assert "dimensions differ" in str(error)
    else:
        raise AssertionError("Mismatched pair was accepted")

