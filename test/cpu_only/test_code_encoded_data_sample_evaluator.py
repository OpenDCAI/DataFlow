import pytest

from dataflow.operators.code import CodeEncodedDataSampleEvaluator


pytestmark = pytest.mark.cpu

BYTES = [f"{value:02x}" for value in range(0, 256, 8)]


@pytest.mark.parametrize(
    "text",
    [
        ",".join(f"0x{byte}" for byte in BYTES),
        ", ".join(f"0x{byte}" for byte in BYTES),
        ",\n    ".join(f"0x{byte}" for byte in BYTES),
        " , ".join(f"0x{byte}" for byte in BYTES),
        " ".join(BYTES),
        "".join(f"\\x{byte}" for byte in BYTES),
    ],
    ids=["comma", "comma-space", "comma-newline", "space-comma-space", "hexdump", "escapes"],
)
def test_hex_bytes_are_detected(text):
    scores = CodeEncodedDataSampleEvaluator()._score_func(text)

    assert scores["CodeEncodedDataHexRatio"] > 0.9
    assert scores["CodeEncodedDataScore"] == 0.0


@pytest.mark.parametrize("byte, separator", [("0x12", ", "), ("0X12", ", "), (r"\x12", ""), ("af", " ")])
def test_eight_unambiguous_hex_bytes_are_enough(byte, separator):
    scores = CodeEncodedDataSampleEvaluator()._score_func(separator.join([byte] * 8))

    assert scores["CodeEncodedDataHexRatio"] == 1.0


@pytest.mark.parametrize(
    "text",
    [
        "0x12, 0x34, 0x56",
        "ages = [18, 19, 20, 21, 22, 23, 24, 25]",
        "10,11,12,13,14,15,16,17",
        "10 11 12 13 14 15 16 17",
        "colors = [100, 200, 300, 400, 500, 600, 700, 800, 900]",
        "def add(a, b):\n    return a + b\n",
    ],
)
def test_ordinary_code_is_kept(text):
    scores = CodeEncodedDataSampleEvaluator()._score_func(text)

    assert scores["CodeEncodedDataHexRatio"] == 0.0
    assert scores["CodeEncodedDataScore"] == 1.0
