"""load_ppm must read any legal header layout and reject bad files."""
import pytest

from doc_forgery.image import load_ppm

PIXELS = [0, 0, 0, 255, 255, 255, 51, 51, 51, 102, 102, 102]
EXPECTED = [[0.0, 1.0], [0.2, 0.4]]


def _write(tmp_path, data):
    path = tmp_path / "x.ppm"
    path.write_bytes(data)
    return str(path)


@pytest.mark.parametrize("header", [
    b"P6\n2 2\n255\n",
    b"P6\n2 2 255\n",
    b"P6 2 2 255\n",
    b"P6\n# scanner export\n2\n2\n255\n",
])
def test_binary_header_layouts(tmp_path, header):
    assert load_ppm(_write(tmp_path, header + bytes(PIXELS))).pixels == EXPECTED


def test_ascii_single_line_header(tmp_path):
    body = " ".join(map(str, PIXELS)).encode()
    assert load_ppm(_write(tmp_path, b"P3 2 2 255 " + body)).pixels == EXPECTED


@pytest.mark.parametrize("data", [
    b"P3\n2 2\n255\n0 0 0\n",
    b"P6\n2 2\n255\n" + bytes(6),
    b"P6\n2 2\n65535\n" + bytes(24),
    b"P6\n2 2\n0\n" + bytes(12),
    b"P6\n2\n",
])
def test_bad_files_raise_value_error(tmp_path, data):
    with pytest.raises(ValueError):
        load_ppm(_write(tmp_path, data))
