"""Public archive downloads do not require GitHub CLI or credentials."""
import importlib.util
import io
from pathlib import Path

import pytest


def downloader():
    path = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
    spec = importlib.util.spec_from_file_location("download_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_public_download(monkeypatch, tmp_path):
    module = downloader()
    requests = []

    def response(request, timeout):
        requests.append(request)
        return io.BytesIO(b"archive bytes")

    monkeypatch.setattr(module.urllib.request, "urlopen", response)
    target = tmp_path / "data.zip"
    module.download_archive("https://example.com/data.zip", target)
    assert target.read_bytes() == b"archive bytes"
    assert not target.with_suffix(".zip.part").exists()
    assert not requests[0].has_header("Authorization")


def test_failed_download_preserves_existing_file(monkeypatch, tmp_path):
    module = downloader()

    class BrokenResponse(io.BytesIO):
        def read(self, size=-1):
            raise OSError("Connection interrupted")

    monkeypatch.setattr(module.urllib.request, "urlopen", lambda *a, **k: BrokenResponse())
    target = tmp_path / "data.zip"
    target.write_bytes(b"existing archive")
    with pytest.raises(OSError, match="Connection interrupted"):
        module.download_archive("https://example.com/data.zip", target)
    assert target.read_bytes() == b"existing archive"
    assert not target.with_suffix(".zip.part").exists()
