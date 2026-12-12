import pytest

from fake_upstream import FakeUpstream


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """假上游，并把缓存目录和上游地址指向测试环境。"""
    server = FakeUpstream()
    monkeypatch.setenv("MV2C_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("MV2C_GITHUB_API", server.api_url)
    monkeypatch.setenv("MV2C_GITHUB_RAW", server.raw_url)
    yield server
    server.stop()
