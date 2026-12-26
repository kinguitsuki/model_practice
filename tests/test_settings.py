"""設定値(環境変数・.env)の範囲チェックのテスト。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

pytest.importorskip("pydantic_settings")

from config.settings import Settings

NAMES = ("top_k", "max_iterations", "memory_window")


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("bad", ["0", "-1", "2.5", "abc"])
def test_invalid_env_value_is_rejected(monkeypatch, name, bad):
    monkeypatch.setenv(name.upper(), bad)
    with pytest.raises(ValueError, match=name):  # pydantic の ValidationError は ValueError の一種
        Settings(_env_file=None)


@pytest.mark.parametrize("name", NAMES)
def test_smallest_valid_value_is_accepted(monkeypatch, name):
    monkeypatch.setenv(name.upper(), "1")
    assert getattr(Settings(_env_file=None), name) == 1
