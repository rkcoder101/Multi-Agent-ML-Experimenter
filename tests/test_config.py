from pathlib import Path

import pytest

from experimentlab.config import (
    AppConfig,
    ConfigError,
    is_loopback_host,
    load_config,
    validate_config,
)

REPO = Path(__file__).resolve().parents[1]


def test_defaults_are_valid_and_match_plan():
    cfg = AppConfig()
    assert cfg.mode == "scripted"
    assert cfg.budget.candidate_trials == 6
    assert cfg.budget.cv_folds == 3
    assert cfg.budget.decision_calls == 24
    assert cfg.budget.repairs_per_decision == 1


def test_shipped_example_config_is_valid():
    cfg = load_config(REPO / "configs" / "default.toml")
    assert cfg == AppConfig()


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        ({"budget": {"cv_fold": 3}}, "budget.cv_fold"),  # typo must not be ignored
        ({"budget": {"cv_folds": 1}}, "budget.cv_folds"),
        ({"budget": {"candidate_trials": 0}}, "budget.candidate_trials"),
        ({"budget": {"repairs_per_decision": 5}}, "budget.repairs_per_decision"),
        ({"mode": "cloud"}, "mode"),
        ({"mode": "local"}, "requires ollama.model"),  # no silent model choice
        ({"ollama": {"base_url": "http://ollama.com:11434"}}, "not loopback"),
        ({"ollama": {"base_url": "http://0.0.0.0:11434"}}, "not loopback"),
        ({"ollama": {"base_url": "http://192.168.1.5:11434"}}, "not loopback"),
        ({"ollama": {"base_url": "https://127.0.0.1:11434"}}, "http://"),
        ({"ollama": {"base_url": "http://user:pw@127.0.0.1:11434"}}, "credentials"),
        ({"ollama": {"base_url": "http://127.0.0.1:11434/api"}}, "path"),
        ({"ollama": {"model": "gpt-oss:120b-cloud"}}, "cloud model tag"),
        ({"ollama": {"temperature": 1.5}}, "ollama.temperature"),
    ],
)
def test_invalid_configs_are_rejected_with_location(raw, fragment):
    with pytest.raises(ConfigError) as info:
        validate_config(raw)
    assert fragment in str(info.value)


def test_local_mode_with_explicit_model_is_valid():
    cfg = validate_config({"mode": "local", "ollama": {"model": "qwen3:4b"}})
    assert cfg.ollama.model == "qwen3:4b"


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.5.5.5", True),
        ("::1", True),
        ("localhost", True),
        ("0.0.0.0", False),
        ("10.0.0.1", False),
        ("example.com", False),
        (None, False),
    ],
)
def test_is_loopback_host(host, expected):
    assert is_loopback_host(host) is expected


def test_missing_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("mode = scripted\n")  # unquoted string: invalid TOML
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(bad)
