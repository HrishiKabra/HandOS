from __future__ import annotations

from pathlib import Path

from handos.config_io import bundled_default_config_path, ensure_user_config


def test_bundled_default_exists():
    assert bundled_default_config_path().exists()


def test_ensure_user_config_creates_from_bundled(tmp_path):
    dest = tmp_path / "handos.yaml"
    created = ensure_user_config(dest)
    assert created is True
    assert dest.exists()
    assert dest.read_text(encoding="utf-8").strip() != ""


def test_ensure_user_config_is_idempotent(tmp_path):
    dest = tmp_path / "handos.yaml"
    ensure_user_config(dest)
    dest.write_text("# user edits\nmodes: {default: []}\n", encoding="utf-8")
    created = ensure_user_config(dest)
    assert created is False
    assert "# user edits" in dest.read_text(encoding="utf-8")  # not overwritten


from click.testing import CliRunner


def test_config_command_creates_and_reports(tmp_path, monkeypatch):
    from handos import config_io
    from handos.main import main

    dest = tmp_path / "handos.yaml"
    monkeypatch.setattr(config_io, "default_config_path", lambda: dest)
    # Avoid launching a real editor in tests.
    import handos.main as main_mod
    monkeypatch.setattr(main_mod.click, "launch", lambda *a, **k: 0)

    result = CliRunner().invoke(main, ["config"])
    assert result.exit_code == 0
    assert dest.exists()
    assert str(dest) in result.output
