from sdc import __version__
from sdc.__main__ import main
from sdc.paths import DATA_DIR_ENV, data_dir, ensure_dir, runs_dir


def test_data_dir_override(tmp_path, monkeypatch):
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path))
    assert data_dir() == tmp_path.resolve()
    assert runs_dir() == tmp_path.resolve() / "runs"


def test_data_dir_default_is_not_cwd(monkeypatch):
    monkeypatch.delenv(DATA_DIR_ENV, raising=False)
    assert data_dir().is_absolute()
    assert data_dir().name.lower() == "sdc"


def test_ensure_dir(tmp_path):
    path = ensure_dir(tmp_path / "a" / "b")
    assert path.is_dir()


def test_cli_info(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path))
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert __version__ in out
    assert str(tmp_path.resolve()) in out
