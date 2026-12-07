import pytest

from experiment_workbench.core.engine_manager import EngineManager


def test_finds_uv_executable_at_zip_root():
    assert EngineManager._find_uv_executable(["uv.exe", "uvx.exe"]) == "uv.exe"


def test_finds_uv_executable_inside_archive_directory():
    assert EngineManager._find_uv_executable(["uv-x86_64-pc-windows-msvc/uv.exe"]) == "uv-x86_64-pc-windows-msvc/uv.exe"


def test_finds_uv_executable_with_windows_archive_separators():
    name = "uv-x86_64-pc-windows-msvc" + chr(92) + "uv.exe"
    assert EngineManager._find_uv_executable([name]) == name


def test_does_not_accept_an_unrelated_executable():
    assert EngineManager._find_uv_executable(["uvx.exe", "some-other.exe"]) is None
