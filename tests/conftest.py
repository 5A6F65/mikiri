"""Build the native library and CLI from this checkout once per test session."""

from pathlib import Path
import subprocess
import sys

import pytest

from mikiri import MikiriLibrary, MikiriModelHandle
from packages import manifest, package


@pytest.fixture(scope = "session")
def build() -> Path:
    root = Path(__file__).resolve().parents[1]
    target = root / "build" / "tests"
    subprocess.run(["cmake", "-S", root, "-B", target, "-DCMAKE_BUILD_TYPE=Debug"], check = True)
    subprocess.run(["cmake", "--build", target, "--config", "Debug"], check = True)
    if sys.platform == "win32" and (target / "Debug" / "mikiri-cli.exe").is_file():
        return target / "Debug"
    return target


@pytest.fixture(scope = "session")
def lib(build: Path) -> MikiriLibrary:
    library, = build.glob("*mikiri_c.dll" if sys.platform == "win32" else "libmikiri_c.*")
    return MikiriLibrary(library)


@pytest.fixture(scope = "session")
def four_player(lib: MikiriLibrary) -> MikiriModelHandle:
    return lib.load_bytes(package(manifest(4, matrix_dtype = "fp32", outcome = False)))


@pytest.fixture(scope = "session")
def three_player(lib: MikiriLibrary) -> MikiriModelHandle:
    return lib.load_bytes(package(manifest(3, matrix_dtype = "bf16", outcome = False)))
