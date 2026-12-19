"""Build the native library and CLI from this checkout once per test session."""

from pathlib import Path
import subprocess

import pytest

from mikiri import MikiriLibrary, MikiriModelHandle
from packages import manifest, package


@pytest.fixture(scope = "session")
def build() -> Path:
    root = Path(__file__).resolve().parents[1]
    target = root / "build" / "tests"
    subprocess.run(["cmake", "-S", root, "-B", target, "-DCMAKE_BUILD_TYPE=Debug"], check = True)
    subprocess.run(["cmake", "--build", target], check = True)
    return target


@pytest.fixture(scope = "session")
def lib(build: Path) -> MikiriLibrary:
    library, = build.glob("libmikiri_c.*")
    return MikiriLibrary(library)


@pytest.fixture(scope = "session")
def four_player(lib: MikiriLibrary) -> MikiriModelHandle:
    return lib.load_bytes(package(manifest(4, matrix_dtype = "fp32", outcome = False)))


@pytest.fixture(scope = "session")
def three_player(lib: MikiriLibrary) -> MikiriModelHandle:
    return lib.load_bytes(package(manifest(3, matrix_dtype = "bf16", outcome = False)))
