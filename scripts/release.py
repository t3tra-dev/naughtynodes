"""Validate version tags and the exact distributions handed to uv publish."""

import argparse
import re
import tarfile
import tomllib
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from typing import cast
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = frozenset(
    {
        "manylinux_2_28_x86_64",
        "manylinux_2_28_aarch64",
        "musllinux_1_2_x86_64",
        "musllinux_1_2_aarch64",
        "macosx_11_0_x86_64",
        "macosx_11_0_arm64",
        "win_amd64",
    }
)
FORBIDDEN_PARTS = frozenset({"build", "dist", "__pycache__", "wheels"})


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def project_version() -> str:
    return cast(str, tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"])


def python_tags() -> set[str]:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    classifiers = cast(list[str], config["project"]["classifiers"])
    tags = {
        "cp" + match[1].replace(".", "")
        for classifier in classifiers
        if (match := re.fullmatch(r"Programming Language :: Python :: (3\.\d+)", classifier))
    }
    selectors = cast(list[str], config["tool"]["cibuildwheel"]["build"])
    require({f"{tag}-*" for tag in tags} == set(selectors), "Python classifiers and cibuildwheel builds differ")
    return tags


def check_version(tag: str | None) -> None:
    version = project_version()
    if tag is not None:
        require(tag == f"v{version}", f"Tag {tag!r} must match pyproject.toml: v{version}")
    python_tags()
    print(f"Release version: {version}")


def check_metadata(data: bytes) -> None:
    metadata = BytesParser().parsebytes(data)
    for field, expected in (
        ("Name", "naughtynodes"),
        ("Version", project_version()),
        ("Requires-Python", ">=3.12"),
        ("License-Expression", "MIT"),
        ("Description-Content-Type", "text/markdown"),
    ):
        require(metadata[field] == expected, f"Unexpected {field}: {metadata[field]!r}")
    require(set(metadata.get_all("License-File", [])) == {"LICENSE", "THIRD_PARTY_NOTICES"}, "Missing license notices")


def check_member(name: str, *, wheel: bool = False) -> None:
    path = PurePosixPath(name)
    require(not path.is_absolute() and ".." not in path.parts and "\\" not in name, f"Invalid archive path: {name}")
    require(
        not any(
            (part.startswith(".") and not (wheel and part == ".dylibs")) or part in FORBIDDEN_PARTS
            for part in path.parts
        ),
        f"Private/build file: {name}",
    )
    require(path.suffix not in {".pyc", ".pyo"}, f"Python cache: {name}")


def check_sdist(path: Path) -> None:
    prefix = f"naughtynodes-{project_version()}"
    require(path.name == f"{prefix}.tar.gz", f"Unexpected sdist: {path.name}")
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names: set[str] = set()
        for member in members:
            check_member(member.name)
            require(member.isfile(), f"Unexpected sdist member type: {member.name}")
            parts = PurePosixPath(member.name).parts
            require(parts[0] == prefix, f"Unexpected sdist root: {member.name}")
            relative = PurePosixPath(*parts[1:])
            require(
                relative.suffix not in {".so", ".dylib", ".pyd", ".dll", ".a", ".lib"}, f"Binary in sdist: {relative}"
            )
            require(str(relative) not in names, f"Duplicate sdist member: {relative}")
            names.add(str(relative))
        required = {
            "pyproject.toml",
            "CMakeLists.txt",
            "PKG-INFO",
            "README.md",
            "RELEASING.md",
            "LICENSE",
            "THIRD_PARTY_NOTICES",
            "src/_naughtynodes/CMakeLists.txt",
            "src/_naughtynodes/bindings/module.cpp",
            "src/naughtynodes/py.typed",
            "tests/test_native.py",
            "examples/native_extension/pyproject.toml",
            "examples/reir_extension/pyproject.toml",
            "scripts/smoke_test.py",
            "scripts/wheel_tests.py",
        }
        require(required <= names, f"Missing source inputs: {sorted(required - names)}")
        metadata = archive.extractfile(f"{prefix}/PKG-INFO")
        require(metadata is not None, "Missing PKG-INFO")
        assert metadata is not None
        check_metadata(metadata.read())


def check_wheel(path: Path) -> tuple[str, str]:
    name, version, interpreter, abi, platforms = path.stem.split("-")
    require(name == "naughtynodes" and version == project_version(), f"Unexpected wheel: {path.name}")
    require(interpreter in python_tags() and abi == interpreter, f"Unexpected Python ABI: {path.name}")
    selected = set(platforms.split(".")) & PLATFORMS
    require(len(selected) == 1, f"Unexpected wheel platform: {path.name}")
    info = f"naughtynodes-{version}.dist-info"
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        require(len(names) == len(archive.namelist()), f"Duplicate wheel member: {path.name}")
        for entry in names:
            check_member(entry, wheel=True)
        for required in (
            "naughtynodes/py.typed",
            "naughtynodes/_native.pyi",
            f"{info}/licenses/LICENSE",
            f"{info}/licenses/THIRD_PARTY_NOTICES",
        ):
            require(required in names, f"Missing {required} in {path.name}")
        native = [
            entry for entry in names if entry.startswith("naughtynodes/_native.") and entry.endswith((".so", ".pyd"))
        ]
        require(len(native) == 1, f"Missing or duplicate native extension: {path.name}")
        require(b"class RegisterTable:" in archive.read("naughtynodes/_native.pyi"), "Incomplete generated stub")
        check_metadata(archive.read(f"{info}/METADATA"))
        require(b"Root-Is-Purelib: false" in archive.read(f"{info}/WHEEL"), "Native wheel marked as pure Python")
    return interpreter, selected.pop()


def check_dist(directory: Path, *, complete: bool) -> None:
    # uv build creates this local marker; it is not a distribution or uploaded artifact.
    paths = sorted(path for path in directory.iterdir() if path.name != ".gitignore")
    sdists = [path for path in paths if path.name.endswith(".tar.gz")]
    wheels = [path for path in paths if path.suffix == ".whl"]
    require(len(sdists) == 1, "Expected exactly one sdist")
    require(len(paths) == len(sdists) + len(wheels), "Distribution directory contains unrelated files")
    check_sdist(sdists[0])
    seen: set[tuple[str, str]] = set()
    for wheel in wheels:
        key = check_wheel(wheel)
        require(key not in seen, f"Duplicate wheel target: {key}")
        seen.add(key)
    if complete:
        expected = {(python, platform) for python in python_tags() for platform in PLATFORMS}
        require(seen == expected, f"Incomplete wheel matrix; missing: {sorted(expected - seen)}")
    print(f"Validated {len(sdists)} sdist and {len(wheels)} wheels")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    version = commands.add_parser("version", help="Check the package version against a release tag")
    version.add_argument("--tag")
    dist = commands.add_parser("check", help="Check archive contents and optionally require all release wheels")
    dist.add_argument("directory", type=Path)
    dist.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    if args.command == "version":
        check_version(cast(str | None, args.tag))
    else:
        check_dist(cast(Path, args.directory), complete=bool(args.complete))


if __name__ == "__main__":
    main()
