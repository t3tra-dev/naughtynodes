"""Release gates must reject incomplete or contaminated uploads."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import release


class ReleaseTests(unittest.TestCase):
    def test_version_tag_must_match_package_metadata(self) -> None:
        release.check_version(f"v{release.project_version()}")
        with self.assertRaisesRegex(ValueError, "must match"):
            release.check_version("v999.0.0")

    def test_private_files_and_path_traversal_are_rejected(self) -> None:
        for name in ("../secret", "/tmp/secret", "src/.env", "src/__pycache__/a.pyc", "examples/build/native.so"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                release.check_member(name)
        release.check_member("naughtynodes/.dylibs/libdependency.dylib", wheel=True)
        with self.assertRaises(ValueError):
            release.check_member("src/.dylibs/libdependency.dylib")

    def test_missing_wheels_and_unrelated_files_stop_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(release, "check_sdist"):
            output = Path(directory)
            (output / f"naughtynodes-{release.project_version()}.tar.gz").touch()
            (output / ".gitignore").write_text("*", encoding="utf-8")
            release.check_dist(output, complete=False)
            with self.assertRaisesRegex(ValueError, "Incomplete wheel matrix"):
                release.check_dist(output, complete=True)
            (output / "notes.txt").touch()
            with self.assertRaisesRegex(ValueError, "unrelated files"):
                release.check_dist(output, complete=False)

    def test_complete_matrix_is_required_without_duplicate_targets(self) -> None:
        targets = [
            (python, platform) for python in sorted(release.python_tags()) for platform in sorted(release.PLATFORMS)
        ]
        with tempfile.TemporaryDirectory() as directory, patch.object(release, "check_sdist"):
            output = Path(directory)
            (output / f"naughtynodes-{release.project_version()}.tar.gz").touch()
            wheels: list[Path] = []
            for python, platform in targets:
                wheel = output / f"naughtynodes-{release.project_version()}-{python}-{python}-{platform}.whl"
                wheel.touch()
                wheels.append(wheel)
            with patch.object(release, "check_wheel", side_effect=targets):
                release.check_dist(output, complete=True)
            with patch.object(release, "check_wheel", return_value=targets[0]):
                with self.assertRaisesRegex(ValueError, "Duplicate wheel target"):
                    release.check_dist(output, complete=True)
            wheels[-1].unlink()
            with patch.object(release, "check_wheel", side_effect=targets[:-1]):
                with self.assertRaisesRegex(ValueError, "Incomplete wheel matrix"):
                    release.check_dist(output, complete=True)


if __name__ == "__main__":
    unittest.main()
