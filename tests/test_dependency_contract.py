"""Catalog review (rule 10) and README/pyproject agreement: every controller extra has a floor and an explicit
upper bound, the installed test versions satisfy them, the mautrix extra exists on the pinned package, the base
plugin footprint stays empty, and the docs describe the separate controller environment and key route that the
code implements. Offline; reads only files in this tree and installed package metadata."""

from __future__ import annotations

import importlib.metadata as metadata
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
EXTRAS = PROJECT["optional-dependencies"]
README = (ROOT / "README.md").read_text(encoding="utf-8")
PACKAGING = (ROOT / "docs" / "PACKAGING.md").read_text(encoding="utf-8")
#: Versions installed in the reviewed test runtime.
TESTED = {"httpx": "0.28.1", "livekit": "1.1.14", "aiohttp": "3.14.5", "aiosqlite": "0.22.1", "mautrix": "0.21.1",
          "websockets": "15.0.1", "vosk": "0.3.45"}


def requirements():
    packaging = pytest.importorskip("packaging.requirements")
    return [packaging.Requirement(spec) for specs in EXTRAS.values() for spec in specs]


def test_base_plugin_footprint_is_unchanged():
    assert PROJECT["dependencies"] == []
    assert set(EXTRAS) == {"rtc", "native", "elevenlabs", "vosk"}


def test_every_extra_dependency_has_a_floor_and_an_upper_bound_that_admit_the_tested_version():
    seen = set()
    for req in requirements():
        operators = {spec.operator for spec in req.specifier}
        assert ">=" in operators and "<" in operators, f"{req} needs a floor and an explicit upper bound"
        assert req.specifier.contains(TESTED[req.name], prereleases=False), f"{req} excludes tested {TESTED[req.name]}"
        seen.add(req.name)
    assert seen == set(TESTED)


def test_a_package_has_the_same_range_in_every_extra():
    ranges = {}
    for req in requirements():
        ranges.setdefault(req.name, set()).add((str(req.specifier), tuple(sorted(req.extras))))
    assert all(len(found) == 1 for found in ranges.values()), ranges


def test_mautrix_extra_is_the_encryption_extra_the_pinned_package_provides():
    (mautrix,) = [req for req in requirements() if req.name == "mautrix"]
    assert mautrix.extras == {"encryption"}
    try:
        provided = metadata.metadata("mautrix").get_all("Provides-Extra") or []
    except metadata.PackageNotFoundError:
        pytest.skip("mautrix is not installed in this environment")
    assert "encryption" in provided and "e2be" not in provided


@pytest.mark.parametrize("name", sorted(TESTED))
def test_installed_test_versions_satisfy_the_declared_ranges(name):
    try:
        installed = metadata.version(name)
    except metadata.PackageNotFoundError:
        pytest.skip(f"{name} is not installed in this environment")
    for req in requirements():
        if req.name == name:
            assert req.specifier.contains(installed, prereleases=True), (req, installed)


def test_packaging_doc_lists_each_declared_range_and_its_tested_version():
    for req in requirements():
        spec = ",".join(sorted(str(s) for s in req.specifier))
        row = next((line for line in PACKAGING.splitlines() if line.startswith(f"| `{req.name}")), "")
        assert row, f"docs/PACKAGING.md has no row for {req.name}"
        assert all(str(s) in row for s in req.specifier), (req.name, spec, row)
        assert TESTED[req.name] in row
    assert "mautrix[e2be]" not in PACKAGING and "mautrix[e2be]" not in README


def test_readme_install_commands_name_only_declared_extras_and_use_a_separate_venv():
    installs = re.findall(r'pip install "?[^"\n]*\[([a-z,]+)\]', README)
    assert installs, "README has no extras install command"
    for group in installs:
        assert set(group.split(",")) <= set(EXTRAS), group
    assert "venv" in README and "same Python environment as Hermes" not in README


def test_docs_describe_the_key_route_and_never_reading_the_hermes_env():
    for doc in (README, PACKAGING):
        assert "ELEVENLABS_API_KEY" in doc and "get_secret" in doc
        # Both old key file spellings are named only to say they are no longer read; no file is a key source.
        assert "speech/elevenlabs-key" in doc and "speech/elevenlabs.key" in doc and "no longer read" in doc
        for stale in ("legacy_file", "legacy fallback", "migration only", "read only for migration", "mode `0600`, owned"):
            assert stale not in doc, stale
        assert "shell history" in doc and "standalone" in doc
        assert "python-dotenv" not in doc
        for setting in ("MATRIX_DEVICE_ID", "MATRIX_ALLOWED_ROOMS", "MATRIX_CALL_MEDIA_ROOMS", "MATRIX_ALLOWED_USERS",
                        "MATRIX_E2EE_MODE"):
            assert setting in doc, setting
    example = (ROOT / "examples" / "config.example.yaml").read_text(encoding="utf-8")
    assert "elevenlabs.key" not in example and "ELEVENLABS_API_KEY" in example
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "python-dotenv" not in contributing
