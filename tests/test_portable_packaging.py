"""Portability guards: no lab state in portable files, core/verifier/lab import boundaries, the strict
`rtc` profile parser, and secret-free manifests. Source-only: nothing here touches a network or service."""

import ast
import re
import sys
import tomllib
from pathlib import Path

import pytest

from matrix_caller.native_rtc import PROFILE_KEYS, NativeRoom, RtcProfile, RtcProfileError

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "matrix_caller"
VERIFIER = ROOT / "matrix_caller_verifier"
EXAMPLE = ROOT / "examples" / "config.example.yaml"
MANIFEST = CORE / "plugin.yaml"

# Lab-only filenames that must never exist in or be imported by the open-source package.
DISALLOWED_FILES = ("__main__.py", "lab_profile.py", "lab_secrets.py", "speech/lab_tts.py")
DISALLOWED_MODULES = frozenset({
    "matrix_caller.__main__",
    "matrix_caller.lab_profile",
    "matrix_caller.lab_secrets",
    "matrix_caller.speech.lab_tts",
})
# Core may reach the optional package only through this lazy loader seam (docs/PORTABLE-SPLIT.md).
VERIFIER_SEAM = "matrix_caller.verifier"
# What the verifier package may import from core (docs/PORTABLE-SPLIT.md).
VERIFIER_MAY_IMPORT = frozenset({"matrix_caller.verifier", "matrix_caller.speech.base", "matrix_caller.transport.base"})

LAB_PATTERNS = {
    "tailnet hostname": re.compile(r"tail[0-9a-f]+\.ts\.net|\.ts\.net\b", re.IGNORECASE),
    "tailnet/CGNAT IPv4": re.compile(r"\b100\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
    "home path": re.compile(r"/home/|~/\.hermes|/Users/"),
    "lab checkout state": re.compile(r"\bruntime/(isolated|rtc-native|speech|owner-trial)\b|\bsecrets/[a-z]"),
}


def _relative(path):
    return path.relative_to(CORE).as_posix()


def _module_name(path):
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _shipped_files(tree, lab_files=()):
    # Every shipped file regardless of suffix (data files and clips are scanned too; undecodable bytes are
    # matched as latin-1 so binary content cannot hide a hostname).
    return [path for path in sorted(tree.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
            and path.relative_to(tree).as_posix() not in lab_files]


def portable_files():
    """Everything the wheel ships: core minus the lab list, plus the optional verifier package."""
    files = _shipped_files(CORE)
    if VERIFIER.is_dir():
        files += _shipped_files(VERIFIER)
    return files


def core_modules():
    return [path for path in _shipped_files(CORE) if path.suffix == ".py"]


def imports_of(path):
    """Yield (absolute module name, inside_function) for every static import and literal import_module call."""
    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def in_function(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, in_function(node)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[:len(base) - (node.level - 1)]
                target = ".".join(base + ([node.module] if node.module else []))
            else:
                target = node.module or ""
            yield target, in_function(node)
            for alias in node.names:
                yield f"{target}.{alias.name}", in_function(node)
        elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str)
              and ((isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
                   or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__")))):
            name = node.args[0].value
            if name.startswith("."):  # import_module(".x", __package__) or with a literal package
                level = len(name) - len(name.lstrip("."))
                anchor = package
                if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    anchor = node.args[1].value
                base = anchor.split(".")
                base = base[:len(base) - (level - 1)]
                name = ".".join(base + ([name.lstrip(".")] if name.lstrip(".") else []))
            yield name, in_function(node)


def _is_or_under(name, root):
    return name == root or name.startswith(root + ".")


# --------------------------------------------------------------------------- #
# (a) no lab hostnames, IPs, owner ids or home paths in portable files
# --------------------------------------------------------------------------- #
def test_portable_file_set_is_nonempty_and_excludes_the_lab_list():
    names = {_relative(path) for path in _shipped_files(CORE)}
    assert {"native_rtc.py", "plugin.yaml", "transport/rtc_native.py"} <= names
    assert (ROOT / "plugin.yaml").is_file() and (ROOT / "__init__.py").is_file()
    for removed in DISALLOWED_FILES:
        assert not (CORE / removed).exists(), f"lab-only file must not ship: {removed}"


@pytest.mark.parametrize("path", [*portable_files(), EXAMPLE, ROOT / "docs" / "PACKAGING.md"],
                         ids=lambda path: path.relative_to(ROOT).as_posix())
def test_portable_files_contain_no_lab_state(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    found = [label for label, pattern in LAB_PATTERNS.items() if pattern.search(text)]
    assert not found, f"{path.relative_to(ROOT)} contains {found}"


def test_lab_patterns_detect_synthetic_leaks():
    assert LAB_PATTERNS["tailnet hostname"].search("https://host.tail1234ab.ts.net:8448")
    assert LAB_PATTERNS["tailnet/CGNAT IPv4"].search("100.64.0.9")
    assert LAB_PATTERNS["home path"].search("/home/alice/project")


# --------------------------------------------------------------------------- #
# (b) import boundaries
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("path", core_modules(), ids=_relative)
def test_core_never_imports_lab_modules(path):
    bad = sorted({name for name, _ in imports_of(path) if any(_is_or_under(name, lab) for lab in DISALLOWED_MODULES)})
    assert not bad, f"{_relative(path)} imports lab modules {bad}"


@pytest.mark.parametrize("path", core_modules(), ids=_relative)
def test_core_never_imports_the_verifier_package(path):
    module = _module_name(path)
    for name, lazy in imports_of(path):
        if _is_or_under(name, "matrix_caller_verifier"):
            assert module == VERIFIER_SEAM and lazy, (
                f"{_relative(path)} imports {name}; only a function-local import in {VERIFIER_SEAM} may load it")


def test_native_rtc_stays_stdlib_only_for_standalone_loading():
    # Synapse and the status observer load native_rtc.py as a lone top-level module.
    path = CORE / "native_rtc.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module.split(".")[0] in sys.stdlib_module_names
        elif isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] in sys.stdlib_module_names for alias in node.names)


def test_verifier_package_imports_only_the_published_core_surface():
    if not VERIFIER.is_dir():
        pytest.skip("matrix_caller_verifier is not present in this checkout yet")
    for path in sorted(VERIFIER.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        for name, _ in imports_of(path):
            if _is_or_under(name, "matrix_caller"):
                assert any(_is_or_under(name, allowed) for allowed in VERIFIER_MAY_IMPORT), (
                    f"{path.relative_to(ROOT)} imports {name}")


def test_pyproject_ships_core_and_verifier_and_excludes_broker():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    targets = project["tool"]["hatch"]["build"]["targets"]
    assert targets["wheel"]["packages"] == ["matrix_caller", "matrix_caller_verifier"]
    assert "broker" not in targets["wheel"]["packages"]
    assert project["project"]["license"] == "MIT"
    assert set(project["project"]["optional-dependencies"]) == {"rtc", "native", "elevenlabs", "vosk"}


# --------------------------------------------------------------------------- #
# (c) RtcProfile parser
# --------------------------------------------------------------------------- #
GOOD = {"server_name": "example.org", "origin": "https://matrix.example.org:8448",
        "sfu_url": "wss://matrix.example.org:8448/livekit/sfu", "assignment_file": "rtc-native/room.json"}


def test_profile_accepts_a_valid_mapping_and_is_immutable(tmp_path):
    profile = RtcProfile.from_mapping(GOOD)
    assert (profile.server_name, profile.origin, profile.sfu_url, profile.assignment_file) == tuple(
        GOOD[key] for key in ("server_name", "origin", "sfu_url", "assignment_file"))
    assert set(GOOD) == PROFILE_KEYS
    assert profile.assignment_path(tmp_path) == tmp_path / "rtc-native" / "room.json"
    assert profile.assignment_path(tmp_path).resolve().is_relative_to(tmp_path.resolve())
    with pytest.raises(AttributeError):
        profile.origin = "https://elsewhere.example.org"
    assert RtcProfile.from_mapping({**GOOD, "origin": "https://matrix.example.org",
                                    "sfu_url": "wss://matrix.example.org/livekit/sfu"}).origin == "https://matrix.example.org"


@pytest.mark.parametrize("raw", [None, [], "example.org", {}, {key: GOOD[key] for key in list(GOOD)[:3]},
                                 {**GOOD, "extra": "x"}, {**GOOD, "origin": None}, {**GOOD, "server_name": 1},
                                 {**GOOD, "assignment_file": b"rtc-native/room.json"}],
                         ids=["none", "list", "str", "empty", "missing", "unknown", "null-value", "int", "bytes"])
def test_profile_rejects_wrong_shape(raw):
    with pytest.raises(RtcProfileError):
        RtcProfile.from_mapping(raw)


BAD_VALUES = [
    ("server_name", ""), ("server_name", "localhost"), ("server_name", "Example.org"),
    ("server_name", "example.org:8448"), ("server_name", "100.64.0.1"), ("server_name", "exa_mple.org"),
    ("server_name", "-bad.example.org"), ("server_name", "a..example.org"), ("server_name", "example.org."),
    ("server_name", "@bot:example.org"), ("server_name", "example.org\n"),
    ("origin", "http://matrix.example.org:8448"), ("origin", "https://matrix.example.org:8448/"),
    ("origin", "https://matrix.example.org:8448/_matrix"), ("origin", "https://user@matrix.example.org:8448"),
    ("origin", "https://user:pw@matrix.example.org:8448"), ("origin", "https://matrix.example.org:8448?x=1"),
    ("origin", "https://matrix.example.org:8448#frag"), ("origin", "https://matrix.example.org:8448?"),
    ("origin", "https://MATRIX.example.org:8448"), ("origin", "https://matrix.example.org:0"),
    ("origin", "https://matrix.example.org:99999"), ("origin", "https://matrix.example.org:"),
    ("origin", "https://[::1]:8448"), ("origin", "https://100.64.0.1:8448"), ("origin", " https://matrix.example.org"),
    # IPv4 literals in non-dotted-decimal spellings (WHATWG "ends in a number"; glibc parses these as addresses).
    ("server_name", "127.0.0.0x1"), ("server_name", "10.0.0.1"), ("server_name", "example.0x"),
    ("origin", "https://1.2.3.0x4:8448"), ("origin", "https://0x7f000001.0x1:8448"),
    ("origin", "matrix.example.org:8448"), ("origin", "https://matrix.exämple.org:8448"),
    ("sfu_url", "ws://matrix.example.org:8448/livekit/sfu"), ("sfu_url", "https://matrix.example.org:8448/livekit/sfu"),
    ("sfu_url", "wss://sfu.example.org:8448/livekit/sfu"), ("sfu_url", "wss://matrix.example.org/livekit/sfu"),
    ("sfu_url", "wss://matrix.example.org:8448/livekit/sfu/"), ("sfu_url", "wss://matrix.example.org:8448/other"),
    ("sfu_url", "wss://matrix.example.org:8448/livekit/sfu?room=x"), ("sfu_url", "wss://u@matrix.example.org:8448/livekit/sfu"),
    ("assignment_file", ""), ("assignment_file", "/etc/room.json"), ("assignment_file", "../room.json"),
    ("assignment_file", "rtc-native/../../room.json"), ("assignment_file", "rtc-native//room.json"),
    ("assignment_file", "rtc-native/./room.json"), ("assignment_file", "rtc-native\\room.json"),
    ("assignment_file", "~/room.json"), ("assignment_file", "rtc-native/room.json/"), ("assignment_file", ".."),
    ("assignment_file", "C:/room.json"), ("assignment_file", "rtc native/room.json"),
]


@pytest.mark.parametrize(("key", "value"), BAD_VALUES, ids=[f"{k}={v!r}" for k, v in BAD_VALUES])
def test_profile_rejects_bad_values_without_echoing_them(key, value):
    with pytest.raises(RtcProfileError) as caught:
        RtcProfile.from_mapping({**GOOD, key: value})
    if len(value) > 3:
        assert value not in str(caught.value)
    with pytest.raises(RtcProfileError):
        RtcProfile(**{**GOOD, key: value})


def test_native_room_requires_a_profile_and_uses_its_server(tmp_path):
    file = tmp_path / "room.json"
    file.write_text('{"version": 1, "room_id": "!r", "devices": {"@a:example.org": "A", "@b:example.org": "B"}}')
    profile = RtcProfile.from_mapping(GOOD)
    assert NativeRoom.read(file, profile).focus()["livekit_service_url"] == GOOD["origin"]
    with pytest.raises(TypeError):
        NativeRoom.read(file)  # no default profile
    with pytest.raises(ValueError):
        NativeRoom.read(file, RtcProfile.from_mapping({**GOOD, "server_name": "example.net"}))


def _load_yaml(path):
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_example_config_rtc_section_parses():
    settings = _load_yaml(EXAMPLE)["plugins"]["entries"]["matrix-caller"]["settings"]
    profile = RtcProfile.from_mapping(settings["rtc"])
    assert profile.server_name == "example.org"
    assert all(user.endswith(":" + profile.server_name)
               for user in (peer["matrix_user_id"] for peer in settings["recipients"].values()))
    assert settings["auth"]["verifier"] in ("none", "mental_math") and "rule" not in settings["auth"]


# --------------------------------------------------------------------------- #
# (d) no secret-looking values in the manifest or example config
# --------------------------------------------------------------------------- #
SECRET_TEXT = {
    "Synapse access token": re.compile(r"\bsyt_[A-Za-z0-9_]+"),
    "API key prefix": re.compile(r"\b(sk|pk|rk)[-_][A-Za-z0-9_-]{12,}|\bxi-api-key\b", re.IGNORECASE),
    "JWT": re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    "PEM block": re.compile(r"-----BEGIN [A-Z ]+-----"),
    "long hex": re.compile(r"\b[0-9a-fA-F]{32,}\b"),
    "long base64": re.compile(r"[A-Za-z0-9+/_-]{40,}={0,2}"),
    "inline credential": re.compile(r"(password|passwd|token|secret|api_key|apikey)\s*[:=]\s*['\"]?[^\s'\"#{}]+",
                                    re.IGNORECASE),
    "challenge rule": re.compile(r"^\s*rule\s*:", re.IGNORECASE | re.MULTILINE),
}
SENSITIVE_KEY = re.compile(r"token|password|passwd|secret|api_?key|credential|private|^rule$", re.IGNORECASE)
ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]*")


def _walk(node, path=()):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _walk(value, (*path, str(key)))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _walk(value, (*path, str(index)))
    else:
        yield path, node


@pytest.mark.parametrize("path", [MANIFEST, EXAMPLE], ids=lambda path: path.name)
def test_manifests_contain_no_secret_looking_text(path):
    text = path.read_text(encoding="utf-8")
    found = [label for label, pattern in SECRET_TEXT.items() if pattern.search(text)]
    assert not found, f"{path.name} contains {found}"


@pytest.mark.parametrize("path", [MANIFEST, EXAMPLE], ids=lambda path: path.name)
def test_manifest_values_under_sensitive_keys_are_env_names_only(path):
    for keys, value in _walk(_load_yaml(path)):
        sensitive = [key for key in keys if SENSITIVE_KEY.search(key)]
        if sensitive and value not in (None, "", {}):
            assert keys[-1].endswith("_env") and isinstance(value, str) and ENV_NAME.fullmatch(value), (
                f"{path.name}: {'.'.join(keys)} holds a value, not an env variable name")


def test_secret_scanner_flags_obvious_leaks():
    for leak in ("token: syt_abcdefghijklmnop", "api_key: sk-0123456789abcdefABCD", "rule: a * 3 + 7",
                 "secret = " + "ab" * 20):
        assert any(pattern.search(leak) for pattern in SECRET_TEXT.values()), leak
