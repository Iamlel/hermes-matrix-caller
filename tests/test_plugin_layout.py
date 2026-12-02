"""Standalone layout, plugin root registration, license, and broker env-var guards (stdlib unittest)."""

import importlib.util
import os
import re
import sys
import tomllib
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class Ctx:
    def __init__(self):
        self.hooks, self.tools, self.commands = {}, {}, {}

    def get_config(self, key, default=None):
        return default

    def register_hook(self, name, cb):
        self.hooks[name] = cb

    def register_tool(self, *, name, **kw):
        self.tools[name] = kw

    def register_command(self, name, handler, **kw):
        self.commands[name] = handler


class LayoutAndLicenses(unittest.TestCase):
    def test_root_plugin_manifest_and_package_manifest_match(self):
        root_yaml = (ROOT / "plugin.yaml").read_text(encoding="utf-8")
        pkg_yaml = (ROOT / "matrix_caller" / "plugin.yaml").read_text(encoding="utf-8")
        self.assertEqual(root_yaml, pkg_yaml)
        self.assertIn("name: matrix-caller\n", root_yaml)
        self.assertIn("manifest_version: 2\n", root_yaml)
        self.assertIn("homepage: https://github.com/Iamlel/hermes-matrix-caller\n", root_yaml)

    def test_root_init_registers_five_hooks_and_two_tools_as_a_plugin_package(self):
        spec = importlib.util.spec_from_file_location(
            "hermes_plugin_matrix_caller_test",
            ROOT / "__init__.py",
            submodule_search_locations=[str(ROOT)],
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
            ctx = Ctx()
            mod.register(ctx)
            self.assertEqual(len(ctx.hooks), 5)
            self.assertEqual(len(ctx.tools), 2)
            self.assertEqual(sorted(ctx.tools), ["call_me_matrix", "call_status"])
        finally:
            for name in list(sys.modules):
                if name == spec.name or name.startswith(spec.name + "."):
                    sys.modules.pop(name, None)

    def test_licenses_and_notice_present(self):
        self.assertIn("MIT License", (ROOT / "LICENSE").read_text(encoding="utf-8"))
        self.assertIn("Copyright (c) 2026 Iamlel", (ROOT / "LICENSE").read_text(encoding="utf-8"))
        self.assertIn("GNU AFFERO GENERAL PUBLIC LICENSE", (ROOT / "broker" / "LICENSE").read_text(encoding="utf-8"))
        self.assertIn("Iamlel", (ROOT / "NOTICE").read_text(encoding="utf-8"))

    def test_pyproject_console_script_and_packages(self):
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(data["project"]["scripts"]["matrix-caller-controller"], "matrix_caller.service:main")
        self.assertEqual(data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"],
                         ["matrix_caller", "matrix_caller_verifier"])

    def test_broker_native_rtc_requires_env_vars(self):
        saved = {k: os.environ.pop(k, None) for k in (
            "MATRIX_CALLER_SERVER_NAME", "MATRIX_CALLER_ORIGIN", "MATRIX_CALLER_SFU_URL")}
        try:
            spec = importlib.util.spec_from_file_location("_broker_native_rtc_unset", ROOT / "broker" / "native_rtc.py")
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            with self.assertRaises(ValueError):
                spec.loader.exec_module(mod)
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v

    def test_plugin_source_has_five_hooks_and_two_tools(self):
        source = (ROOT / "matrix_caller" / "plugin.py").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"ctx\.register_hook\(", source)), 5)
        self.assertEqual(len(re.findall(r"ctx\.register_tool\(", source)), 2)

    def test_route_key_uses_gateway_session_context(self):
        from matrix_caller import plugin

        calls = []
        gateway_pkg = types.ModuleType("gateway")
        ctx_mod = types.ModuleType("gateway.session_context")

        def fake_get_session_env(key, default=""):
            calls.append((key, default))
            return "agent:main:matrix:dm:!room:example.org"

        ctx_mod.get_session_env = fake_get_session_env
        gateway_pkg.session_context = ctx_mod
        with patch.dict(sys.modules, {"gateway": gateway_pkg, "gateway.session_context": ctx_mod}):
            self.assertEqual(plugin._route_key(), "agent:main:matrix:dm:!room:example.org")
        self.assertEqual(calls, [("HERMES_SESSION_KEY", "")])

        ctx_mod.get_session_env = lambda key, default="": ""
        with patch.dict(sys.modules, {"gateway": gateway_pkg, "gateway.session_context": ctx_mod}):
            self.assertEqual(plugin._route_key(), "")

        ctx_mod.get_session_env = lambda key, default="": None
        with patch.dict(sys.modules, {"gateway": gateway_pkg, "gateway.session_context": ctx_mod}):
            self.assertEqual(plugin._route_key(), "")

        with patch.dict(sys.modules, {"gateway": None, "gateway.session_context": None}):
            self.assertEqual(plugin._route_key(), "")

    def test_push_egress_proxy_defaults_to_loopback(self):
        from infra import push_egress_proxy

        seen = []

        def fake_serve(listen, allow):
            seen.append((listen, allow))
            return None

        with patch.object(sys, "argv", ["push_egress_proxy.py", "--allow", "matrix.org:443"]), \
             patch.object(push_egress_proxy, "serve", fake_serve), \
             patch.object(push_egress_proxy.asyncio, "run", lambda coro: coro):
            self.assertEqual(push_egress_proxy.main(), 0)
        self.assertEqual(seen, [("127.0.0.1:3128", frozenset({("matrix.org", 443)}))])


if __name__ == "__main__":
    unittest.main()
