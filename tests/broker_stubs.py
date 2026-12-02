"""Stand-ins for Synapse and Twisted (neither is installed here) and a real-Ed25519 ``signedjson``.

Only the surface ``broker/native_broker.py`` touches is provided. The signature code is real: Ed25519 over
canonical JSON through ``cryptography``, the same maths ``signedjson`` performs, so a forged or foreign signature
fails exactly as it would in Synapse."""

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from unpaddedbase64 import decode_base64, encode_base64

BROKER = Path(__file__).resolve().parents[1] / "broker"


def _module(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


class SynapseError(Exception):
    def __init__(self, code, msg="", errcode=None):
        super().__init__(msg)
        self.code, self.msg, self.errcode = code, msg, errcode


class HttpResponseException(Exception):
    def __init__(self, code=500, *args):
        super().__init__(code)
        self.code = code


class Codes:
    FORBIDDEN, BAD_JSON, LIMIT_EXCEEDED = "M_FORBIDDEN", "M_BAD_JSON", "M_LIMIT_EXCEEDED"


class SignatureVerifyException(Exception):
    pass


class SigningKey:
    def __init__(self, version, private):
        self.alg, self.version, self.private = "ed25519", version, private


class VerifyKey:
    def __init__(self, alg, version, raw):
        self.alg, self.version, self.raw = alg, version, raw

    def __bytes__(self):
        return self.raw


def _canonical(obj):
    stripped = {k: v for k, v in obj.items() if k not in ("signatures", "unsigned")}
    return json.dumps(stripped, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def generate_signing_key(version):
    return SigningKey(version, ed25519.Ed25519PrivateKey.generate())


def get_verify_key(key):
    raw = key.private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return VerifyKey(key.alg, key.version, raw)


def decode_verify_key_bytes(key_id, key_bytes):
    alg, _, version = key_id.partition(":")
    if alg != "ed25519" or len(key_bytes) != 32:
        raise ValueError("bad verify key")
    return VerifyKey(alg, version, key_bytes)


def sign_json(obj, name, key):
    signature = encode_base64(key.private.sign(_canonical(obj)))
    obj.setdefault("signatures", {}).setdefault(name, {})[f"{key.alg}:{key.version}"] = signature
    return obj


def verify_signed_json(obj, name, key):
    try:
        signature = decode_base64(obj["signatures"][name][f"{key.alg}:{key.version}"])
        ed25519.Ed25519PublicKey.from_public_bytes(key.raw).verify(signature, _canonical(obj))
    except (KeyError, TypeError, ValueError, InvalidSignature, AttributeError) as exc:
        raise SignatureVerifyException("bad signature") from exc


class DeferredLock:
    def __init__(self):
        self._lock = asyncio.Lock()

    async def __aenter__(self):
        await self._lock.acquire()

    async def __aexit__(self, *exc):
        self._lock.release()


class _Deferred:
    def __init__(self, coro):
        self.coro = coro

    def addTimeout(self, seconds, reactor):
        return self.coro


class StateFilter:
    @classmethod
    def from_types(cls, types_):
        return tuple(types_)


class JsonResource:
    def __init__(self, hs):
        self.routes = []

    def register_paths(self, method, patterns, handler, name):
        self.routes.append((method, patterns, handler, name))


class IdTokenServlet:
    def __init__(self, hs):
        pass

    async def on_POST(self, request, user):
        return 200, {"stock": True}


def install(monkeypatch, *, signedjson=True):
    """Register the stubs and load the broker's own ``native_rtc`` (a different file from the package's)."""
    modules = {
        "synapse": _module("synapse"), "synapse.api": _module("synapse.api"),
        "synapse.api.errors": _module("synapse.api.errors", Codes=Codes, HttpResponseException=HttpResponseException,
                                      SynapseError=SynapseError),
        "synapse.http": _module("synapse.http"),
        "synapse.http.server": _module("synapse.http.server", JsonResource=JsonResource),
        "synapse.rest": _module("synapse.rest"), "synapse.rest.client": _module("synapse.rest.client"),
        "synapse.rest.client.openid": _module("synapse.rest.client.openid", IdTokenServlet=IdTokenServlet),
        "synapse.types": _module("synapse.types"),
        "synapse.types.state": _module("synapse.types.state", StateFilter=StateFilter),
        "twisted": _module("twisted"), "twisted.internet": _module("twisted.internet"),
        "twisted.internet.defer": _module("twisted.internet.defer", DeferredLock=DeferredLock,
                                          ensureDeferred=_Deferred),
    }
    if signedjson:
        modules.update({
            "signedjson": _module("signedjson"),
            "signedjson.key": _module("signedjson.key", generate_signing_key=generate_signing_key,
                                      get_verify_key=get_verify_key, decode_verify_key_bytes=decode_verify_key_bytes),
            "signedjson.sign": _module("signedjson.sign", sign_json=sign_json, verify_signed_json=verify_signed_json,
                                       SignatureVerifyException=SignatureVerifyException),
        })
    else:
        monkeypatch.setitem(sys.modules, "signedjson", None)  # an import of it raises ImportError
        monkeypatch.setitem(sys.modules, "signedjson.key", None)
        monkeypatch.setitem(sys.modules, "signedjson.sign", None)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    if signedjson:
        modules["signedjson"].key, modules["signedjson"].sign = modules["signedjson.key"], modules["signedjson.sign"]
    monkeypatch.setenv("MATRIX_CALLER_SERVER_NAME", "example.org")
    monkeypatch.setenv("MATRIX_CALLER_ORIGIN", "https://matrix.example.org:8448")
    monkeypatch.setenv("MATRIX_CALLER_SFU_URL", "wss://matrix.example.org:8448/livekit/sfu")
    rtc = _load("native_rtc", BROKER / "native_rtc.py")
    monkeypatch.setitem(sys.modules, "native_rtc", rtc)
    broker = _load("native_broker", BROKER / "native_broker.py")
    monkeypatch.setitem(sys.modules, "native_broker", broker)
    return broker, rtc


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_scope():
    return _load("rtc_scope_under_test", BROKER / "rtc_scope.py")
