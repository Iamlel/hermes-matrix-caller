"""Unit tests for ``matrix_caller.transport.rtc_native_crypto``.

No pytest-asyncio: every coroutine is driven with ``asyncio.run(...)`` from a
plain test function.  No network and no real database are ever touched.
"""

import asyncio
from types import SimpleNamespace

import pytest

from matrix_caller.transport import rtc_native_crypto as mod
from matrix_caller.native_rtc import RtcProfile
from matrix_caller.transport.rtc_native_crypto import NativeCryptoDevice, SignalingError

USER = "@peer:example.org"
DEVICE = "PEERDEV"
BOT = "@bot:x"
BOT_DEVICE = "DEV"
RECORD = {"mxid": BOT, "device": BOT_DEVICE, "token": "t"}
PROFILE = RtcProfile("example.org", "https://matrix.example.org", "wss://matrix.example.org/livekit/sfu",
                     "rtc-native/room.json")

QUERY_RESPONSE = {
    "device_keys": {USER: {DEVICE: {"user_id": USER, "device_id": DEVICE, "keys": {}}}},
    "master_keys": {},
    "self_signing_keys": {},
}


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #
class FakeAPI:
    def __init__(self, response=None):
        self.response = QUERY_RESPONSE if response is None else response
        self.calls = []
        self.args = ()
        self.kwargs = {}

    async def request(self, method, path, body):
        self.calls.append((method, path, body))
        return self.response


class FakeClient:
    def __init__(self, api=None):
        self.api = FakeAPI() if api is None else api
        self.query_calls = []
        self.keys = {}
        self.kwargs = {}

    async def query_keys(self, mapping):
        self.query_calls.append(mapping)
        self.keys = {
            user: {dev: {"sentinel": (user, dev)} for dev in devices}
            for user, devices in mapping.items()
        }
        return SimpleNamespace(device_keys=self.keys)


class FakeStore:
    def __init__(self, seen=None):
        self.seen = seen
        self.get_calls = []
        self.put_calls = []

    async def get_device(self, user, device):
        self.get_calls.append((user, device))
        return self.seen

    async def put_devices(self, user, mapping):
        self.put_calls.append((user, mapping))


class FakeMachine:
    def __init__(self, client=None, store=None, room=None, *, seen=None,
                 identity_key="IK", signing_key="SK", shared=False):
        self.client = FakeClient() if client is None else client
        self.crypto_store = FakeStore(seen) if store is None else store
        self.room = room
        self.account = SimpleNamespace(shared=shared, identity_key="OWNIK", signing_key="OWN")
        self.verified = SimpleNamespace(identity_key=identity_key, signing_key=signing_key)
        self.validate_calls = []
        self.loads = 0
        self.share_calls = 0

    async def load(self):
        self.loads += 1

    async def share_keys(self):
        self.share_calls += 1

    async def _validate_device(self, user, device, keys, seen):
        self.validate_calls.append((user, device, keys, seen))
        return self.verified


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
@pytest.fixture
def checker(monkeypatch):
    """Replace the module-level policy function with a recording stub."""
    state = SimpleNamespace(result=True, calls=[])

    def fake(query, user, device, signing_key):
        state.calls.append((query, user, device, signing_key))
        return state.result

    monkeypatch.setattr(mod, "cross_signed_by_owner", fake)
    return state


def peer_dev(tmp_path, machine, **flags):
    dev = NativeCryptoDevice(RECORD, tmp_path, profile=PROFILE, **flags)
    dev.machine = machine
    return dev


@pytest.fixture
def start_env(monkeypatch):
    """Patch everything ``start()`` imports inside its body."""
    env = SimpleNamespace(sessions=[], timeouts=[], dbs=[], stores=[], apis=[],
                          clients=[], machines=[], machine_kwargs={})

    class FakeTimeout:
        def __init__(self, **kwargs):
            env.timeouts.append(kwargs)

    class FakeSession:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
            env.sessions.append(self)

        async def close(self):
            self.closed = True

    class FakeDatabase:
        def __init__(self, url, upgrade_table=None):
            self.url = url
            self.upgrade_table = upgrade_table
            self.started = False
            self.stopped = False
            env.dbs.append(self)

        @classmethod
        def create(cls, url, upgrade_table=None):
            return cls(url, upgrade_table)

        async def start(self):
            self.started = True

        async def stop(self):
            self.stopped = True

    class FakePgStore(FakeStore):
        upgrade_table = "upgrade-table-sentinel"

        def __init__(self, account_id=None, pickle_key=None, db=None):
            super().__init__()
            self.account_id = account_id
            self.pickle_key = pickle_key
            self.db = db
            self.opened = False
            env.stores.append(self)

        async def open(self):
            self.opened = True

    def http_factory(*args, **kwargs):
        api = FakeAPI()
        api.args = args
        api.kwargs = kwargs
        env.apis.append(api)
        return api

    def client_factory(**kwargs):
        client = FakeClient(api=kwargs.get("api"))
        client.kwargs = kwargs
        env.clients.append(client)
        return client

    def machine_factory(client, store, room):
        machine = FakeMachine(client, store, room, **env.machine_kwargs)
        env.machines.append(machine)
        return machine

    monkeypatch.setattr("aiohttp.ClientSession", FakeSession)
    monkeypatch.setattr("aiohttp.ClientTimeout", FakeTimeout)
    monkeypatch.setattr("mautrix.api.HTTPAPI", http_factory)
    monkeypatch.setattr("mautrix.client.Client", client_factory)
    monkeypatch.setattr("mautrix.crypto.OlmMachine", machine_factory)
    monkeypatch.setattr("mautrix.crypto.store.asyncpg.PgCryptoStore", FakePgStore)
    monkeypatch.setattr("mautrix.util.async_db.Database", FakeDatabase)
    return env


def start_dev(tmp_path, **flags):
    directory = tmp_path / "crypto"
    assert not directory.exists()
    return NativeCryptoDevice(dict(RECORD), directory, profile=PROFILE, **flags), directory


# --------------------------------------------------------------------------- #
# get_device / fetch_device / is_cross_signed
# --------------------------------------------------------------------------- #
def test_get_device_without_peer_policy_skips_request(tmp_path, checker):
    machine = FakeMachine()
    dev = peer_dev(tmp_path, machine, cross_signed_peer=False)

    result = asyncio.run(dev.get_device(USER, DEVICE))

    assert result is machine.verified
    assert (result.identity_key, result.signing_key) == ("IK", "SK")
    assert machine.client.api.calls == []
    assert checker.calls == []
    assert machine.client.query_calls == [{USER: [DEVICE]}]
    assert machine.validate_calls[0][2] is machine.client.keys[USER][DEVICE]
    assert machine.crypto_store.put_calls == [(USER, {DEVICE: result})]


def test_get_device_with_peer_policy_accepts_cross_signed(tmp_path, checker):
    checker.result = True
    machine = FakeMachine()
    dev = peer_dev(tmp_path, machine, cross_signed_peer=True)

    result = asyncio.run(dev.get_device(USER, DEVICE))

    assert result is machine.verified
    assert checker.calls == [(QUERY_RESPONSE, USER, DEVICE, "SK")]
    assert len(machine.client.api.calls) == 1
    assert machine.client.api.calls[0][2] == {"device_keys": {USER: [DEVICE]}}


def test_get_device_with_peer_policy_rejects_unsigned(tmp_path, checker):
    checker.result = False
    machine = FakeMachine()
    dev = peer_dev(tmp_path, machine, cross_signed_peer=True)

    with pytest.raises(SignalingError, match="not cross-signed"):
        asyncio.run(dev.get_device(USER, DEVICE))

    assert len(checker.calls) == 1


def test_fetch_device_never_applies_peer_policy(tmp_path, checker):
    checker.result = False
    machine = FakeMachine()
    dev = peer_dev(tmp_path, machine, cross_signed_peer=True)

    result = asyncio.run(dev.fetch_device(USER, DEVICE))

    assert result is machine.verified
    assert checker.calls == []
    assert machine.client.api.calls == []
    assert machine.crypto_store.put_calls == [(USER, {DEVICE: result})]


def test_fetch_device_rejects_changed_identity(tmp_path, checker):
    seen = SimpleNamespace(identity_key="OLDIK", signing_key="SK")
    machine = FakeMachine(seen=seen)
    dev = peer_dev(tmp_path, machine, cross_signed_peer=True)

    with pytest.raises(SignalingError, match="identity changed"):
        asyncio.run(dev.fetch_device(USER, DEVICE))

    assert machine.validate_calls[0][3] is seen
    assert machine.crypto_store.put_calls == []
    assert checker.calls == []


# --------------------------------------------------------------------------- #
# start() fail-closed wiring
# --------------------------------------------------------------------------- #
def test_start_fails_closed_when_self_not_cross_signed(tmp_path, checker, start_env):
    checker.result = False
    dev, directory = start_dev(tmp_path, cross_signed_self=True)

    with pytest.raises(SignalingError, match="not cross-signed"):
        asyncio.run(dev.start())

    assert dev.machine is None and dev.http is None and dev.db is None
    assert start_env.sessions[0].closed is True
    assert start_env.dbs[0].stopped is True
    assert start_env.dbs[0].started is True
    assert start_env.stores[0].opened is True
    assert start_env.stores[0].account_id == BOT_DEVICE
    assert start_env.stores[0].pickle_key == "t"
    assert start_env.stores[0].db is start_env.dbs[0]
    assert start_env.machines[0].loads == 1
    assert checker.calls == [(QUERY_RESPONSE, BOT, BOT_DEVICE, "OWN")]
    assert directory.is_dir() and not (directory.stat().st_mode & 0o077)


def test_start_succeeds_when_self_cross_signed(tmp_path, checker, start_env):
    checker.result = True
    dev, directory = start_dev(tmp_path, cross_signed_self=True)

    asyncio.run(dev.start())

    machine = start_env.machines[0]
    assert dev.machine is machine
    assert dev.http is start_env.sessions[0]
    assert dev.db is start_env.dbs[0]
    assert machine.loads == 1 and machine.share_calls == 1
    assert machine.room is not None
    assert checker.calls == [(QUERY_RESPONSE, BOT, BOT_DEVICE, "OWN")]
    assert start_env.apis[0].calls[0][2] == {"device_keys": {BOT: [BOT_DEVICE]}}
    assert start_env.sessions[0].closed is False
    assert start_env.dbs[0].stopped is False
    assert directory.is_dir() and not (directory.stat().st_mode & 0o077)


def test_start_without_self_policy_never_checks(tmp_path, checker, start_env):
    checker.result = False
    dev, directory = start_dev(tmp_path, cross_signed_self=False)

    asyncio.run(dev.start())

    assert dev.machine is start_env.machines[0]
    assert dev.machine.share_calls == 1
    assert checker.calls == []
    assert start_env.apis[0].calls == []
    assert start_env.sessions[0].closed is False
    assert start_env.dbs[0].stopped is False
    assert directory.is_dir()


def test_start_shared_account_uses_fetch_device_not_peer_policy(tmp_path, checker, start_env):
    checker.result = False
    start_env.machine_kwargs.update(shared=True, identity_key="OWNIK", signing_key="OWN")
    dev, directory = start_dev(tmp_path, cross_signed_peer=True)

    asyncio.run(dev.start())

    machine = start_env.machines[0]
    assert dev.machine is machine
    assert machine.account.shared is True
    assert machine.share_calls == 1
    assert machine.client.query_calls == [{BOT: [BOT_DEVICE]}]
    assert machine.crypto_store.put_calls == [(BOT, {BOT_DEVICE: machine.verified})]
    assert machine.verified.identity_key == machine.account.identity_key == "OWNIK"
    assert machine.verified.signing_key == machine.account.signing_key == "OWN"
    assert checker.calls == []
    assert start_env.apis[0].calls == []
    assert start_env.sessions[0].closed is False
    assert start_env.dbs[0].stopped is False
    assert directory.is_dir()
