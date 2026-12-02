"""MSC4143 room-bound media encryption: the stock app disables frame keys in an unencrypted room."""

import asyncio

import pytest

from matrix_caller.config import Recipient
from matrix_caller.transport.rtc_native import NativeSignaling
from matrix_caller.transport.rtc_signaling import MatrixSignaling, SignalingError

BOT, QA, ROOM = "@bot:example.org", "@qa:example.org", "!room:example.org"
MEGOLM = {"algorithm": "m.megolm.v1.aes-sha2"}


class Response:
    def __init__(self, status, body):
        self.status_code, self.body = status, body

    def json(self):
        return self.body


def fake(cls, encryption, *, federate=False, join_rule="invite", members=(BOT, QA)):
    signaling = object.__new__(cls)
    signaling.bot_id = BOT
    state = {"m.room.create": {"m.federate": federate}, "m.room.join_rules": {"join_rule": join_rule}}

    async def request(method, path, body=None):
        if path.endswith("/joined_members"):
            return {"joined": {member: {} for member in members}}
        return state[path.rstrip("/").rsplit("/", 1)[-1]]

    class Client:
        async def get(self, path):
            if encryption is None:
                return Response(404, {"errcode": "M_NOT_FOUND"})
            return Response(200, encryption)

    signaling.request, signaling.client = request, Client()
    return signaling


def verify(signaling):
    asyncio.run(MatrixSignaling.verify_room(signaling, Recipient("qa", QA, ROOM)))


def test_native_mode_requires_a_megolm_room():
    verify(fake(NativeSignaling, MEGOLM))


@pytest.mark.parametrize("encryption", [None, {"algorithm": "m.olm.v1.curve25519-aes-sha2"}, {}])
def test_native_mode_refuses_an_unencrypted_or_non_megolm_room(encryption):
    with pytest.raises(SignalingError):
        verify(fake(NativeSignaling, encryption))


def test_sticky_mode_still_requires_an_unencrypted_room():
    verify(fake(MatrixSignaling, None))
    with pytest.raises(SignalingError):
        verify(fake(MatrixSignaling, MEGOLM))


@pytest.mark.parametrize("change", [{"federate": True}, {"join_rule": "public"}, {"members": (BOT, QA, "@x:example.org")}])
def test_native_mode_keeps_the_other_room_guards(change):
    with pytest.raises(SignalingError):
        verify(fake(NativeSignaling, MEGOLM, **change))
