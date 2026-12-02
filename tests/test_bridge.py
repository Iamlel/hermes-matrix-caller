import contextlib

import pytest

from matrix_caller.bridge import BridgeRefused, BridgeUnconfirmed, HermesGatewayBridge, require_owner_gate


class ScriptedClient:
    def __init__(self, results):
        self.results = results
        self.calls = []

    async def rpc(self, method, **kwargs):
        self.calls.append((method, kwargs))
        result = self.results[method]
        if isinstance(result, Exception):
            raise result
        return result


def bridge_for(client):
    @contextlib.asynccontextmanager
    async def connect():
        yield client

    return HermesGatewayBridge(connector=connect)


async def test_callback_protects_same_tip_and_alias_before_send():
    for target in ("tip", "lineage-root"):
        client = ScriptedClient({"session.resume": {"session_id": target},
                                 "prompt.submit": {"status": "terminal", "admission_id": "adm_1"}})
        bridge = bridge_for(client)
        observed = []

        def on_target(owner_id):
            assert [call[0] for call in client.calls] == ["session.resume"]
            observed.append(owner_id)

        result = await bridge.submit(session_id="tip", text="synthetic", submission_id="utt_1", on_target=on_target)
        assert observed == [target]
        assert result.settled_without_text
        call = client.calls[-1][1]
        assert call["session_id"] == target and call["surface"] == "voice-live" and call["finite"] is True
        assert "voice_turn" not in call and "unattended" not in call


async def test_target_recheck_refusal_prevents_prompt_submit_after_attach():
    client = ScriptedClient({"session.resume": {"session_id": "tip"}})

    def revoked(_):
        raise BridgeRefused("connection changed")

    with pytest.raises(BridgeRefused):
        await bridge_for(client).submit(session_id="tip", text="synthetic", submission_id="utt_1", on_target=revoked)
    assert [call[0] for call in client.calls] == ["session.resume"]


async def test_restart_receipt_is_metadata_only_and_matches_admission():
    client = ScriptedClient({"prompt.receipt": {"admission_id": "adm_1", "status": "terminal"}})
    bridge = bridge_for(client)
    assert await bridge.receipt(session_id="tip", admission_id="adm_1") == "terminal"
    assert [call[0] for call in client.calls] == ["prompt.receipt"]
    with pytest.raises(BridgeUnconfirmed):
        await bridge.receipt(session_id="tip", admission_id="wrong")


async def test_real_owner_must_report_policy_hook_loaded():
    valid = {"name": "matrix-caller", "enabled": True, "error": "", "tools": 2, "hooks": 5}
    await require_owner_gate(ScriptedClient({"plugins.list": {"plugins": [valid]}}))
    for rows in ([], [valid | {"hooks": 4}], [valid | {"enabled": False}], [valid, valid]):
        with pytest.raises(BridgeRefused):
            await require_owner_gate(ScriptedClient({"plugins.list": {"plugins": rows}}))


async def test_unknown_owner_error_is_ambiguous_and_not_echoed():
    from hermes_cli.gateway_client import GatewayRPCError

    client = ScriptedClient({"session.resume": {"session_id": "tip"},
                             "prompt.submit": GatewayRPCError("synthetic sensitive fixture")})
    with pytest.raises(BridgeUnconfirmed) as caught:
        await bridge_for(client).submit(session_id="tip", text="synthetic", submission_id="utt_1")
    assert "synthetic sensitive fixture" not in str(caught.value)
