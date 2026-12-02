# hermes-matrix-caller (v0.1 experimental)

> **Status: v0.1 experimental.** Tested only with Hermes v0.23.0, Synapse 1.165, and LiveKit as pinned in `infra/compose.yaml`. Requires a self-hosted Synapse homeserver running the included `broker/` module — **cannot be used with a hosted homeserver** (such as `matrix.org`).

A Hermes plugin and companion voice controller for **owner-only, 1:1 authenticated MatrixRTC voice calls** in explicitly opted-in private encrypted Matrix rooms.

- **Gateway plugin** (`plugin.yaml`, `__init__.py`, `matrix_caller/plugin.py`): registers `call_me_matrix` and `call_status` tools plus five thread-lifecycle/policy hooks (`pre_tool_call`, `pre_llm_call`, `post_compaction`, `on_session_reset`, `on_session_delete`). It writes durable call requests into the profile store and enforces the read-only voice capability fence; it never joins Matrix calls or loads the caller-check rule.
- **Voice controller** (`matrix-caller-controller` / `matrix_caller/service.py`): runs beside the Hermes gateway on the same profile using its **own** Matrix device session and Olm store (never the text gateway's token or device). Serves bot-initiated rings (`ring`), rendezvous calls, and owner-initiated inbound calls (`inbound`) across one or more opted-in rooms.
- **Synapse RTC broker** (`broker/`, AGPL-3.0): enforces per-room admission invariants, MSC4153 cross-signing trust for owner devices, single-use OpenID exchange, and LiveKit JWT/WebSocket admission.

Scope is intentionally **1:1 owner-only** in explicitly opted-in rooms (by exact room ID). Multi-person rooms and realtime voice APIs are out of scope.

## Security Model

- **Owner-only, opt-in per exact room ID**: every opted-in room must appear in `eligible_rooms` (enabled), `MATRIX_ALLOWED_ROOMS`, and `room.json` (`version: 2` for one room, `version: 3` for multiple rooms). Every room is checked live for exact members `{owner, bot}`, `m.federate: false`, `join_rule: invite`, and `m.megolm.v1.aes-sha2`.
- **Caller verification before any private context**: every call (outbound or inbound) must pass the mental-math challenge (`matrix_caller_verifier`, rule loaded from an environment variable named by `auth.rule_env`, never written to config files). Without a configured non-demo verifier (`auth.verifier: none`), every call fails closed as `auth_failed`.
- **Pre-auth audio stays 100% local (no cloud before auth)**: pre-auth prompts use local pre-generated PCM clips and pre-auth spoken answers always run through the local Vosk digit recognizer (`VoskDigitRecognizer`). No audio or transcript leaves the host before caller verification succeeds.
- **Read-only voice policy**: while a call is live (or a voice admission is pending), `pre_tool_call` blocks destructive actions, shell/code/browser execution, sending/posting as the user, spending, account/security changes, and sensitive disclosures.
- **Device trust (MSC4153)**: the bot device keeps a strict device + access-token hash pin (`sessions.json`). In `room.json` v2/v3, the owner's devices are verified fresh against the owner's pinned Ed25519 cross-signing master key (`master -> self_signing -> device`). **All owner devices you want the bot to ring or accept calls from must be cross-signed by the owner's master key**; unsigned or revoked devices are refused.
- **Ring rate limits**: bot-initiated rings are capped (`max_per_hour`, `max_per_day`, `decline_cooldown_s`), while owner-initiated inbound calls never consume the bot ring budget and are not blocked by exhausted bot ring limits.

## Supported Clients

| Client | Status | Notes |
|---|---|---|
| **Element X iOS** | **Verified** | Native MatrixRTC room-state calls (MSC3401 `org.matrix.msc3401.call.member`, 32-byte Olm media keys). |
| **Element Web** (`app.element.io`) | **Verified** | Uses pre-join OpenID/SFU exchange and `matrix-js-sdk` `io.element.call.encryption_keys` (16- or 32-byte Olm media keys). |
| **Element Desktop** | **Untested** | Expected to share Element Web's stack, but not verified live. |

## Install

### 1. Install the Hermes plugin

```bash
hermes plugins install Iamlel/hermes-matrix-caller --no-enable
```

Review the install output and configure `matrix-caller` in `~/.hermes/config.yaml` (see [examples/config.example.yaml](examples/config.example.yaml)). Then enable it with `hermes plugins enable matrix-caller`.

### 2. Install the controller package (same Python environment as Hermes)

```bash
pip install ".[native,vosk]"
# Add `elevenlabs` if you want optional post-auth ElevenLabs TTS/STT:
# pip install ".[native,vosk,elevenlabs]"
```

This provides the `matrix-caller-controller` CLI (`check`, `run`, `release-fence`).

### 3. Deploy self-hosted Synapse + `broker/` + UDP relay

See [infra/README.md](infra/README.md) for the parameterised Docker Compose stack, key generation, `room.json` v3 setup, and systemd user unit.

Key operational requirements:
- **Reload nginx after every Synapse recreate**: nginx resolves the `synapse` container IP on startup; recreating `synapse` without running `docker compose exec proxy nginx -s reload` causes `502` errors on all Matrix and RTC routes.
- **Room power level for calls**: every opted-in room must permit `org.matrix.msc3401.call.member` at power level `0` (`power_level_content_override: {"invite": 50, "events": {"org.matrix.msc3401.call.member": 0}}`), or Element X hangs on "Connecting...". Rooms created with [`hermes-matrix-utils`](https://github.com/Iamlel/hermes-matrix-utils) `/newroom` set this automatically.
- **UDP media relay must be running**: LiveKit listens on `127.0.0.1:17882/udp`; no call audio will flow unless `infra/rtc_udp_proxy.py` (or the systemd user unit in `infra/systemd/matrix-caller-udp-relay.service.example` with `loginctl enable-linger`) is running on the host.
- **Cross-signed owner devices**: verify every owner phone/browser device under your account's cross-signing master key before expecting rings or inbound answers.

## Configuration Reference

See [plugin.yaml](plugin.yaml) for the full schema and [examples/config.example.yaml](examples/config.example.yaml) for a complete `example.org` template. Summary of `plugins.entries.matrix-caller.settings`:

- `recipients` / `default_recipient`: enrolled owner MXID, primary room ID, `rtc_mode: native`, and either `owner_master_key` (43-char unpadded base64 Ed25519 master key for `room.json` v2/v3) or `device_id` (legacy v1, mutually exclusive).
- `eligible_rooms`: list of `{room_id, enabled}` entries for opt-in calling by exact room ID. Every enabled room must also appear in `MATRIX_ALLOWED_ROOMS` (in `.env`) and in `room.json`.
- `ring`: durable bot-first ringing (`enabled`, `request_ttl_s`, `max_per_hour`, `max_per_day`, `decline_cooldown_s`) and owner-initiated calling (`inbound: true`).
- `rtc`: `server_name`, `origin` (`https://...`), `sfu_url` (`wss://.../livekit/sfu`), `assignment_file` (relative to the Hermes profile home, e.g. `rtc-native/room.json`).
- `auth`: `verifier: mental_math`, `mode: env`, `rule_env: MATRIX_CALLER_AUTH_RULE`, `inputs`, `answer_digits`, `max_attempts`. Never put the rule itself in `config.yaml`.
- `speech`:
  - Local runtime directories (relative to profile home): `prompt_pack_dir`, `vosk_model_dir`, `espeak_root`.
  - Optional post-auth cloud speech: `provider: elevenlabs` (requires `voice_id`) for post-auth TTS and/or `stt_provider: elevenlabs` (optional `language_code`) for post-auth STT. Reads the API key from `<profile_home>/speech/elevenlabs.key` (mode `0600`, single line). Any missing/invalid key, network error, timeout, or quota failure **fails open to local eSpeak/Vosk** with a fixed metadata-only log code. Pre-auth digit recognition always stays local.
- `limits`: `ring_timeout_s`, `max_call_s`, `dedupe_window_s`.

Validate configuration offline before starting the controller:

```bash
matrix-caller-controller check
```

## Install and known limits

- **Install scan**: The optional Compose push proxy listens only on the private network it shares with Synapse. Review Hermes's scan output before enabling; the documented install does not require overriding the scanner on the tested Hermes version.
- **Private Hermes internals & host coupling**: A future Hermes release can break these host imports:
  - `matrix_caller/bridge.py`: `hermes_cli.gateway_client.connect_gateway`, `hermes_cli.gateway_client.GatewayRPCError`, and `hermes_cli.gateway_runtime.discover_gateway_endpoint` for talking to the running gateway (private; no public equivalent exists for the gateway client).
  - `matrix_caller/service.py`: `hermes_cli.config.load_config_readonly` for reading profile configuration (`hermes_cli.config` is in Hermes v0.23.0's validator `_PUBLIC` list, though the symbol is not individually listed in public plugin docs; retained for exact profile/merge/interpolation parity).
  - `matrix_caller/policy.py` (consolidated for both `policy.py` and `service.py`): uses the documented public `agent.redact.redact_sensitive_text(force=True)` wrapped with fail-closed Bearer-residue scrubbing (note: Hermes v0.23.0's pinned validator `_PUBLIC` may still emit a lint warning on `agent.redact` even though `redact_sensitive_text(force=True)` is listed in the official plugin public API docs).
- **Tested version & scope**: Tested only on Hermes v0.23.0 (stock Matrix adapter), Synapse 1.165, and LiveKit as pinned in `infra/compose.yaml`. Requires a self-hosted Synapse homeserver running `broker/` and supports 1:1 owner-only opted-in rooms.

## Licensing (MIT + AGPL-3.0 for `broker/`)

- Everything in this repository **except `broker/`** (`plugin.yaml`, `__init__.py`, `matrix_caller/`, `matrix_caller_verifier/`, `infra/`, `examples/`, `docs/`, `tests/`) is licensed under the **MIT License** — Copyright (c) 2026 Iamlel. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Everything under **`broker/`** (`native_broker.py`, `native_rtc.py`, `rtc_scope.py`) is licensed under the **GNU Affero General Public License v3.0** (see [broker/LICENSE](broker/LICENSE) and [broker/README.md](broker/README.md)) because `broker/native_broker.py` imports and subclasses Synapse internals, which are AGPL-3.0. `broker/` is deployed separately alongside Synapse and is excluded from the MIT Python package built by `pyproject.toml`.

## Testing

See [CONTRIBUTING.md](CONTRIBUTING.md).
