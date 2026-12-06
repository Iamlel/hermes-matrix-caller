# hermes-matrix-caller (v0.1 experimental)

> **Status: v0.1 experimental.** Tested only with Hermes v0.23.0, Synapse 1.165, and LiveKit as pinned in `infra/compose.yaml`. Requires a self-hosted Synapse homeserver running the included `broker/` module — **cannot be used with a hosted homeserver** (such as `matrix.org`).

A Hermes plugin and companion voice controller for **owner-only, 1:1 authenticated MatrixRTC voice calls** in explicitly opted-in private encrypted Matrix rooms.

- **Gateway plugin** (`plugin.yaml`, `__init__.py`, `matrix_caller/plugin.py`): registers `call_me_matrix` and `call_status` tools plus five thread-lifecycle/policy hooks (`pre_tool_call`, `pre_llm_call`, `post_compaction`, `on_session_reset`, `on_session_delete`). It writes durable call requests into the profile store and enforces the read-only voice capability fence; it never joins Matrix calls or loads the caller-check rule.
- **Voice controller** (`matrix-caller-controller` / `matrix_caller/service.py`): runs beside the Hermes gateway on the same profile, in its own virtual environment, using its **own** Matrix device session and Olm store (never the text gateway's device). Its own code never opens the Hermes profile `.env` and never uses the text gateway's access token. Hermes's config loader, which it calls, does parse the profile `.env` to choose the config backend (see "What the controller reads and sends" below). Serves bot-initiated rings (`ring`), rendezvous calls, and owner-initiated inbound calls (`inbound`) across one or more opted-in rooms.
- **Synapse RTC broker** (`broker/`, AGPL-3.0): enforces per-room admission invariants, MSC4153 cross-signing trust for owner devices, single-use OpenID exchange, and LiveKit JWT/WebSocket admission.

Scope is intentionally **1:1 owner-only** in explicitly opted-in rooms (by exact room ID). Multi-person rooms and realtime voice APIs are out of scope.

## Security Model

- **Owner-only, opt-in per exact room ID**: every opted-in room must appear in `eligible_rooms` (enabled), `MATRIX_ALLOWED_ROOMS`, and `room.json` (`version: 2` for one room, `version: 3` for multiple rooms). Every room is checked live for exact members `{owner, bot}`, `m.federate: false`, `join_rule: invite`, and `m.megolm.v1.aes-sha2`.
- **Caller verification before any private context**: every call (outbound or inbound) must pass the mental-math challenge (`matrix_caller_verifier`; the rule is the private secret named by `auth.rule_env`, resolved through Hermes's `get_secret` as described under "Caller-check rule lookup", never written to config files). Without a configured non-demo verifier (`auth.verifier: none`), every call fails closed as `auth_failed`.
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

### 2. Install the controller in its own virtual environment

Use a separate venv for the controller, so its extras (LiveKit, mautrix, Vosk and so on) never change the packages in the Hermes gateway's environment. The controller still imports a few Hermes modules (profile home, config reader, gateway client, redaction). So install into that venv the same local Hermes checkout your gateway runs, from its path. Hermes is not a PyPI dependency of this package.

```bash
python3 -m venv ~/.local/share/matrix-caller/venv
~/.local/share/matrix-caller/venv/bin/pip install -e /path/to/hermes-agent   # the checkout your gateway runs
# From a checkout of this repository at the same commit as the installed plugin:
~/.local/share/matrix-caller/venv/bin/pip install ".[native,vosk]"
# Add `elevenlabs` only if you opt in to post-auth ElevenLabs TTS/STT:
# ~/.local/share/matrix-caller/venv/bin/pip install ".[native,vosk,elevenlabs]"
```

This provides the `matrix-caller-controller` CLI (`check`, `run`, `release-fence`). The extras have bounded version ranges; see [docs/PACKAGING.md](docs/PACKAGING.md#dependency-ranges) for the reasons and the tested versions.

### Controller environment

The controller's own code never opens the Hermes profile `.env` (Hermes's config loader parses it to choose the config backend; see "What the controller reads and sends"), and the controller never needs the text gateway's access token: do not copy `MATRIX_ACCESS_TOKEN`. Give the controller only these values, in its own files:

- **Nonsecret text gateway settings** (copy the same values the gateway uses): `MATRIX_DEVICE_ID`, `MATRIX_ALLOWED_ROOMS`, `MATRIX_ALLOWED_USERS`, `MATRIX_E2EE_MODE`, and `MATRIX_CALL_MEDIA_ROOMS` (legacy media-room mode only). `MATRIX_DEVICE_ID` is required. The controller refuses to start if it is missing, empty, not a Matrix device ID, or the same as the RTC bot's device.
- **Controller secrets** (a separate file, `chmod 600`): the caller-check rule named by `auth.rule_env`. If you opt in to cloud speech, also `ELEVENLABS_API_KEY`. With Hermes installed, the controller does not read these variables itself: it asks Hermes's `get_secret`, which in a single-profile process answers from this process environment (see the two lookups below).

```ini
# ~/.config/matrix-caller/controller.env
MATRIX_DEVICE_ID=TEXTDEVICEID
MATRIX_ALLOWED_ROOMS=!dm:example.org
MATRIX_ALLOWED_USERS=@owner:example.org
MATRIX_E2EE_MODE=required

# ~/.config/matrix-caller/controller-secrets.env (chmod 600)
MATRIX_CALLER_AUTH_RULE=<your rule>
# ELEVENLABS_API_KEY=<your key>   only with speech.provider or speech.stt_provider: elevenlabs
```

Under systemd, use `EnvironmentFile=%h/.config/matrix-caller/controller.env` and `EnvironmentFile=%h/.config/matrix-caller/controller-secrets.env`. Then set `ExecStart=%h/.local/share/matrix-caller/venv/bin/matrix-caller-controller run`. For a one-off check that leaves your shell's environment unchanged:

```bash
(set -a; . ~/.config/matrix-caller/controller.env; . ~/.config/matrix-caller/controller-secrets.env; set +a
 exec ~/.local/share/matrix-caller/venv/bin/matrix-caller-controller check)
```

**Caller-check rule lookup** (`auth.verifier: mental_math` with `auth.mode: env`). The rule is a private secret whose name is `auth.rule_env` (default `MATRIX_CALLER_AUTH_RULE`). The controller looks up exactly that one name, once at startup, and never reads it from a file or from `config.yaml`:

- **Hermes installed in the controller venv (the supported setup):** the controller asks only Hermes's public `agent.secret_scope.get_secret` for that name, the same route as the ElevenLabs key. Hermes answers from the active profile's secret scope or, in a single-profile process, from the controller's own environment (for example `controller-secrets.env` above). A value Hermes returns wins over any different value in the controller's environment. If Hermes refuses the lookup (for example a multiplexed read with no profile scope), the scope has no rule, the value is empty, or Hermes's helper is installed but cannot be imported or used, the controller refuses to start (`check` and `run` exit with an error). It never falls back to its environment or to a file. The error names only the defect and the secret's name, never rule material.
- **No Hermes at all (strictly standalone):** only when no Hermes `agent` package can be imported does the lookup read that one name from the controller's explicitly supplied environment. A missing or empty value refuses to start. Tests and a standalone adapter inject the lookup directly: `matrix_caller.verifier.load_verifier(settings, rule_lookup)` and `matrix_caller_verifier.load(auth, rule_lookup, transport=...)` take a callable `name -> str | None`, never an environment mapping. The verifier package imports neither Hermes nor any speech or network library.
- **Demo mode** (`auth.mode: demo`, loopback transport only) and `auth.verifier: none` never look up any secret.

**ElevenLabs key lookup** (only when `speech.provider` or `speech.stt_provider` is `elevenlabs`). The key has one name, `ELEVENLABS_API_KEY`, and the controller never reads it from a file:

- **Hermes installed in the controller venv (the supported setup):** the controller asks only Hermes's public `agent.secret_scope.get_secret("ELEVENLABS_API_KEY")`. Hermes answers from the active profile's secret scope or, in a single-profile process, from the controller's own environment (for example `controller-secrets.env` above). The controller does not read the variable itself. Speech stays local if Hermes refuses the lookup (for example a multiplexed read with no profile scope) or the scope has no key. It also stays local if Hermes's helper is installed but cannot be imported or used (for example it is missing one of its own dependencies). In none of these cases does the controller fall back to its environment or to a file.
- **No Hermes at all (strictly standalone):** only when no Hermes `agent` package can be imported does the lookup read `ELEVENLABS_API_KEY` from the controller's explicitly supplied environment. This keeps the key lookup usable in tests and in a standalone adapter. The full `matrix-caller-controller` service still needs the local Hermes integration from step 2 (profile home, config reader, gateway client, redaction) and refuses to start without it.

A key must be 16 to 256 characters of `A-Z a-z 0-9 _ -`. A missing, empty or invalid key keeps speech local. `check` logs only `key_status` and `key_source` (`hermes_secret` or `controller_env`), never the key.

**Old key files are no longer read.** Earlier versions also read `<profile_home>/speech/elevenlabs-key`, and older docs spelled it `speech/elevenlabs.key`. Neither file is opened now, even when `ELEVENLABS_API_KEY` is unset. With only an old file, `check` reports `key_status=local_fallback:key_missing` and speech stays local. To migrate privately:

1. Open the controller secrets file (`chmod 600`) in an editor and add `ELEVENLABS_API_KEY=` followed by the key. Bring the key over inside the editor (for example with its insert-file command). Never type or paste the key into a shell command such as `echo`, `export` or `printf`, because that writes it to your shell history. Never print it with `cat` where terminal logs, scrollback or screen sharing could capture it.
2. Run `matrix-caller-controller check` (as above) and confirm `key_status=ok`.
3. Delete the old file. Only its path goes on the command line, never its contents.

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
- `eligible_rooms`: list of `{room_id, enabled}` entries for opt-in calling by exact room ID. Every enabled room must also appear in the text gateway's `MATRIX_ALLOWED_ROOMS` (copied into the controller environment, see above) and in `room.json`.
- `ring`: durable bot-first ringing (`enabled`, `request_ttl_s`, `max_per_hour`, `max_per_day`, `decline_cooldown_s`) and owner-initiated calling (`inbound: true`).
- `rtc`: `server_name`, `origin` (`https://...`), `sfu_url` (`wss://.../livekit/sfu`), `assignment_file` (relative to the Hermes profile home, e.g. `rtc-native/room.json`).
- `auth`: `verifier: mental_math`, `mode: env`, `rule_env: MATRIX_CALLER_AUTH_RULE` (the secret's name; see "Caller-check rule lookup" above), `inputs`, `answer_digits`, `max_attempts`. Never put the rule itself in `config.yaml`.
- `speech`:
  - Local runtime directories (relative to profile home): `prompt_pack_dir`, `vosk_model_dir`, `espeak_root`.
  - **You supply the local speech runtime.** `espeak_root` must hold an eSpeak NG install tree with `usr/bin/espeak-ng` and `usr/lib/x86_64-linux-gnu/espeak-ng-data` (the controller runs that binary as a child process with a fixed argument list); `vosk_model_dir` must hold a Vosk model; `prompt_pack_dir` must hold the pre-rendered WAV clips listed in `matrix_caller/speech/base.py` (`PromptPack.REQUIRED`). The `vosk` Python package, including its native library, comes from PyPI through the `vosk` extra (`>=0.3.45,<0.4`). This repository ships no binaries or models, does not download, build or pin eSpeak NG, a Vosk model or the clips, and names no source or checksum for them: obtain them from sources you trust. No command here renders the clips (`speech/espeak_local.py` has an unwired `prepare_prompts` helper).
  - Optional post-auth cloud speech: `provider: elevenlabs` (requires `voice_id`) for post-auth TTS and/or `stt_provider: elevenlabs` (optional `language_code`) for post-auth STT. The API key comes only from `ELEVENLABS_API_KEY` through Hermes's secret route (see "ElevenLabs key lookup" above; old key files are no longer read). Any missing/invalid key, network error, timeout, or quota failure **fails open to local eSpeak/Vosk** with a fixed metadata-only log code. Pre-auth digit recognition always stays local.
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
  - `matrix_caller/speech/fallback.py` (`hermes_secret_getter`, called from `matrix_caller/service.py`): the public `agent.secret_scope.get_secret`, probed when the controller resolves the caller-check rule (`auth.mode: env`) and, only with cloud speech configured, `ELEVENLABS_API_KEY`. If that import or lookup fails on a Hermes host, the controller refuses to start for the rule and speech stays local for the key. Only with no Hermes `agent` package at all do the lookups read the controller's explicitly supplied environment.
  - `matrix_caller/policy.py` (consolidated for both `policy.py` and `service.py`): uses the documented public `agent.redact.redact_sensitive_text(force=True)` wrapped with fail-closed Bearer-residue scrubbing (note: Hermes v0.23.0's pinned validator `_PUBLIC` may still emit a lint warning on `agent.redact` even though `redact_sensitive_text(force=True)` is listed in the official plugin public API docs).
- **What the controller reads and sends**: besides its own `bot.json` session and Olm store, the controller reads, read-only, the conversation's current session ID from Hermes's `sessions/sessions.json` routing index for owner-initiated inbound calls (an internal Hermes file whose format a Hermes release can change). It reads the profile's `config.yaml` through Hermes's `load_config_readonly`. As in any Hermes process, that loader also parses the profile's `.env` and `.op.env` to choose the config backend, can initialise missing parts of the profile home (folders, a default `SOUL.md`), and can write a config backup under `backups/config/`. Only `HERMES_CONFIG_BACKEND`, plus the address and credential of Hermes's remote config backend if the profile uses it, is placed in the controller's environment; the controller's own code opens no `.env` file. With `speech.provider: elevenlabs` or `speech.stt_provider: elevenlabs`, and only after the caller check passes, it streams the caller's audio to ElevenLabs for the rest of the call (bounded by `limits.max_call_s`) and sends the text of each spoken reply (at most 1,200 characters and 12 seconds per reply; longer or slower replies are spoken locally).
- **Tested version & scope**: Tested only on Hermes v0.23.0 (stock Matrix adapter), Synapse 1.165, and LiveKit as pinned in `infra/compose.yaml`. Requires a self-hosted Synapse homeserver running `broker/` and supports 1:1 owner-only opted-in rooms.

## Licensing (MIT + AGPL-3.0 for `broker/`)

- Everything in this repository **except `broker/`** (`plugin.yaml`, `__init__.py`, `matrix_caller/`, `matrix_caller_verifier/`, `infra/`, `examples/`, `docs/`, `tests/`) is licensed under the **MIT License** — Copyright (c) 2026 Iamlel. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Everything under **`broker/`** (`native_broker.py`, `native_rtc.py`, `rtc_scope.py`) is licensed under the **GNU Affero General Public License v3.0** (see [broker/LICENSE](broker/LICENSE) and [broker/README.md](broker/README.md)) because `broker/native_broker.py` imports and subclasses Synapse internals, which are AGPL-3.0. `broker/` is deployed separately alongside Synapse and is excluded from the MIT Python package built by `pyproject.toml`.

## Testing

See [CONTRIBUTING.md](CONTRIBUTING.md).
