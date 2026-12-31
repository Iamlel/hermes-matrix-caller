# hermes-matrix-caller (v0.1 experimental)

> **Status: v0.1 experimental.** Tested only with Hermes v0.23.0, Synapse 1.165, and LiveKit as pinned in `infra/compose.yaml`. Requires a self-hosted Synapse homeserver running the included `broker/` module — **cannot be used with a hosted homeserver** (such as `matrix.org`).

A Hermes plugin and companion voice controller for **owner-only, 1:1 authenticated MatrixRTC voice calls** in explicitly opted-in private encrypted Matrix rooms.

- **Gateway plugin** (`plugin.yaml`, `__init__.py`, `matrix_caller/plugin.py`): registers `call_me_matrix` and `call_status` tools plus five thread-lifecycle/policy hooks (`pre_tool_call`, `pre_llm_call`, `post_compaction`, `on_session_reset`, `on_session_delete`). It writes durable call requests into the profile store and enforces the read-only voice capability fence; it never joins Matrix calls or loads the caller-check rule.
- **Voice controller** (`matrix-caller-controller` / `matrix_caller/service.py`): runs beside the Hermes gateway on the same profile, in its own virtual environment, using its **own** Matrix device session and Olm store (never the text gateway's device). Its own code never opens the Hermes profile `.env` and never uses the text gateway's access token. Hermes's config loader, which it calls, does parse the profile `.env` to choose the config backend (see "What the controller reads and sends" below). Serves bot-initiated rings (`ring`), rendezvous calls, and owner-initiated inbound calls (`inbound`) across one or more opted-in rooms.
- **Synapse RTC broker** (`broker/`, AGPL-3.0): enforces per-room admission invariants, MSC4153 cross-signing trust for owner devices, single-use OpenID exchange, and LiveKit JWT/WebSocket admission.

Scope is intentionally **1:1 owner-only** in explicitly opted-in rooms (by exact room ID). Multi-person rooms and realtime voice APIs are out of scope.

## Security Model

- **Owner-only, opt-in per exact room ID (with optional `auto_rooms`)**: by default, every opted-in room must appear in `eligible_rooms` (enabled), `MATRIX_ALLOWED_ROOMS`, and `room.json` (`version: 2` for one room, `version: 3` for multiple rooms). Optional `auto_rooms: true` (with `room.json` `version: 4`) also admits owner-initiated inbound calls in any unlisted room that passes the exact same live checks at call time (exact joined members `{owner, bot}` with no pending-invited third user, `m.federate: false`, `join_rule: invite`, `m.megolm.v1.aes-sha2`, cross-signed owner device, and pinned bot device). Scheduled cron routes and bot-first rings stay strictly limited to `eligible_rooms`.
- **Caller verification before any private context**: by default (`auth.skip_for_owner_calls: false`), every call (outbound or inbound) must pass the mental-math challenge (`matrix_caller_verifier`; the rule is the private secret named by `auth.rule_env`, resolved through Hermes's `get_secret` as described under "Caller-check rule lookup", never written to config files). Without a configured non-demo verifier (`auth.verifier: none`), every call fails closed as `auth_failed`. Setting `auth.skip_for_owner_calls: true` (requires a configured verifier, rejected with `auth.verifier: none`) skips the spoken check **only** on calls the owner starts (`inbound`), and after any claimed bot ring, rendezvous call, or `auth_failed` call keeps the verifier on until a call passes it (see "Skipping the check on calls you start" below). Trade-off: for calls the owner starts when skipping is active, holding his unlocked, cross-signed device is the only factor.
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

This provides the `matrix-caller-controller` CLI (`check`, `run`, `render-acks`, `release-fence`). The extras have bounded version ranges; see [docs/PACKAGING.md](docs/PACKAGING.md#dependency-ranges) for the reasons and the tested versions.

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

## Choosing call rooms

### Explicit room list (default: one room)

A fresh install only places and accepts calls in the rooms listed explicitly in `eligible_rooms` (by default, the single owner DM room) and mirrored in `room.json` (`version: 2` for one room, `version: 3` for multiple rooms). With `auto_rooms` omitted or `false`, no unlisted room is ever watched or admitted by the controller or the Synapse broker.

### Optional automatic call rooms (`auto_rooms`)

Set `auto_rooms: true` (requires `ring.inbound: true`, enforced at config load) in `config.yaml` and use `room.json` `version: 4` to also accept **owner-initiated inbound calls** in any unlisted room the bot is joined to that, live at call time, passes every check a listed room passes:

- Joined members are **exactly `{owner, bot}`**, and for **unlisted auto rooms** (any room that is not an enabled listed room) **no third user has a pending invite (or knock)** (`m.room.member` with `membership: invite` or `knock` is refused; enabled listed rooms keep the existing explicit-list behaviour).
- Room encryption is `m.room.encryption` with `algorithm: m.megolm.v1.aes-sha2`.
- Room join rule is `join_rule: invite` (public and knock rooms are refused).
- Room federation is disabled (`m.federate: false` in `m.room.create`).
- Owner device is cross-signed under the pinned master key (`master -> self_signing -> device`), and the bot device matches its strict device + token pin.

Auto rooms do **not** depend on Matrix Utils or `/newroom` (there is no shared room list). Every check runs live against Matrix / Synapse state; if a room stops qualifying (someone joins or is invited, encryption turns off, or join rules change), it is refused at the next check and any active SFU ticket is evicted. Non-qualifying rooms (such as group rooms) are skipped independently without blocking qualifying rooms or causing a watcher refusal loop. On each OpenID request, the broker scans up to **256** shared unlisted rooms (in room-ID order, checking cheap create/join-rule/encryption state first); any unlisted rooms beyond 256 are skipped fail-closed and logged as `Native RTC unlisted room scan capped (skipped=N)`.

**What `auto_rooms` does NOT widen:**
- **Who can call & which devices**: still only the pinned owner (cross-signed device) and pinned bot device.
- **Ring budget & caller verification**: unchanged; `auto_rooms` does not relax caller verification (whether `auth.skip_for_owner_calls` is off or on is configured separately under `auth`), and context scope stays `origin_room` (the room the call happened in).
- **Scheduled cron routes and bot-first rings**: stay **strictly limited to `eligible_rooms`**. Cron routes and `call_me_matrix` bot-first rings always reject unlisted rooms even when `auto_rooms: true`.
- **Where Hermes replies to text**: `MATRIX_ALLOWED_ROOMS` only affects where Hermes's text gateway replies to text. The controller's env copy of `MATRIX_ALLOWED_ROOMS` is checked only at startup against the explicit `eligible_rooms` list (proving text-gateway separation); it is **not** required to list auto rooms for calls to be admitted. (Note: an inbound call attaches to that room's `origin_room` conversation in Hermes's read-only `sessions/sessions.json` index, so the room still needs an existing Hermes session there.)
- **Call power level still required**: every room where you start a call — listed or auto — must allow `org.matrix.msc3401.call.member` at power level `0` (`power_level_content_override: {"invite": 50, "events": {"org.matrix.msc3401.call.member": 0}}`), or Element X will hang on "Connecting...".

**Exact `config.yaml` setting:**

```yaml
plugins:
  entries:
    matrix-caller:
      settings:
        eligible_rooms:
          - room_id: "!primary-dm:example.org"
            enabled: true
        auto_rooms: true
        ring:
          enabled: true
          inbound: true
```

**Exact `room.json` version 4 example** (version 3 plus `"auto_rooms": true`):

```json
{
  "version": 4,
  "rooms": ["!primary-dm:example.org"],
  "auto_rooms": true,
  "bot": {"user_id": "@bot:example.org", "device_id": "BOTDEV"},
  "owner": {"user_id": "@owner:example.org", "master_key": "<43-char-unpadded-base64-ed25519-pubkey>"}
}
```

**How to turn `auto_rooms` off:**

1. Set `auto_rooms: false` (or remove the key) in `~/.hermes/config.yaml` and restart `matrix-caller-controller`.
2. Switch `room.json` back to `"version": 3` (removing `"auto_rooms": true`), recreate `synapse` and `rtc-scope`, and reload nginx (`docker compose -f infra/compose.yaml -f infra/compose.native.yaml --profile rtc exec proxy nginx -s reload`).

## Skipping the check on calls you start

`auth.skip_for_owner_calls` is **off by default** (`false`, strict boolean). When enabled, calls **you start yourself** (`direction == "inbound"`, created only by the inbound watcher after passing the exact `{owner, bot}` room, E2EE, invite-only, non-federating, and cross-signed owner device checks) skip the spoken mental-math challenge and announce/digit prompts, play the `verified` clip if present, and go straight to the conversation (logging `rtc_auth stage=verify outcome=skipped reason=owner_call`).

**Exact `config.yaml` setting:**

```yaml
plugins:
  entries:
    matrix-caller:
      settings:
        ring:
          inbound: true
        auth:
          verifier: mental_math
          mode: env
          rule_env: MATRIX_CALLER_AUTH_RULE
          inputs: {a: 2, b: 2}
          answer_digits: [2, 3]
          max_attempts: 3
          skip_for_owner_calls: true
```

- **Requires a configured verifier**: `auth.skip_for_owner_calls: true` is rejected at config load with `auth.verifier: none` (a verifier is needed to clear the verify-once state below).
- **Bot rings and rendezvous calls still ask**: bot-first rings (`ring`), scheduled cron calls, and `call_me_matrix` rendezvous calls (`rendezvous`) always run the verifier and fail closed on a wrong answer.
- **Verify once after any ring or failed check (and why)**: a locked phone (for example iOS CallKit) can answer a bot ring without being unlocked. If that phone joins late after the bot stops ringing, or stays in the call and later drops and re-joins, the inbound watcher could see the join as `inbound`. To prevent a locked phone from skipping the check, after **any** claimed bot ring, rendezvous call, or `auth_failed` call, the controller durably records in `calls.db` (surviving restarts and reconciled on startup against past rings, rendezvous calls, and failed checks on upgrade; an unreadable store fails closed to running the verifier) that the verifier stays **on** for owner-started calls until a later owner-started call genuinely **passes** the verifier (`rtc_auth stage=verify outcome=not_skipped reason=recent_ring` or `recent_auth_failure`). Neither a skipped call nor a ring/rendezvous call passing its own check clears this state. Hanging up during the `verified` clip on a skipped call ends as `cancelled` (not `auth_failed`), so an accidental hangup does not trigger a check on the next call.
- **Trade-off**: for calls the owner starts when skipping is active, **holding his unlocked, cross-signed device is the only factor** — there is no spoken knowledge challenge before voice context opens (comparable to texting Hermes from the same unlocked device). Everything after the grant (`origin_room` context scope, read-only voice tool fence, speech guard, realtime voice, summary, and grant revocation/teardown) is unchanged, and the model is told honestly that the spoken check was skipped for a call from the owner's verified device.

## Turn-taking

Natural turn-taking and speech-confirmed barge-in are enabled by default and tuned under `speech.turns`:

- **Speech-confirmed barge-in (pause, then confirm)**: `EnergyVAD` tracks an adaptive ambient noise floor (slow EMA over non-speech frames, including during playback). Barge-in onset requires energy above `max(barge_abs_min_rms, floor * barge_floor_ratio)` sustained for `barge_min_speech_ms` (default `400` ms) with at least ~60% loud frames across bridged short dips (up to 120 ms). At onset, playback **pauses** at the exact frame (keeping buffered realtime audio without re-requesting) and stops only if STT reports at least `barge_min_words` (default `2`) non-acknowledgement words (ElevenLabs `partial_transcript`, Vosk partial result, or committed finals within a 2 s window) within `barge_confirm_s` (default `1.2` s). If unconfirmed, playback resumes at the exact paused frame (zero replayed or skipped frames) and logs `rtc_turns barge=false_alarm`; steady noise and two consecutive false alarms raise the learned floor so repeated noise stops pausing. A partial with `barge_min_words` non-acknowledgement words can also cut without a prior pause when recent voice energy above the adaptive floor was heard within the last ~1 s (`source=partial pause_ms=0`); if no committed final follows within 3 s, the re-guarded remainder resumes automatically (`rtc_turns barge=partial_no_final_resume`).
- **Ignored words**: fillers (`um`, `uh`, `er`, `erm`, `ah`, `hmm`, `mm`, `mhm`, `mm-hmm`, `uh-huh`, etc.) and bracketed or parenthesised sound labels (closed or unclosed, e.g. `(background noise`, `[music]`) never count as words for barge-in or generation holds. Short acknowledgements (`yeah`, `yes`, `okay`, `ok`, `right`, `sure`, `gotcha`, `cool`, `alright`, `aha`) are excluded from cutting playback while still working as normal spoken answers (e.g. `"Okay"`). During greeting generation, short greeting/check phrases (`hello`, `hi`, `hey`, `can you hear me`, `you there`) let the greeting play instead of dropping it.
- **Wait for the owner to finish**: ElevenLabs realtime STT defaults to `vad_silence_threshold_secs: 0.8`. On the controller side, committed finals wait `turn_grace_s` (default `0.7` s, for ~1.5 s total silence) to merge consecutive finals into one turn, extending to `turn_grace_hesitant_s` (default `1.4` s, for ~2.2 s total silence) when text ends in a hesitation (`...`, comma, or a filler/connector such as "um", "uh", "like", "and", "so", "but", "because"), and waiting `vad_silence_threshold_secs + 0.6 s` (default `1.4` s) while word-bearing partials are newer than the last final. Voice onsets and partials restart grace, capped at `turn_max_wait_s` (default `4.0` s) without partials, or up to a fixed `30 s` absolute safety cap while real-word partials keep arriving (always giving the last committed final its grace). If the owner starts talking while Hermes is generating a reply (including the opening greeting), the reply is held (also up to the fixed `30 s` safety cap while real-word partials arrive) until they finish: filler-only speech (and short greeting checks during the opener) lets the reply play; real new words drop the stale reply unheard, note that in `voice_context`, and submit the merged turn once through the existing admission ledger (one turn in flight at a time).
- **Never lose the place**: when a reply (including a greeting) is cut by a confirmed barge-in, the already-guarded unspoken remainder is kept in call memory only (never persisted or logged, cleared at call end) and a short bounded note is included in `voice_context` (surviving one intermediate turn until asked to continue or two uninterrupted turns, re-checked by `InfoPolicy` before inclusion and re-guarded before any speech) so Hermes can continue if asked.
- **Realtime off vs. on**: when `speech.realtime` is `"off"`, the streaming TTS/STT pipeline is untouched, while the shared VAD/barge-in confirmation, endpointing/turn-assembly, generation-time hold, place retention, and speech-guard improvements apply equally to both modes.
- **Known turn-taking limitations**:
  - A mid-reply TTS provider failure (`SpeechTruncated`) is still reported to Hermes as an interruption and its unspoken remainder is not resumed.
  - If words added while Hermes is generating trigger the sensitive-request filter (`InfoPolicy.classify_request`), the entire merged turn is redirected to the typed thread and the finished answer to the first part is dropped.

All `speech.turns` settings (strict types and validated ranges; defaults are the active behaviour):

| Setting | Default | Range | Purpose |
|---|---|---|---|
| `barge_abs_min_rms` | `700.0` | `50.0`–`20000.0` | Absolute minimum RMS energy floor for barge-in onset |
| `barge_floor_ratio` | `2.5` | `1.1`–`20.0` | Multiplier above the adaptive noise floor required for onset |
| `barge_floor_alpha` | `0.02` | `0.001`–`0.5` | Slow EMA smoothing factor for tracking ambient non-speech RMS |
| `barge_min_speech_ms` | `400` | `40`–`3000` | Sustained above-threshold duration (ms) to pause playback |
| `barge_confirm_s` | `1.2` | `0.1`–`5.0` | Window (s) to confirm barge-in with real STT words before resuming |
| `barge_min_words` | `2` | `1`–`10` | Minimum non-acknowledgement words required to confirm barge-in |
| `vad_silence_threshold_secs` | `0.8` | `0.3`–`3.0` | ElevenLabs realtime STT server-side VAD silence threshold (s) |
| `turn_grace_s` | `0.7` | `0.0`–`5.0` | Controller grace wait (s) after a committed final before submitting |
| `turn_grace_hesitant_s` | `1.4` | `0.0`–`10.0` | Extended grace wait (s) for hesitant endings (`>= turn_grace_s`) |
| `turn_max_wait_s` | `4.0` | `0.0`–`20.0` | Cap (s) on turn-assembly wait without live partials (`>= turn_grace_hesitant_s`; live real-word partials and held replies use a fixed `30 s` safety cap) |

## Acknowledgements

Short spoken acknowledgements (a fixed neutral set: `"Mm."`, `"Mhm."`, `"Okay."`, `"Right."`, `"Got it."`, `"Hmm, one sec."`) can fill the pause while Hermes is generating a reply so the caller does not hear dead air. They are **off by default** (`speech.acks.enabled: false`), play only post-auth on real owner turns (never on the greeting or policy redirects) when no reply has started after `delay_ms`, play at most once per turn with at least `min_gap_turns` between acked turns and no back-to-back clip repeats, skip if the reply is ready or the owner is speaking, and behave as normal interruptible playback without ever counting as a reply, entering Hermes history or `voice_context`, or setting `interrupted`.

**Rendering clips once:**

```bash
matrix-caller-controller render-acks          # renders missing clips only (ElevenLabs if configured, else eSpeak)
matrix-caller-controller render-acks --local  # force local eSpeak NG (never looks up a key or contacts ElevenLabs)
matrix-caller-controller render-acks --force  # re-render and overwrite all WAV files
```

`render-acks` renders only missing or invalid (loader-rejected) clips by default (`--force` re-renders all), trims leading/trailing silence, RMS-normalises loudness to conversational TTS level, writes `0600` WAV files into `speech.acks.dir` (`0700`) for all acknowledgement (`ack_0.wav`–`ack_5.wav`), greeting (`greet_0.wav`–`greet_4.wav`), and hold (`hold_0.wav`) clips in one run, warns if any rendered clip exceeds `0.8 s`, retries once and refuses (without writing) any clip over `1.2 s`, reports per-clip failures without aborting the rest (exiting non-zero if any failed), and prints only file names and durations/status. **`render-acks` is the only command that contacts ElevenLabs for local clips** (sending only the fixed neutral phrases once); live calls load the known clips (up to `1.2 s` each) once at startup from disk and never contact any provider for them. **Restart `matrix-caller-controller` after running `render-acks`** (or editing clip files) so the running controller picks up the clips. Missing or unreadable clips are skipped individually, and if no usable clip remains, acknowledgements are silently disabled with one metadata-only log line (`rtc_turns ack=disabled reason=...`) and never break a call.

**Rollback note:** older versions of `matrix-caller` reject `speech.acks` as an unknown config key; remove the `speech.acks` block from `config.yaml` before rolling back to an older release.

| Setting (`speech.acks`) | Default | Range / Type | Purpose |
|---|---|---|---|
| `enabled` | `false` | `bool` | Enable local spoken acknowledgements while Hermes thinks |
| `dir` | `speech/acks` | relative path | Directory inside the profile home holding rendered ack/greeting WAVs |
| `delay_ms` | `700` | `200`–`3000` (int) | Wait (ms) after turn submission before playing an ack |
| `min_gap_turns` | `1` | `0`–`5` (int) | Minimum non-acked owner turns required between acked turns |

## Instant greetings

Set `speech.greetings.enabled: true` (off by default: `false`; strict boolean) to replace the slow model opener turn on owner-started calls with an instant local greeting clip in Hermes's voice:

```yaml
plugins:
  entries:
    matrix-caller:
      settings:
        speech:
          greetings:
            enabled: true
```

- **Owner-started calls** (`inbound`, with no `result_summary` or `opening_message`): after the caller check (or owner-skip) and the post-auth guard (`call.open_at`) pass, the controller plays one randomly chosen short local clip (`greet_0.wav`–`greet_4.wav`: `"Go ahead."`, `"What's up?"`, `"I'm listening."`, `"Yeah?"`, `"I'm here."`) and skips the model opener turn completely (no `open_` submission, no admission, nothing posted to the chat). If the owner has already started speaking, the clip is skipped. The in-call system note (`pre_llm_call`) tells Hermes a short greeting was already played so it answers directly instead of greeting again.
- **Hermes-started calls** (`ring`, `rendezvous`, or any call with `result_summary` or `opening_message`): after auth and `call.open_at`, the controller plays a short local hold clip (`hold_0.wav`: `"Hey, one sec."`, skipped if the owner is already speaking) and then runs the existing model opener turn to deliver the actual news. If that opener reply is never spoken (owner barged in or call ended before speech), it is recorded as unheard (`spoken_chars=0`) and explicitly marked `(not spoken)` in the follow-up context/thread summary so it does not sit in the thread looking as if it was spoken.
- **Fail-soft fallback**: greeting and hold clips are stored beside ack clips in `speech.acks.dir` and loaded once at startup. If the directory or clip set for a call kind is missing or invalid, the controller logs one metadata-only warning (`rtc_turns greeting=...`) and falls back to the base model opener behaviour for that call kind without breaking the call.
- **Re-rendering clips**: `matrix-caller-controller render-acks` renders any missing `ack_*`, `greet_*`, and `hold_*` clips into `speech.acks.dir` without overwriting existing files (pass `--force` to re-render all, and `--local` to force local eSpeak NG). Restart both `matrix-caller-controller` (to load the clips and config) and the Hermes gateway (so `pre_llm_call` reflects `speech.greetings.enabled`).
- **Rollback note**: older versions of `matrix-caller` reject `speech.greetings` as an unknown config key; remove the `speech.greetings` block from `config.yaml` before rolling back to an older release.

## Briefing calls

Set `handoff.enabled: true` (off by default: `false`) to treat voice calls as briefings: talk through tasks by voice, hang up, and have Hermes immediately execute the work in the typed thread.

```yaml
plugins:
  entries:
    matrix-caller:
      settings:
        handoff:
          enabled: true
```

- **During the call**: tool permissions are completely unchanged (the read-only voice fence remains enforced by `pre_tool_call` on every voice turn). The in-call turn note (`pre_llm_call`) tells Hermes that tools are limited during the call, to gather the owner's tasks (noting anything needing blocked tools as a task for after hangup), ask short clarifying questions, briefly confirm the task list before hangup, say the work starts after the call, and report back by message when done (calling back only if explicitly asked).
- **After hangup**: for calls that reached `active` with at least one delivered or unconfirmed owner turn and ended normally (`completed` or `max_duration`), the controller waits (bounded up to `120 s` with exponential backoff `0.2 s` → `5 s`, reconciling any saved receipts) until the call is terminal **and** every voice admission for the thread is closed so `voice_fence()` returns `None`, then re-verifies that the call room roster is still strictly `{owner, bot}` (fail-closed). It then submits one fixed-text automated handoff message as a normal (non-admission, non-`voice-live`, non-`finite`) owner-thread message instructing Hermes to:
  1. post a short numbered task list of what the owner asked for on the call (only from what the owner said, never from opener or quoted job data — or say there were no tasks),
  2. carry out those tasks right away with its normal tools and interactive approval flow in the typed thread (or, if owner words were heard but cut off before delivery at hangup, **wait for the owner's OK in the thread** before doing any work), and
  3. report the result in the thread by message when done — placing a follow-up call (`call_me_matrix` with a short `result_summary`) **only** if the owner explicitly asked to be called back. If any requests were redirected to text during the call, the handoff also instructs Hermes to ask the owner to type those requests in the thread.
- **Fail-closed fallback**: security stops and mid-call failures (room change, second device or replaced/expired membership, lost sync, microphone failure, SFU reconnect/disconnect, audio overload, recognizer error or clean stream end, empty end detail), a failed pre-handoff room roster re-check (including pending third-party invites or knocks in any room, listed or unlisted), an unsupported bridge, or any voice admission staying pending past the bound do **not** send an unfenced handoff; the controller falls back to the fenced counts-only summary. Calls with zero delivered owner turns or non-normal outcomes (`failed`, `cancelled`, `auth_failed`, `missed`, `declined`, `thread_revoked`) never trigger a handoff. Transient `BridgeRefused` errors on handoff submission retry with exponential backoff for up to ~30 s (re-running fence and room checks on each attempt) before logging `rtc_handoff outcome=lost` and sending the counts-only summary; `BridgeUnconfirmed` is never retried and never followed by a fenced summary.
- **Restart both processes**: both the Hermes gateway (plugin) and `matrix-caller-controller` read `handoff.enabled` at startup — restart **both** after turning `handoff.enabled` on or off so the in-call briefing notes and post-hangup handoff stay in sync.
- **Security risks to understand before enabling**:
  - Anything spoken on the call — **including by bystanders near the microphone** — enters the conversation and can later run with Hermes's full typed-thread tools after hangup (subject to Hermes's normal interactive approval flow in the thread).
  - When combined with `auth.skip_for_owner_calls: true`, holding the owner's unlocked, cross-signed phone is the **only** factor protecting post-hangup tool execution on owner-started calls.
- **Rollback note**: older versions of `matrix-caller` reject `handoff` as an unknown config key and will refuse to start; remove the `handoff` block from `config.yaml` before rolling back to an older release.
- **Default off**: with `handoff.enabled` omitted or `false`, both in-call notes and post-hangup counts-only summaries are byte-identical to prior releases.

## Configuration Reference

See [plugin.yaml](plugin.yaml) for the full schema and [examples/config.example.yaml](examples/config.example.yaml) for a complete `example.org` template. Summary of `plugins.entries.matrix-caller.settings`:

- `recipients` / `default_recipient`: enrolled owner MXID, primary room ID, `rtc_mode: native`, and either `owner_master_key` (43-char unpadded base64 Ed25519 master key for `room.json` v2/v3/v4) or `device_id` (legacy v1, mutually exclusive).
- `eligible_rooms`: list of `{room_id, enabled}` entries for opt-in calling by exact room ID. Every enabled room must also appear in the text gateway's `MATRIX_ALLOWED_ROOMS` (copied into the controller environment, see above) and in `room.json`.
- `auto_rooms`: boolean (default `false`). When `true` (requires `ring.inbound: true` and `room.json` v4 with `"auto_rooms": true`), also allows owner-initiated inbound calls in any unlisted room that passes the full live 1:1 private Megolm checks, including refusing pending third-party invites/knocks on unlisted rooms (up to 256 shared unlisted rooms scanned per broker OpenID request; see "Choosing call rooms" above). Cron routes and bot-first rings stay limited to `eligible_rooms`.
- `ring`: durable bot-first ringing (`enabled`, `request_ttl_s`, `max_per_hour`, `max_per_day`, `decline_cooldown_s`) and owner-initiated calling (`inbound: true`).
- `handoff`: optional post-call briefing handoff (`enabled` boolean, default `false`; see "Briefing calls" above).
- `rtc`: `server_name`, `origin` (`https://...`), `sfu_url` (`wss://.../livekit/sfu`), `assignment_file` (relative to the Hermes profile home, e.g. `rtc-native/room.json`).
- `auth`: `verifier: mental_math` (or `none`), `mode: env`, `rule_env: MATRIX_CALLER_AUTH_RULE` (the secret's name; see "Caller-check rule lookup" above), `inputs`, `answer_digits`, `max_attempts`, and optional `skip_for_owner_calls` (strict boolean, default `false`; requires a configured verifier, not `none`). Never put the rule itself in `config.yaml`. See "Skipping the check on calls you start" above for exact scope, the durable verify-once-after-ring-or-failure rule, and the single-factor trade-off.
- `speech`:
  - Local runtime directories (relative to profile home): `prompt_pack_dir`, `vosk_model_dir`, `espeak_root`.
  - **You supply the local speech runtime.** `espeak_root` must hold an eSpeak NG install tree with `usr/bin/espeak-ng` and `usr/lib/x86_64-linux-gnu/espeak-ng-data` (the controller runs that binary as a child process with a fixed argument list); `vosk_model_dir` must hold a Vosk model; `prompt_pack_dir` must hold the pre-rendered WAV clips listed in `matrix_caller/speech/base.py` (`PromptPack.REQUIRED`). The `vosk` Python package, including its native library, comes from PyPI through the `vosk` extra (`>=0.3.45,<0.4`). This repository ships no binaries or models, does not download, build or pin eSpeak NG, a Vosk model or the clips, and names no source or checksum for them: obtain them from sources you trust. No command here renders the clips (`speech/espeak_local.py` has an unwired `prepare_prompts` helper).
  - Optional post-auth cloud speech: `provider: elevenlabs` (requires `voice_id`) for post-auth TTS and/or `stt_provider: elevenlabs` (optional `language_code`) for post-auth STT. The API key comes only from `ELEVENLABS_API_KEY` through Hermes's secret route (see "ElevenLabs key lookup" above; old key files are no longer read). Any missing/invalid key, network error, timeout, or quota failure **fails open to local eSpeak/Vosk** with a fixed metadata-only log code. Pre-auth digit recognition always stays local.
  - Experimental, opt-in low-latency speech: `realtime: "on"` (default `"off"`). Uses the same configured providers and key; it adds no vendor and no dependency. After the whole Hermes reply has passed the speech guard, it is synthesized sentence by sentence and played as audio arrives, instead of after the whole reply has been synthesized. A caller barge-in, hangup, cancel or thread revoke stops the provider stream. Look-ahead is bounded (2 s of audio). A provider fault before any audio re-speaks the reply locally. A fault after audio stops the reply (no replay) and records it as interrupted. A cloud recognizer gets a non-blocking, bounded feed so network sends do not block the audio loop during normal streaming (switching to local recognition after a backlog overflow still awaits closing the provider socket, so a fully stalled uplink can still stall the audio loop or fail the call). Hermes still writes every reply, and the provider never sees tools, history or context. Offline-tested only: no live provider or handset latency has been measured.
  - Natural turn-taking and barge-in tuning: optional `turns` mapping (`barge_abs_min_rms`, `barge_floor_ratio`, `barge_floor_alpha`, `barge_min_speech_ms`, `barge_confirm_s`, `barge_min_words`, `vad_silence_threshold_secs`, `turn_grace_s`, `turn_grace_hesitant_s`, `turn_max_wait_s`; see "Turn-taking" above).
  - Spoken acknowledgements while Hermes thinks: optional `acks` mapping (`enabled` default `false`, `dir` default `speech/acks`, `delay_ms` `200`–`3000`, `min_gap_turns` `0`–`5`; see "Acknowledgements" above).
  - Instant local greetings and hold clips: optional `greetings` mapping (`enabled` strict bool, default `false`; uses clips in `speech.acks.dir` rendered by `render-acks`; see "Instant greetings" above).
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
- **What the controller reads and sends**: besides its own `bot.json` session and Olm store, the controller reads, read-only, the conversation's current session ID from Hermes's `sessions/sessions.json` routing index for owner-initiated inbound calls (an internal Hermes file whose format a Hermes release can change). It reads the profile's `config.yaml` through Hermes's `load_config_readonly`. As in any Hermes process, that loader also parses the profile's `.env` and `.op.env` to choose the config backend, can initialise missing parts of the profile home (folders, a default `SOUL.md`), and can write a config backup under `backups/config/`. Only `HERMES_CONFIG_BACKEND`, plus the address and credential of Hermes's remote config backend if the profile uses it, is placed in the controller's environment; the controller's own code opens no `.env` file. With `speech.provider: elevenlabs` or `speech.stt_provider: elevenlabs`, and only after the caller check passes, it streams the caller's audio to ElevenLabs for the rest of the call (bounded by `limits.max_call_s`) and sends the text of each spoken reply: by default (`speech.realtime: "off"`), at most 1,200 characters and 12 seconds per reply (longer or slower replies are spoken locally); with `speech.realtime: "on"`, up to 4,000 characters per reply, sent sentence by sentence with per-segment timeouts of 3 seconds to first audio and 2 seconds between chunks (capped at 120 seconds of audio per reply).
- **Tested version & scope**: Tested only on Hermes v0.23.0 (stock Matrix adapter), Synapse 1.165, and LiveKit as pinned in `infra/compose.yaml`. Requires a self-hosted Synapse homeserver running `broker/` and supports 1:1 owner-only opted-in rooms.

## Licensing (MIT + AGPL-3.0 for `broker/`)

- Everything in this repository **except `broker/`** (`plugin.yaml`, `__init__.py`, `matrix_caller/`, `matrix_caller_verifier/`, `infra/`, `examples/`, `docs/`, `tests/`) is licensed under the **MIT License** — Copyright (c) 2026 Iamlel. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Everything under **`broker/`** (`native_broker.py`, `native_rtc.py`, `rtc_scope.py`) is licensed under the **GNU Affero General Public License v3.0** (see [broker/LICENSE](broker/LICENSE) and [broker/README.md](broker/README.md)) because `broker/native_broker.py` imports and subclasses Synapse internals, which are AGPL-3.0. `broker/` is deployed separately alongside Synapse and is excluded from the MIT Python package built by `pyproject.toml`.

## Testing

See [CONTRIBUTING.md](CONTRIBUTING.md).
