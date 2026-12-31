# Hermes Matrix Caller

Make and answer private, one-to-one Matrix voice calls with [Hermes Agent](https://github.com/NousResearch/hermes-agent). Start in an existing encrypted Matrix conversation and pick up the same thread by voice.

[![Hermes Agent plugin](https://img.shields.io/badge/Hermes%20Agent-plugin-536DFE)](plugin.yaml)
[![Python 3.13–3.14](https://img.shields.io/badge/python-3.13%E2%80%933.14-3776AB)](pyproject.toml)
[![License: MIT / AGPL-3.0](https://img.shields.io/badge/license-MIT%20%2F%20AGPL--3.0-blue)](#license)
![Status: experimental](https://img.shields.io/badge/status-experimental-orange)

[Install](#install) · [Usage](#usage) · [Configuration](#configuration) · [Security](#security) · [Troubleshooting](#troubleshooting)

> [!IMPORTANT]
> You need a **self-hosted Synapse homeserver** running the included RTC broker. Hosted homeservers such as `matrix.org` cannot run this setup. The tested stack is **Hermes v0.23.0** with the stock Matrix adapter, **Synapse 1.165**, and **LiveKit** as pinned in [the reference Compose stack](infra/compose.yaml).

## What it does

- Call Hermes from your Matrix room, ask Hermes to ring you, or let an approved scheduled job ring you with a result.
- Continue the existing room conversation after a spoken caller check. Tools are read-only during the call; requests that cannot be handled safely by voice are directed to text.
- Interrupt spoken replies or pause mid-thought. Speech runs locally by default; ElevenLabs is optional and only handles in-call speech after caller verification.
- Optionally use a call as a briefing. After you hang up, Hermes can carry out the tasks in the typed thread under its normal tool and approval rules.

Calls are for one enrolled owner and one bot. Group calls and provider-driven speech-to-speech are out of scope.

### Client compatibility

| Client | Status | Notes |
| --- | --- | --- |
| Element X for iOS | Verified | Native MatrixRTC room-state calls. |
| Element Web (`app.element.io`) | Verified | Browser client; it still connects to your self-hosted homeserver. |
| Element Desktop | Untested | Do not assume Element Web verification covers Desktop. |

## Install

1. **Prepare the homeserver and room.** Follow the [Synapse, LiveKit, and UDP relay guide](infra/README.md). Start with one private, invite-only, non-federating encrypted room containing only the owner and bot. Verify encrypted text in that room first, and cross-sign every owner device you plan to use.
2. **Install the gateway plugin without enabling it yet.** Review the install scan before proceeding; the documented install does not require a scanner override on the tested Hermes version.

   ```sh
   hermes plugins install Iamlel/hermes-matrix-caller --no-enable
   ```

3. **Install the controller in a separate virtual environment.** Run this from a checkout of this repository at the same commit as the installed plugin. Replace `/path/to/hermes-agent` with the local Hermes checkout your gateway runs; Hermes is not installed from PyPI. Keeping a separate environment avoids changing the gateway's dependencies.

   ```sh
   controller_venv="$HOME/.local/share/matrix-caller/venv"
   python3.14 -m venv "$controller_venv"
   "$controller_venv"/bin/pip install -e /path/to/hermes-agent
   "$controller_venv"/bin/pip install ".[native,vosk]"
   ```

   If you opt into ElevenLabs, install `.[native,vosk,elevenlabs]` instead. See [dependency ranges](docs/PACKAGING.md#dependency-ranges).

4. **Configure the same Hermes profile for both processes.** Adapt the [example config](examples/config.example.yaml) using the [configuration guide](docs/CONFIGURATION.md). Set up the controller's [separate Matrix device and service environment](docs/CONTROLLER.md) and supply the [local speech assets](docs/SPEECH.md#local-speech-assets). The example leaves ringing, inbound calling, and the opted-in room disabled; enable only the modes you intend to use.
5. **Enable the plugin and check before starting calls.** In the target profile, run `hermes plugins enable matrix-caller`. Restart its gateway to load the plugin. With the [controller environment](#controller-environment) set, run `matrix-caller-controller check` from the controller venv. Once it passes, start `matrix-caller-controller run` with the same environment. The check is offline; it does not test live signaling or audio.

### Controller environment

Copy only the text gateway's nonsecret settings: `MATRIX_DEVICE_ID` (required and distinct from the RTC device), `MATRIX_ALLOWED_ROOMS`, `MATRIX_ALLOWED_USERS`, `MATRIX_E2EE_MODE`, and `MATRIX_CALL_MEDIA_ROOMS` (legacy mode only). Do not copy `MATRIX_ACCESS_TOKEN`. Use a [separate controller secrets file](docs/CONTROLLER.md#environment-and-service) (mode `0600`), not `config.yaml` or the gateway's `.env`.

**Caller-check rule lookup.** For `mental_math` in `env` mode, `auth.rule_env` names the private rule (`MATRIX_CALLER_AUTH_RULE` by default). With Hermes present, the controller asks `agent.secret_scope.get_secret`, refuses to start if the lookup fails or yields no rule, and never falls back to a direct environment or file read. Only a standalone lookup with no Hermes `agent` package reads the explicitly supplied environment directly. Loopback `demo` mode and `auth.verifier: none` never look up a rule.

**ElevenLabs key lookup.** With cloud speech enabled, the controller uses the same scoped lookup for `ELEVENLABS_API_KEY`; a missing, invalid, or refused key keeps speech local. The old files `speech/elevenlabs-key` and `speech/elevenlabs.key` are no longer read. [Migrate privately](docs/CONTROLLER.md#elevenlabs-key-migration) without putting the key in shell history or logs.

## Usage

| To… | Do this |
| --- | --- |
| Call Hermes | Start a MatrixRTC call in the eligible room with `ring.inbound: true`. The room needs an existing Hermes conversation. |
| Have Hermes call you | With `ring.enabled: true`, type **“Call me to talk through that result.”** in the opted-in room. `call_me_matrix` queues the call and returns a call ID; `call_status` checks it from the originating conversation. Without bot-first ringing, the tool queues a rendezvous for you to start in Matrix. |
| Get a call when a job finishes | Configure an explicit `cron_routes` entry for that Hermes job and its existing thread in an opted-in room. See [scheduled calls](docs/CONFIGURATION.md#scheduled-calls). |

## Configuration

These settings go under `plugins.entries.matrix-caller.settings`. The [manifest](plugin.yaml) and [configuration guide](docs/CONFIGURATION.md) cover the full structure.

| Setting | What it controls |
| --- | --- |
| `recipients`, `default_recipient`, `rtc` | Enrolled owner, room assignment, homeserver, and LiveKit endpoint. |
| `eligible_rooms`, `auto_rooms` | Exact room opt-ins. `auto_rooms` is off by default and, when enabled, extends **inbound calls only**. |
| `ring.enabled`, `ring.inbound`, `cron_routes` | Bot-first rings, owner-started calls, and per-job approval. Ringing and inbound calling are off by default. |
| `auth` | Configure `mental_math` for live calls. With the default `verifier: none`, calls fail closed before private context opens. |
| `speech` | Local runtime paths, optional ElevenLabs, [streaming, turn-taking, acknowledgements, and greetings](docs/SPEECH.md). |
| `handoff.enabled` | Briefing mode, off by default. Read the [handoff risks](docs/CONFIGURATION.md#briefing-calls) first. |

## How it works

```mermaid
flowchart LR
    Gateway[Hermes gateway plugin] --- Store[(Profile call store)]
    Store --- Controller[Voice controller]
    Controller ---|Bound conversation| Gateway
    Controller ---|Matrix signaling| Broker[Synapse RTC broker]
    Broker ---|Admission| SFU[LiveKit]
    Controller ---|Audio| SFU
    Client[Owner's Matrix client] ---|Audio| SFU
```

The gateway plugin queues requests and enforces the voice policy; it never joins calls or loads the caller-check rule. The controller runs alongside it with its own Matrix device session and encryption store. The Synapse broker checks room and device trust and controls LiveKit admission.

## Security

- Calls stay in the originating conversation. The broker checks the room roster, encryption, invitation and federation settings, the owner's cross-signed device, and the bot's pinned device and session. Automatic rooms add restrictions for pending third-party invites or knocks; they do not widen text access, ringing, or scheduled calls.
- The spoken check runs locally by default on **all** calls before private context opens. `auth.skip_for_owner_calls` is off by default. Turning it on can leave possession of the trusted owner device as the only factor on qualifying inbound calls; the controller cannot verify the phone's lock state. Bot rings and rendezvous still require the check, and a ring, rendezvous, or failed check can require verification on later inbound calls. See [the exact skip rules](docs/CONFIGURATION.md#skipping-the-check-on-calls-you-start).
- The read-only voice policy applies while the call is live **or a voice admission is pending**. It blocks destructive actions, shell, code and browser execution, sending or posting as the user, spending, account or security changes, and sensitive disclosures. Briefing handoff runs separately after hangup with normal typed-thread permissions and approvals; speech from bystanders can become part of that handoff.

### What the controller reads and sends

The controller uses its own device credentials and reads the Hermes session routing index for inbound calls. Its code does not open the gateway's `.env`, but the Hermes config loader it calls parses profile environment files to select the config backend. Optional ElevenLabs STT sends caller audio after verification; optional ElevenLabs TTS sends guarded reply text. See [data access, provider limits, and Hermes internals](docs/CONTROLLER.md#what-the-controller-reads-and-sends) before deploying or upgrading.

Report vulnerabilities privately using [SECURITY.md](SECURITY.md).

## Troubleshooting

| Symptom | Check first |
| --- | --- |
| `check` refuses to start | Verify the target profile, different text and RTC devices, matching room assignments, local speech assets, and [secret lookup](#controller-environment). |
| Element X stays on “Connecting…” | The room must allow `org.matrix.msc3401.call.member` at power level `0`. See [room setup](docs/CONFIGURATION.md#call-room-requirements). |
| A call connects but has no audio | Confirm that the host [UDP media relay is running](infra/README.md#4-start-the-udp-media-relay). |
| Matrix and RTC routes return `502` after Synapse is recreated | [Reload nginx](infra/README.md#3-start-stack--reload-nginx-after-synapse-recreates) so it resolves Synapse's new container address. |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for offline tests and [packaging notes](docs/PACKAGING.md) for the Python distribution and dependency constraints.

## License

[MIT](LICENSE) for the plugin, controller, and the rest of the repository outside `broker/`. The separately deployed [Synapse broker](broker/README.md) is [AGPL-3.0](broker/LICENSE) and is not included in the MIT Python distribution. See [NOTICE](NOTICE).
