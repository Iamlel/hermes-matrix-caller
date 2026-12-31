# Controller setup and runtime

[Back to README](../README.md) · [Configuration](CONFIGURATION.md) · [Speech options](SPEECH.md)

Run the controller alongside the Hermes gateway as the same profile in a [separate virtual environment](../README.md#install). It needs the local Hermes checkout your gateway runs. Standalone secret lookups are useful for tests and adapters; they are not a way to run the full service without Hermes.

## Profile files

Paths are relative to the Hermes profile home:

| Path | Purpose |
| --- | --- |
| `config.yaml` | The `matrix-caller` plugin must be enabled and its settings must be present. |
| `plugin-data/matrix-caller/calls.db` | Durable call store shared by the plugin and controller. |
| `rtc.assignment_file` (for example, `rtc-native/room.json`) | Room assignment matching the broker's assignment. |
| `bot.json`, next to the assignment (mode `0600`) | The RTC bot's own Matrix session record, with `mxid`, `device`, and `token` fields. Use a separate session, not the text gateway's credentials. |
| `crypto/bot-<device>/`, next to the assignment | The controller's Olm store, separate from the text gateway's. |

Run only one controller for the profile and RTC device. Ensure the environment selects the same Hermes profile as the gateway; the controller rejects a split profile binding.

## Environment and service

Supply only the nonsecret values the text gateway uses. `MATRIX_DEVICE_ID` must be a valid, nonempty Matrix device ID different from the RTC bot's. For same-room calls, list each enabled call room in `MATRIX_ALLOWED_ROOMS`; `MATRIX_CALL_MEDIA_ROOMS` applies only to legacy dedicated-media-room mode. The controller never needs the gateway's `MATRIX_ACCESS_TOKEN`.

```ini
# ~/.config/matrix-caller/controller.env
MATRIX_DEVICE_ID=TEXTDEVICEID
MATRIX_ALLOWED_ROOMS=!dm:example.org
MATRIX_ALLOWED_USERS=@owner:example.org
MATRIX_E2EE_MODE=required
```

Put only the caller-check rule and, if using cloud speech, the ElevenLabs key in a separate file with mode `0600`. Open it in an editor; don't paste secrets into shell commands.

```ini
# ~/.config/matrix-caller/controller-secrets.env
MATRIX_CALLER_AUTH_RULE=<your private rule>
# ELEVENLABS_API_KEY=<your key>
```

For a one-off offline check without changing your shell environment:

```sh
(
  set -a
  . "$HOME/.config/matrix-caller/controller.env"
  . "$HOME/.config/matrix-caller/controller-secrets.env"
  set +a
  exec "$HOME/.local/share/matrix-caller/venv/bin/matrix-caller-controller" check
)
```

Use a shell-compatible assignment file when sourcing it; quote values containing shell metacharacters. For a systemd user service, supply both files and set the profile environment as needed to match the gateway:

```ini
[Service]
EnvironmentFile=%h/.config/matrix-caller/controller.env
EnvironmentFile=%h/.config/matrix-caller/controller-secrets.env
ExecStart=%h/.local/share/matrix-caller/venv/bin/matrix-caller-controller run
```

`check` validates configuration, files, and text/RTC separation without contacting the network. `run` serves rings, rendezvous, and inbound calls. `render-acks` prepares [optional acknowledgement, greeting, and hold clips](SPEECH.md#rendering-clips); it does not render authentication prompts. `release-fence --session-id ID` is an operator override, not a routine recovery command. Use it only after checking the typed thread and confirming that no voice work remains there.

## Secret resolution

| Secret | When looked up | What happens if unavailable |
| --- | --- | --- |
| The variable named by `auth.rule_env` (default `MATRIX_CALLER_AUTH_RULE`) | Once at startup for `auth.verifier: mental_math` in `env` mode. | `check` and `run` refuse to start. Errors report the defect and secret name, never rule material. |
| `ELEVENLABS_API_KEY` | Only when `speech.provider` or `speech.stt_provider` is `elevenlabs`. | Speech stays local. Keys must be 16–256 characters from `A-Z`, `a-z`, `0-9`, `_`, and `-`. `check` reports `key_status` and `key_source`, never the key. |

On a Hermes host, both lookups use only `agent.secret_scope.get_secret`. It resolves the active profile secret scope or, in a single-profile process, the controller's environment. A value from Hermes wins over any different environment value. If the helper refuses access (for example, a multiplexed process without an active profile scope), returns no value, or cannot be imported or used, the controller does not try its environment or a file instead.

Only when no Hermes `agent` package is installed does the standalone lookup read the named secret directly from the explicitly supplied environment. Adapters can inject a `name -> str | None` lookup into `matrix_caller.verifier.load_verifier` or `matrix_caller_verifier.load`; the verifier does not import Hermes, speech, or networking libraries. `auth.mode: demo` is loopback-only; demo mode and `auth.verifier: none` perform no rule lookup.

### ElevenLabs key migration

The old files `speech/elevenlabs-key` and `speech/elevenlabs.key` are no longer read, even if `ELEVENLABS_API_KEY` is unset. If only the old file exists, `check` reports `key_status=local_fallback:key_missing`.

1. Use an editor to move the key into the controller secrets file as `ELEVENLABS_API_KEY`. Do not print it or paste it into a shell command; shell history, terminal scrollback, and logs can retain it.
2. Run the offline check with the controller environment and confirm `key_status=ok`.
3. Remove the old file. Only its path, never its contents, belongs on a command line.

## What the controller reads and sends

- **Profile configuration.** The controller calls Hermes's `load_config_readonly` for `config.yaml`. The loader also parses the profile's `.env` and `.op.env` to choose the config backend and can initialize missing profile files (including a default `SOUL.md`) or write a backup under `backups/config/`. The controller's own code opens no `.env` file. The loader places only `HERMES_CONFIG_BACKEND` plus the remote config backend's address and credential (if used) in the controller environment. The controller never uses the text gateway's token.
- **Conversation routing.** For inbound calls the controller reads `sessions/sessions.json` to find the existing session for the call room. It does not edit the routing index; this internal file's format can change across Hermes releases.
- **Speech.** The controller plays local authentication clips and recognizes spoken digits with local Vosk. It sends no pre-auth audio or transcript to a cloud speech provider. After authentication, enabling ElevenLabs STT sends caller audio for the rest of the call, bounded by `limits.max_call_s`. Enabling ElevenLabs TTS sends only guarded reply text, not tools, history, or context. With `speech.realtime: "off"`, cloud synthesis is capped at 1,200 characters and 12 seconds per reply; longer or slower replies use local speech. With `"on"`, the limit is 4,000 characters, sent sentence by sentence, with a 3-second first-audio and 2-second between-chunk timeout per segment and a 120-second audio cap per reply. [Clip rendering](SPEECH.md#rendering-clips) can send fixed phrases separately at setup time.

## Hermes compatibility

The tested Hermes version is v0.23.0 with its stock Matrix adapter. The plugin and controller rely on host APIs and internals that may change on upgrade:

| Integration | Dependency |
| --- | --- |
| Gateway RPC | Private `hermes_cli.gateway_client.connect_gateway`, `hermes_cli.gateway_client.GatewayRPCError`, and `hermes_cli.gateway_runtime.discover_gateway_endpoint`. There is no public equivalent for this gateway client. |
| Profile config | `hermes_cli.config.load_config_readonly`, used to match Hermes's profile, merge, and interpolation behavior. The module is allowlisted by the tested validator; the symbol is not individually documented as a public plugin API. |
| Session and storage | `gateway.session_context.get_session_env`, `plugins.plugin_storage.plugin_data_dir`, `hermes_constants.get_hermes_home`, and the internal routing index noted above. |
| Scoped secrets | Public `agent.secret_scope.get_secret`. An unavailable helper refuses the rule lookup and keeps cloud speech local. |
| Redaction | Public `agent.redact.redact_sensitive_text(force=True)` with an additional fail-closed scrub for residual Bearer strings. The v0.23.0 validator may still warn about the `agent.redact` import. |
