# Packaging: hermes-matrix-caller

One MIT-licensed Python distribution containing two import packages, plus a root Hermes plugin entrypoint:

- Root `plugin.yaml` and `__init__.py`: lets `hermes plugins install Iamlel/hermes-matrix-caller` discover the manifest and load `register` directly from the repository root.
- `matrix_caller` (core, MIT): the gateway-side plugin (`plugin.py`, `plugin.yaml`), durable call store, controller, MatrixRTC transports, speech adapters, and production controller entrypoint (`service.py`, console script `matrix-caller-controller`).
- `matrix_caller_verifier` (optional, MIT): the mental-math caller verifier, loaded lazily through `matrix_caller.verifier.load_verifier` when `auth.verifier: mental_math` is configured.
- `broker/` (AGPL-3.0, deployed separately): Synapse module (`native_broker.py`), standalone `native_rtc.py`, and room-scope proxy (`rtc_scope.py`). Not included in the MIT wheel or sdist.

## Import graph

- Module import time: `matrix_caller` core imports only the Python standard library and its own modules.
- Function-local optional imports, by extra:
  - `rtc` (`httpx`, `livekit`): `transport/rtc_signaling.py`, `transport/matrixrtc.py`.
  - `native` (`aiohttp`, `aiosqlite`, `mautrix[e2be]`): `transport/rtc_native.py`, `transport/rtc_native_crypto.py`, `transport/rtc_ring.py`.
  - `vosk` (`vosk`): `speech/vosk_local.py`.
  - `elevenlabs` (`websockets`): `speech/elevenlabs.py` and `speech/fallback.py` (post-auth TTS and optional post-auth STT with fail-open fallback to local eSpeak/Vosk; pre-auth digit verification always stays local).
  - Hermes runtime (provided by the Hermes host, not PyPI): `hermes_cli`, `hermes_constants`, `plugins.plugin_storage`, `agent.redact`, and `python-dotenv` for reading the private profile `.env`.

## Production controller

`matrix-caller-controller` (`python -m matrix_caller.service`) runs next to the Hermes gateway of the same profile:

- `check`: offline validation of configuration, files, and text/RTC separation; contacts nothing.
- `run`: serves queued outbound rings, rendezvous calls, and owner-initiated inbound calls.
- `release-fence --session-id ID`: operator override after checking the typed thread.

Profile layout (all paths relative to the Hermes profile home):

- `plugin-data/matrix-caller/calls.db`: durable call store written by the plugin and served by the controller.
- `rtc.assignment_file` (e.g. `rtc-native/room.json`): room assignment (`version: 1`, `2`, or `3` for multiple opted-in rooms).
- `bot.json` next to `room.json` (mode `0600`): the RTC bot's own Matrix device session (`mxid`, `device`, `token`); its Olm store sits at `crypto/bot-<device>/` beside it. The text gateway's device, token, and store are never reused.
- `speech/elevenlabs.key` (optional, mode `0600`): single-line ElevenLabs API key if `speech.provider` or `speech.stt_provider` is set to `elevenlabs`.
