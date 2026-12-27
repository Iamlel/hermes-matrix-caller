# Packaging: hermes-matrix-caller

One MIT-licensed Python distribution containing two import packages, plus a root Hermes plugin entrypoint:

- Root `plugin.yaml` and `__init__.py`: lets `hermes plugins install Iamlel/hermes-matrix-caller` discover the manifest and load `register` directly from the repository root.
- `matrix_caller` (core, MIT): the gateway-side plugin (`plugin.py`, `plugin.yaml`), durable call store, controller, MatrixRTC transports, speech adapters, and production controller entrypoint (`service.py`, console script `matrix-caller-controller`).
- `matrix_caller_verifier` (optional, MIT): the mental-math caller verifier, loaded lazily through `matrix_caller.verifier.load_verifier` when `auth.verifier: mental_math` is configured. It takes an injected rule lookup (a callable `name -> str | None`, never an environment mapping) and imports neither Hermes nor any speech or network library.
- `broker/` (AGPL-3.0, deployed separately): Synapse module (`native_broker.py`), standalone `native_rtc.py`, and room-scope proxy (`rtc_scope.py`). Not included in the MIT wheel or sdist.

## Import graph

- Module import time: `matrix_caller` core imports only the Python standard library and its own modules.
- `matrix_caller/realtime/` (opt-in `speech.realtime: "on"`): standard library plus `audio`, `policy` and `speech.base`
  only; no extra and no vendor import. `service.py` imports it only when the option is on.
- Function-local optional imports, by extra:
  - `rtc` (`httpx`, `livekit`): `transport/rtc_signaling.py`, `transport/matrixrtc.py`.
  - `native` (`aiohttp`, `aiosqlite`, `mautrix[encryption]`): `transport/rtc_native.py`, `transport/rtc_native_crypto.py`, `transport/rtc_ring.py`.
  - `vosk` (`vosk`): `speech/vosk_local.py`.
  - `elevenlabs` (`websockets`): `speech/elevenlabs.py` and `speech/fallback.py` (post-auth TTS and optional post-auth STT with fail-open fallback to local eSpeak/Vosk; pre-auth digit verification always stays local).
  - Hermes runtime (from the local Hermes checkout, never a PyPI dependency): `hermes_cli`, `hermes_constants`, `plugins.plugin_storage`, `agent.redact`, and the public `agent.secret_scope.get_secret`: probed for the caller-check rule (`auth.mode: env`) and, only when cloud speech is configured, for the ElevenLabs key. With no Hermes `agent` package at all, the rule and key lookups and text-settings resolution still work from the controller's explicitly supplied environment and import nothing from Hermes (tests, standalone adapter). The full controller service still needs the local Hermes integration. If Hermes is present but its secret helper fails to import or refuses a lookup, the controller refuses to start for the rule and speech stays local for the key; the environment is never read in its place.

The base package has no dependencies (`dependencies = []`). Every extra is for the controller only.

## Dependency ranges

Each range runs from the oldest release that has every API we call (or, where that could not be confirmed offline, the tested release) up to the next series that may remove one. Only the "Tested" versions were exercised (Python 3.14, offline test suite). `tests/test_dependency_contract.py` checks that this table, `pyproject.toml` and the installed test versions agree.

| Package (extra) | Range | APIs we call | Floor | Ceiling | Tested |
|---|---|---|---|---|---|
| `httpx` (`rtc`, `native`) | `>=0.20,<0.29` | `AsyncClient(base_url, headers, timeout, trust_env, follow_redirects)`, `request`, `raise_for_status`, `HTTPError` | `follow_redirects=` replaced `allow_redirects=` in 0.20.0 | 0.x minor releases remove APIs (0.28 removed `proxies=` and `app=`); the next minor is unreviewed | 0.28.1 |
| `livekit` (`rtc`, `native`) | `>=1.1.14,<2` | `rtc.Room`, `RoomOptions(auto_subscribe, connect_timeout, e2ee)`, `AudioSource(queue_size_ms)`, `AudioStream(frame_size_ms, capacity)`, `E2EEOptions`, `KeyProviderOptions(key_derivation_function=HKDF)`, `e2ee_manager.key_provider.set_key`, `publication.encryption_type` | the HKDF key derivation Element X media needs is recent and its first release could not be confirmed offline, so the floor is the tested release | 2.0 may change the public API | 1.1.14 |
| `aiohttp` (`native`) | `>=3.3,<4` | `ClientSession(timeout=ClientTimeout(total=), trust_env=False)`, handed to mautrix `HTTPAPI` | `ClientTimeout` arrived in 3.3 | mautrix 0.21 itself requires `aiohttp<4` | 3.14.5 |
| `aiosqlite` (`native`) | `>=0.20,<0.23` | none directly; mautrix's `sqlite:///` crypto store subclasses `aiosqlite.Connection(connector, iter_chunk_size=)` and uses `execute`, `executemany` and cursors | that constructor and those calls are older than 0.20; 0.20 is a conservative floor, not exercised here | 0.x minor releases may change the constructor mautrix subclasses | 0.22.1 |
| `mautrix` (`native`, extra `encryption`) | `>=0.21,<0.22` | `OlmMachine`, `PgCryptoStore` on `Database.create("sqlite:///...")`, `Client`, `HTTPAPI(default_retry_count=)`, `crypto.signature.verify_signature_json`, `crypto.sessions.OutboundGroupSession`, `types.EncryptedOlmEventContent`, `ToDeviceEvent`, `DeviceKeys`; the test-only `rust_shaped_olm_encrypt` replaces the private `OlmMachine._encrypt_olm_event` | we use internals, so we stay in the reviewed minor | same reason | 0.21.1 |
| `websockets` (`elevenlabs`) | `>=14,<16` | `websockets.connect(url, additional_headers=, max_size=, open_timeout=)` as an async context manager, `send`, async iteration, `close` | 14.0 made the asyncio implementation, which takes `additional_headers=`, the default `connect` | 16.0 is the next major | 15.0.1 |
| `vosk` (`vosk`) | `>=0.3.45,<0.4` | `Model(path)`, `SetLogLevel`, `KaldiRecognizer(model, rate[, grammar])`, `AcceptWaveform`, `Result` | the classic 0.3 API, but only the 0.3.45 binary wheels were tested, so the floor is the tested release | 0.4 may change the binding | 0.3.45 |

The mautrix extra is `encryption` (python-olm, pycryptodome, unpaddedbase64, base58). mautrix 0.21.1 has no `e2be` extra, so the earlier `e2be` extra name installed mautrix without Olm support.

## Production controller

`matrix-caller-controller` (`python -m matrix_caller.service`) runs next to the Hermes gateway of the same profile, from its own virtual environment (README, "Install"):

- `check`: offline validation of configuration, files, and text/RTC separation; contacts nothing.
- `run`: serves queued outbound rings, rendezvous calls, and owner-initiated inbound calls.
- `release-fence --session-id ID`: operator override after checking the typed thread.

Profile layout (all paths relative to the Hermes profile home):

- `plugin-data/matrix-caller/calls.db`: durable call store written by the plugin and served by the controller.
- `rtc.assignment_file` (e.g. `rtc-native/room.json`): room assignment (`version: 1`, `2`, `3` for multiple opted-in rooms, or `4` for v3 plus `"auto_rooms": true`).
- `bot.json` next to `room.json` (mode `0600`): the RTC bot's own Matrix device session (`mxid`, `device`, `token`); its Olm store sits at `crypto/bot-<device>/` beside it. The text gateway's device, token, and store are never reused.
- No key file. The old `speech/elevenlabs-key` (and the `speech/elevenlabs.key` spelling in older docs) is no longer read; see below and README, "ElevenLabs key lookup", to migrate.

Controller environment (never the Hermes profile `.env`: the controller's own code does not open that file or use the text gateway's access token; Hermes's `load_config_readonly`, which it calls, parses the profile `.env` only to choose the config backend, see README, "What the controller reads and sends"):

- The text gateway's nonsecret settings, copied by the operator: `MATRIX_DEVICE_ID` (required: missing, empty, not a Matrix device ID, or equal to the RTC bot's device refuses), `MATRIX_ALLOWED_ROOMS`, `MATRIX_CALL_MEDIA_ROOMS` (legacy media-room mode), `MATRIX_ALLOWED_USERS`, `MATRIX_E2EE_MODE`.
- **Caller-check rule** (`auth.verifier: mental_math`, `auth.mode: env`): the one secret named by `auth.rule_env` (default `MATRIX_CALLER_AUTH_RULE`), looked up once at startup, only through Hermes's public `agent.secret_scope.get_secret` when Hermes is present; a value from Hermes wins over a different value in the controller's environment. A refused lookup, a scope miss, an empty value, or a Hermes helper that fails to import refuses to start; the controller never falls back to its environment or to a file, and the error names only the defect and the secret's name. Only with no Hermes `agent` package at all (strictly standalone) is that one name taken from the controller's explicitly supplied environment. Demo mode (`auth.mode: demo`, loopback only) and `auth.verifier: none` never look up a secret. Privately inject the rule into the controller secrets file (`chmod 600`) with an editor, as for the key below; never put it in `config.yaml`.
- The ElevenLabs key, only when `speech.provider` or `speech.stt_provider` is `elevenlabs`: `ELEVENLABS_API_KEY`, only through Hermes's public `agent.secret_scope.get_secret` when Hermes is present. Only with no Hermes `agent` package at all is it taken from the controller's explicitly supplied environment. A key must be 16 to 256 characters of `A-Z a-z 0-9 _ -`. A missing, empty or invalid key, a refused lookup, a scope miss, or a Hermes helper that fails to import keeps speech local. None of them falls back to the environment or to a file. Old key files (`speech/elevenlabs-key`, `speech/elevenlabs.key`) are no longer read. To migrate, move the key privately into `ELEVENLABS_API_KEY` in the controller secrets file with an editor, never through shell history or logs, then delete the old file.
