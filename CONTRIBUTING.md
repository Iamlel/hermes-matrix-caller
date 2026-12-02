# Contributing

`hermes-matrix-caller` is currently **v0.1 experimental**. Scope is intentionally limited to owner-only 1:1 calling in explicitly opted-in private Matrix rooms.

## Running Tests

Install the package with its optional test/runtime dependencies in a virtual environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[native,elevenlabs,vosk]" pytest pytest-asyncio pyyaml cryptography unpaddedbase64 python-dotenv
pytest
```

All unit tests run offline with synthetic `example.org` identities and require no live Synapse, LiveKit, or ElevenLabs credentials.

A quick stdlib-only layout, manifest, and license check runs without third-party dependencies:

```bash
python3 -m unittest tests/test_plugin_layout.py
```

## Licensing Note

- Contributions outside `broker/` are licensed under **MIT** (`LICENSE`).
- Contributions under `broker/` are licensed under **AGPL-3.0** (`broker/LICENSE`) because `broker/native_broker.py` imports Synapse internals.
