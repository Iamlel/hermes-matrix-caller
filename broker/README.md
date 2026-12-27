# Synapse RTC Broker (`broker/`)

This directory contains the Synapse module and room-scope proxy that gate native MatrixRTC calls:

- `native_broker.py` — Synapse module implementing session-bound OpenID issuance, cross-signing (MSC4153) device trust verification, multi-room `room.json` v1/v2/v3/v4 assignment loading (including optional `auto_rooms: true` in v4), `/sfu/get` LiveKit JWT minting, and `/admit` WebSocket admission + 2-second reconciliation.
- `native_rtc.py` — Standalone stdlib module loaded next to `native_broker.py` inside Synapse. Reads `MATRIX_CALLER_SERVER_NAME`, `MATRIX_CALLER_ORIGIN`, and `MATRIX_CALLER_SFU_URL` from the container environment (fails closed if unset).
- `rtc_scope.py` — Standalone HTTP scope proxy excluding native-assigned Matrix rooms from the stock scoped JWT route and serving `/mode` revision checks.

## License (AGPL-3.0)

Everything in `broker/` is licensed under the **GNU Affero General Public License v3.0** (see [LICENSE](LICENSE)) because `native_broker.py` imports and subclasses Synapse internals (`synapse.api.errors`, `synapse.http.server.JsonResource`, `synapse.rest.client.openid.IdTokenServlet`, `synapse.types.state.StateFilter`), and Synapse is licensed under AGPL-3.0.

The rest of this repository (`matrix_caller/`, `matrix_caller_verifier/`, `infra/`, `examples/`, `docs/`) does not import Synapse and is licensed under the MIT License (see the repository root `LICENSE`). `broker/` is excluded from the MIT Python wheel and sdist built by `pyproject.toml`.
