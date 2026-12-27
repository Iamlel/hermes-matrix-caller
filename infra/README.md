# Reference Self-Hosted Infrastructure (`infra/`)

This folder contains a parameterised Docker Compose reference stack for self-hosted Synapse (1.165), nginx, LiveKit, `lk-jwt-service`, the AGPL-3.0 `broker/` modules, an optional scoped push-egress proxy, and the host-side UDP media relay.

**Nothing here contains live hostnames, IPs, or secrets.** Generate all keys and configs locally before starting containers.

## 1. Prepare `.env` and rendered configs

```bash
cp infra/.env.example infra/.env
chmod 600 infra/.env
# Edit infra/.env with your DNS hostname, HTTPS port, and private/tailnet IPv4 bind address.

cp infra/homeserver.yaml.example infra/homeserver.yaml
cp infra/livekit.yaml.example infra/livekit.yaml
# Edit server_name/public_baseurl in infra/homeserver.yaml and rtc.node_ip in infra/livekit.yaml.

set -a && . ./infra/.env && set +a
envsubst '${MATRIX_SERVER_NAME} ${MATRIX_HTTPS_PORT}' < infra/nginx.conf.template > infra/nginx.conf
envsubst '${MATRIX_SERVER_NAME} ${MATRIX_HTTPS_PORT}' < infra/rtc-api.conf.template > infra/rtc-api.conf
```

## 2. Generate Secrets & Broker Assignments (never commit)

Create private directories (`chmod 700`) and secret files (`chmod 600`):

1. **Synapse signing key & secrets**: generate `runtime/synapse/data/signing.key` and a secrets override in `runtime/synapse/overrides/` (`macaroon_secret_key`, `registration_shared_secret`, `form_secret`, and `rtc-registration.json`).
2. **LiveKit key file** (`runtime/rtc/keys.yaml`, mode `0600`): single line `<api_key>: <random-secret-at-least-32-chars>` (e.g. `printf 'lk-%s: %s
' "$(openssl rand -hex 6)" "$(openssl rand -hex 32)" > runtime/rtc/keys.yaml`).
3. **Internal TLS cert** for `rtc-api`: generate a local CA + server cert for `${MATRIX_SERVER_NAME}` under `runtime/rtc/tls/{ca.crt,server.crt,server.key}`.
4. **Native broker files** under `runtime/rtc-native/`:
   - `synapse.json`: enables `native_broker.NativeBroker` pointing to `/run/rtc-native/room.json`, `/run/rtc-native/sessions.json`, `/run/rtc-native-signing/keys.yaml`.
   - `room.json` (version 3 multi-room opt-in, version 2 single-room, or version 4 = version 3 plus `"auto_rooms": true`):
     ```json
     {
       "version": 3,
       "rooms": ["!room-one:example.org", "!room-two:example.org"],
       "bot": {"user_id": "@bot:example.org", "device_id": "BOTDEV"},
       "owner": {"user_id": "@owner:example.org", "master_key": "<43-char-unpadded-base64-ed25519-pubkey>"}
     }
     ```
   - `sessions.json` (mode `0600`): `{"@bot:example.org": "<sha256-hex-of-bot-rtc-access-token>"}` (bot token hash only for v2/v3; owner devices authenticate via MSC4153 cross-signing).

## 3. Start Stack & Reload nginx After Synapse Recreates

```bash
docker compose -f infra/compose.yaml -f infra/compose.native.yaml --profile rtc up -d
# Optional: add -f infra/compose.push-egress.yaml if mobile push notifications need outbound access to matrix.org:443.
```

`infra/push_egress_proxy.py` defaults to loopback (`127.0.0.1:3128`) when run on its own. The Compose overlay gives the proxy a `push-egress-internal` DNS alias on the internal `push_proxy` network only. Synapse and the healthcheck use that alias, and the proxy listens only on the address it resolves to. The separate `push_egress` network provides outbound connectivity; the proxy does not listen there or publish a host port.

**Operational rule:** nginx resolves the `synapse` container hostname at startup. Whenever you recreate the `synapse` container (for example after updating `room.json` or `broker/`), you **must** reload nginx or all requests will return `502`:

```bash
docker compose -f infra/compose.yaml -f infra/compose.native.yaml --profile rtc exec proxy nginx -s reload
```

## 4. Start the UDP Media Relay

LiveKit listens on `127.0.0.1:17882/udp` and advertises `rtc.node_ip:7882`. Audio will not flow unless `infra/rtc_udp_proxy.py` is running on the host. See `infra/systemd/matrix-caller-udp-relay.service.example` (uses `Restart=always`, `WorkingDirectory`, `UMask=0077`, `NoNewPrivileges=yes`, and `loginctl enable-linger`).
