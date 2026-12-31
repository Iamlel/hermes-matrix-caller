# Call configuration

[Back to README](../README.md) · [Controller setup](CONTROLLER.md) · [Speech options](SPEECH.md)

Put settings under `plugins.entries.matrix-caller.settings` in the same Hermes profile the controller uses. Start with the [annotated example](../examples/config.example.yaml) and the [manifest](../plugin.yaml). The example shows legacy `device_id`; for a v2–v4 assignment, replace it with `owner_master_key` rather than setting both. The example's room and both ringing flags are disabled until you enable them.

## Settings reference

| Key | Purpose |
| --- | --- |
| `recipients`, `default_recipient` | Enrolled owner MXID (`matrix_user_id`), primary `room_id`, and `rtc_mode: native`. Use `owner_master_key` (43-character unpadded base64 Ed25519 public key) for v2–v4, or `device_id` for legacy v1. |
| `allowed_origin_platforms` | Platforms allowed to arm a rendezvous. Defaults to `[matrix]`. |
| `eligible_rooms` | Exact room IDs and explicit `enabled` flags. Use one room for the initial setup, then add others if needed. Leaving out the mapping retains legacy dedicated-media-room behavior. |
| `auto_rooms` | Optional inbound discovery for qualifying unlisted rooms. Off by default. Requires `ring.inbound: true` and a matching v4 room assignment. |
| `ring` | `enabled` for durable bot-first ringing, `inbound` for answering owner-started calls (both off by default), `request_ttl_s`, `max_per_hour`, `max_per_day`, and `decline_cooldown_s`. Inbound calls neither spend nor depend on the bot's ring budget. |
| `cron_routes` | Per-job opt-in to ring an enrolled recipient in a pinned existing thread. |
| `rtc` | `server_name`, HTTPS `origin` without a path, WSS `sfu_url` at `/livekit/sfu` on that same host and port, and profile-relative `assignment_file` (for example, `rtc-native/room.json`). |
| `auth` | `verifier`, `mode`, `rule_env`, `inputs`, `answer_digits`, `max_attempts`, and `skip_for_owner_calls`. Keep the rule itself out of `config.yaml`. |
| `voice_policy` | Read-only tool allowlist and blocked categories. |
| `speech` | [Local speech paths, optional providers and streaming, turn-taking, acknowledgements, and greetings](SPEECH.md). |
| `handoff.enabled` | Post-call briefing handoff. Off by default. |
| `limits` | `ring_timeout_s`, `max_call_s`, and `dedupe_window_s`. |
| `transport` | `matrixrtc` by default. `loopback` is available for local testing. |

## Call room requirements

Every enabled `eligible_rooms` entry must be listed in the profile's `MATRIX_ALLOWED_ROOMS` (and its controller copy) and the broker and controller `room.json` assignment. Use v2 for one room, v3 for multiple rooms, or v4 if enabling automatic inbound rooms. The [infrastructure guide](../infra/README.md#2-generate-secrets--broker-assignments-never-commit) shows the assignment and session files. Without `auto_rooms`, the controller neither watches nor admits unlisted rooms in eligible-room mode.

For an eligible room, both systems check that the only joined members are the enrolled owner and bot, room encryption is `m.megolm.v1.aes-sha2`, the join rule is `invite`, and `m.federate` is `false` in the room's create event. The broker verifies the owner's device against the pinned cross-signing master key and pins the bot device and token hash (`sessions.json`). Cross-sign every phone and browser device you want to use. Unsigned or revoked devices are refused.

Set `org.matrix.msc3401.call.member` to power level `0` in every listed or automatic call room, or Element X can hang on “Connecting…”. When creating a room, the override can be `{"invite": 50, "events": {"org.matrix.msc3401.call.member": 0}}`. Rooms created with [`hermes-matrix-utils`](https://github.com/Iamlel/hermes-matrix-utils) `/newroom` set the event level automatically; the caller does not depend on that plugin.

## Automatic inbound rooms

Enable `auto_rooms` only if you want to accept calls the owner starts in rooms you have not listed. The same live room and device checks apply. In an unlisted room (including a listed entry that is not enabled), a pending third-party invite or knock also prevents admission. If a room stops qualifying, admission is refused on the next check and the active SFU ticket is evicted on reconciliation. Non-qualifying rooms are skipped independently. The broker checks up to 256 shared unlisted rooms in room-ID order per OpenID request; it skips the rest fail-closed and reports `Native RTC unlisted room scan capped (skipped=N)`.

Auto rooms do not widen who can call, affect caller verification, or change the ring budget. Bot-first rings and scheduled calls still require an explicit enabled room. Auto rooms need not be listed in `MATRIX_ALLOWED_ROOMS` for call admission; this does not change which rooms Hermes answers by text. The inbound voice controller still needs an existing `origin_room` session in Hermes's routing index, so prepare that conversation before trying the call.

Add these settings alongside the rest of your plugin configuration:

```yaml
eligible_rooms:
  - room_id: "!primary-dm:example.org"
    enabled: true
auto_rooms: true
ring:
  enabled: true
  inbound: true
```

Use `room.json` version 4 on both sides (version 3 plus `"auto_rooms": true`):

```json
{
  "version": 4,
  "rooms": ["!primary-dm:example.org"],
  "auto_rooms": true,
  "bot": {"user_id": "@bot:example.org", "device_id": "BOTDEV"},
  "owner": {"user_id": "@owner:example.org", "master_key": "<unpadded-base64-ed25519-public-key>"}
}
```

To turn auto rooms off, remove `auto_rooms` or set it to `false` and restart the controller. Change the broker and controller assignment back to v3 (remove `"auto_rooms": true`), recreate `synapse` and `rtc-scope`, and [reload nginx](../infra/README.md#3-start-stack--reload-nginx-after-synapse-recreates).

## Caller verification

Set `auth.verifier: mental_math` and `auth.mode: env` for a live call. The controller gets the private rule via [scoped secret lookup](CONTROLLER.md#secret-resolution); `rule_env` names it and does not contain the rule. Local recorded prompts present the challenge and local Vosk recognizes the answer. No private context opens before verification (or the explicit trusted-device exception below). With `auth.verifier: none`, every call ends as `auth_failed`; demo mode is loopback-only.

### Skipping the check on calls you start

`auth.skip_for_owner_calls` is a strict boolean, off by default. Enabling it still requires a configured verifier. This example shows the relevant settings only:

```yaml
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

- Only owner-started `inbound` calls that pass the live room and cross-signed device checks qualify. The controller skips announce and digit prompts, plays the `verified` clip if present, and marks the check as **skipped**, not passed. Bot rings, scheduled rings, and rendezvous always run the verifier.
- A phone can answer a bot ring without being unlocked. A late answer or subsequent rejoin could look like a new inbound call. After **any claimed bot ring, rendezvous, or `auth_failed` call**, the controller persists a verify-required flag in `calls.db`. Only a later **owner-started call that passes the verifier** clears it. A skipped call or a successful bot-ring or rendezvous challenge does not clear it. The state survives restart and is reconciled on upgrade; an unreadable store makes the controller require verification. Hanging up during the confirmation clip of a skipped call is a cancellation, not a failed check.
- When skipping is active, possession of the trusted device is the only factor. The controller does not attest that the phone was unlocked. The short-lived grant, originating-room context, read-only voice policy, speech guard, summary, and grant revocation still apply. Keep skipping disabled if you need the spoken check for every call.

## Scheduled calls

`cron_routes` uses the exact Hermes job ID as the key. Each calling route pins an existing conversation with `session_id` and `route_key`, names the enrolled `recipient`, and requires `call_enabled: true`. For a same-room ring, set `ring: true` on the route and `ring.enabled: true` in the plugin settings. The route must have both a matching `approval` fingerprint in config and an active operator approval in the call store. The controller CLI does not expose route approval or revocation; those operations are provided by the [`ScheduledCalls` API](../matrix_caller/scheduled_calls.py), so YAML alone cannot activate a route.

The model cannot choose or override the route. A job can queue at most one call per execution; rate limits and quiet hours also apply. Keep the route in an explicitly enabled room. Automatic inbound discovery never grants a job permission to ring. See the [configuration parser](../matrix_caller/config.py) for route fields and validation.

## Briefing calls

Set `handoff.enabled: true` to gather tasks by voice and start work in the typed thread after hangup. Restart **both** the Hermes gateway and controller when enabling or disabling handoff. If rolling back to a version that does not recognize `handoff`, remove the block from `config.yaml` before starting that version.

- During the call, tools stay read-only. The voice notes ask Hermes to clarify and confirm tasks, defer blocked work, and report back by message. After a normal completed or duration-limited call, the controller waits up to 120 seconds for pending voice admissions to close and verifies the private two-member roster again, including refusal on a third-party invite or knock even in explicitly listed rooms.
- For a qualifying call with owner input, the controller submits one fixed instruction into the existing typed thread. Hermes lists and acts on tasks the owner discussed, not quoted job data or the opener. If owner words were heard but their delivery was unconfirmed because the call ended, the instruction requires the owner's typed OK before work starts. Redirected sensitive requests must be typed into the thread. A follow-up ring is requested only if the owner asked for one.
- A security stop or mid-call failure, no owner input, a failed room recheck, an unsupported bridge, or an admission that stays pending never opens an unrestricted handoff. The fallback is a fenced counts-only summary where appropriate. A transient submission refusal retries for up to about 30 seconds with fence and roster checks on each attempt. An unconfirmed submission is neither retried nor followed by a duplicate summary.

> [!WARNING]
> Bystanders near the microphone can be transcribed too. Their words can reach the typed thread and lead to tool use under the normal approval flow. If you also enable `auth.skip_for_owner_calls`, possession of the owner's trusted device may be the only authentication factor before a call can lead to post-hangup work.
