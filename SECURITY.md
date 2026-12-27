# Security Policy

## Supported Versions

`hermes-matrix-caller` is **v0.1 experimental** and tested against Hermes v0.23.0 and Synapse 1.165 only. Security fixes apply to the latest commit on the default branch.

## Reporting a Vulnerability

Please do not open a public GitHub issue for security vulnerabilities.

Report vulnerabilities privately using GitHub Security Advisories:

- https://github.com/Iamlel/hermes-matrix-caller/security/advisories/new

Include:

- A description of the issue and the affected component (`matrix_caller/`, `matrix_caller_verifier/`, `broker/`, or `infra/`).
- Steps to reproduce or a minimal proof of concept.
- Relevant Hermes, Synapse, LiveKit, and Matrix client versions.

Do not include real access tokens, signing keys, auth rules, private room IDs, or personal user IDs in reports.

## Automatic Call Rooms (`auto_rooms`)

`auto_rooms` is **off by default** (`false`). When explicitly enabled in both `config.yaml` (`auto_rooms: true`) and `room.json` (`version: 4`, `"auto_rooms": true`):

- Admission is widened **only** for owner-initiated inbound calls in unlisted rooms that pass all live room-policy checks at request/call time: joined members exactly `{owner, bot}`, no pending-invited or knocking third user, `m.room.encryption` = `m.megolm.v1.aes-sha2`, `join_rule` = `invite`, `m.federate` = `false`, cross-signed owner device under the pinned master key, and pinned bot device + token hash.
- Any room that stops qualifying is refused at the next check and its SFU room/ticket is evicted on reconciliation.
- Scheduled cron routes, bot-first rings, caller verification, device trust, ring budgets, and `MATRIX_ALLOWED_ROOMS` text gating are never widened by `auto_rooms`.

## Skipping the check on calls you start (`auth.skip_for_owner_calls`)

`auth.skip_for_owner_calls` is **off by default** (`false`, strict boolean). When explicitly set to `true`:

- **Requires a configured verifier**: `auth.skip_for_owner_calls: true` with `auth.verifier: none` is rejected at config load.
- **Exact scope**: applies **only** to owner-started calls whose stored call record has exact direction `inbound`. Only the inbound watcher creates `inbound` records, and only after verifying the room and device invariants (exact `{owner, bot}` membership, `m.room.encryption` = `m.megolm.v1.aes-sha2`, `join_rule` = `invite`, `m.federate` = `false`, and an owner device cross-signed under the pinned master key).
- **Bot rings and rendezvous calls still ask**: bot-first rings (`ring`), scheduled cron calls, and rendezvous calls (`rendezvous`) always run the configured verifier and fail closed on any wrong answer.
- **Verify once after any ring or failed check (why)**: a locked phone (e.g. iOS CallKit) can answer a bot ring without unlocking; a late answer or a later drop-and-rejoin from that phone could otherwise be recorded as `inbound`. After **any** claimed bot ring, rendezvous call, or `auth_failed` call, the call store durably persists a verify-required state (surviving restarts and reconciled on startup against past rings, rendezvous calls, and failed checks when upgrading an existing `calls.db`; any store read error fails closed to running the verifier). While set, owner-started calls run the verifier normally until a later owner-started (`inbound`) call genuinely **passes** the verifier. Neither a skipped call nor a ring/rendezvous call passing its own check clears this state, and hanging up during the `verified` clip on a skipped call ends as `cancelled` (not `auth_failed`).
- **What stays unchanged**: everything after the grant (grant binding and revocation, `origin_room` context scope, read-only voice tool fence, speech guard, realtime voice, summary, and teardown) is unchanged, and both the opener prompt and gateway turn note state honestly that the spoken check was skipped rather than passed.
- **Security trade-off**: for calls the owner starts when skipping is active, **holding his unlocked, cross-signed device is the only authentication factor** — there is no spoken knowledge challenge before private voice context opens (comparable to texting Hermes from the same unlocked device, while still subject to the read-only voice tool fence).
