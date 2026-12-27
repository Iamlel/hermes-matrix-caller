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
