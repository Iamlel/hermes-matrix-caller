# Speech and turn-taking

[Back to README](../README.md) · [Configuration](CONFIGURATION.md) · [Controller setup](CONTROLLER.md)

## Local speech assets

Set these paths relative to the Hermes profile home:

| Setting | Supply |
| --- | --- |
| `speech.espeak_root` | An eSpeak NG install tree with `usr/bin/espeak-ng` and `usr/lib/x86_64-linux-gnu/espeak-ng-data`. The controller invokes the binary with a fixed argument list. |
| `speech.vosk_model_dir` | A local Vosk model. The `vosk` extra installs the Python package and native library, not the model. |
| `speech.prompt_pack_dir` | Prerecorded WAV files for `announce`, `retry`, `sorry`, `goodbye`, `verified`, and `digit_0` through `digit_9`, at one common sample rate. See [`PromptPack.REQUIRED`](../matrix_caller/speech/base.py). |

This repository does not bundle, download, build, or pin eSpeak NG, the Vosk model, or the authentication clips. It does not provide a source or checksum for them. Obtain assets from sources you trust. There is no CLI command for generating the authentication prompt pack; `render-acks` renders a different set of clips.

## ElevenLabs and streaming

The default is local eSpeak NG for synthesis and local Vosk for recognition. If you opt in, install the `elevenlabs` extra into the controller venv and supply [`ELEVENLABS_API_KEY`](CONTROLLER.md#secret-resolution). Set `speech.provider: elevenlabs` with `voice_id` for post-auth text-to-speech, and/or `speech.stt_provider: elevenlabs` (optionally set `language_code`) for post-auth speech-to-text. An unusable key, startup failure, timeout, or quota failure uses local eSpeak/Vosk instead, subject to the no-replay rule below. Logs report status, not credentials. The pre-auth prompts and digit recognizer always stay local. See [what the controller sends](CONTROLLER.md#what-the-controller-reads-and-sends) for disclosure and reply limits.

`speech.realtime: "on"` is experimental and off by default (`"off"`). It uses the same providers and dependencies. Hermes still writes each reply. After the whole reply passes the speech guard, the controller synthesizes it sentence by sentence and begins playback as audio arrives, with up to two seconds of audio read ahead. Barge-in, hangup, cancellation, or thread revocation stops the stream. If the provider fails before playback, the reply can be spoken locally. A fault after audio has played stops the reply and marks it interrupted without replaying it.

Cloud recognition uses a bounded, non-blocking feed in normal streaming. If the backlog overflows, switching to local recognition still waits for the provider socket to close; a fully stalled uplink can delay or fail the call. Streaming was tested offline only; no live provider or handset latency was measured.

## Turn-taking

Turn assembly and speech-confirmed interruptions are active in both speech modes. Tune them under `speech.turns`:

| Setting | Default | Range | Purpose |
| --- | --- | --- | --- |
| `barge_abs_min_rms` | `700.0` | `50.0`–`20000.0` | Minimum energy threshold for pausing playback. |
| `barge_floor_ratio` | `2.5` | `1.1`–`20.0` | Energy required relative to learned ambient noise. |
| `barge_floor_alpha` | `0.02` | `0.001`–`0.5` | Smoothing for the learned noise floor. |
| `barge_min_speech_ms` | `400` | `40`–`3000` | Minimum time above the threshold before pausing. |
| `barge_confirm_s` | `1.2` | `0.1`–`5.0` | Time for recognition to confirm an interruption. |
| `barge_min_words` | `2` | `1`–`10` | Minimum recognized non-acknowledgement words to interrupt. |
| `vad_silence_threshold_secs` | `0.8` | `0.3`–`3.0` | ElevenLabs recognizer's server-side silence threshold. |
| `turn_grace_s` | `0.7` | `0.0`–`5.0` | Wait after a committed transcript before submitting the turn. |
| `turn_grace_hesitant_s` | `1.4` | `0.0`–`10.0` | Longer wait for hesitant endings. Must be at least `turn_grace_s`. |
| `turn_max_wait_s` | `4.0` | `0.0`–`20.0` | Turn-assembly cap without live partials. Must be at least `turn_grace_hesitant_s`. |

- **Interrupting playback.** Sustained energy above `max(barge_abs_min_rms, learned_floor × barge_floor_ratio)` pauses at the current frame without discarding buffered audio. The detector bridges dips up to 120 ms and requires about 60% loud frames. If recognition does not confirm real speech within `barge_confirm_s`, playback resumes at that frame. Steady noise and repeated false alarms raise the learned floor. A word-bearing partial with recent voice energy can also interrupt directly; if no committed final follows within three seconds, the guarded remainder resumes automatically.
- **What counts as speech.** Fillers and sound labels such as `[music]` do not count toward an interruption or delay a generated reply. Short acknowledgements such as “yeah” and “okay” do not interrupt playback, but they can be normal answers. Short phrases such as “hello” and “can you hear me” during opening generation let the greeting finish.
- **Finishing a turn.** Committed results can merge during the grace period. Hesitations extend the wait, and fresh voice or word-bearing partials reset it. Real-word partials can extend assembly and hold a generated reply up to a fixed 30-second safety cap. If the caller adds real words during generation, the stale reply is dropped unheard and the merged turn is submitted once. The same sensitive-request filter applies to the merged turn; if it redirects to text, the first part's answer is not spoken either.
- **Picking up after an interruption.** A confirmed interruption keeps the guarded unspoken remainder in call memory only. A bounded, policy-checked note in `voice_context` helps Hermes continue if asked. It does not retain the remainder after the call. A provider failure mid-reply also records an interruption, but that reply's remainder is not resumed.

## Acknowledgements and greetings

`speech.acks.enabled` and `speech.greetings.enabled` are both off by default. Each feature uses local clips loaded at controller startup.

| Setting | Default | Purpose |
| --- | --- | --- |
| `speech.acks.enabled` | `false` | Play a brief acknowledgement when a verified caller is waiting for a reply. |
| `speech.acks.dir` | `speech/acks` | Profile-relative directory for all acknowledgement, greeting, and hold clips. |
| `speech.acks.delay_ms` | `700` | Delay after turn submission (`200`–`3000` ms, integer). |
| `speech.acks.min_gap_turns` | `1` | Minimum gap in non-acknowledged turns (`0`–`5`, integer). |
| `speech.greetings.enabled` | `false` | Play an instant greeting on owner-started calls or a short hold clip before an outbound opener. |

Acknowledgements play at most once per real owner turn, not for greetings or policy redirects. They skip a repeat clip and yield if the owner speaks or a reply is ready. They are interruptible but are not counted as replies or written to Hermes history or `voice_context`.

After verification and call admission, an inbound call without a supplied opening message or result summary can use a short greeting instead of generating a model opener. On a ring, rendezvous, or call with an opening message or result, a short hold clip can precede the existing opener. A generated opener that never plays is marked `(not spoken)` in the follow-up context. If the owner is already speaking, the greeting or hold clip is skipped. Missing or invalid clips do not break calls; greetings fall back to the model opener, and acknowledgements are disabled if no usable clips remain.

### Rendering clips

Run from the controller venv with the same profile and environment:

```sh
matrix-caller-controller render-acks          # Render missing or invalid clips
matrix-caller-controller render-acks --local  # Use local eSpeak NG only
matrix-caller-controller render-acks --force  # Replace all existing clips
```

The command prepares `ack_0.wav`–`ack_5.wav`, `greet_0.wav`–`greet_4.wav`, and `hold_0.wav` in `speech.acks.dir`. It trims silence, normalizes loudness, warns above 0.8 seconds, and retries once before refusing a clip over 1.2 seconds. It writes WAV files with mode `0600` in a private directory and exits nonzero if any clip fails, without dropping clips that succeeded. If using ElevenLabs, rendering sends only fixed neutral phrases. Live calls reuse the local files and do not contact a provider to play those clips. With `--local`, rendering does not look up a cloud key.

Restart the controller after rendering or changing clips. When toggling greetings, restart the gateway too so its in-call notes match. Before rolling back to versions that do not support these settings, remove the `speech.acks` and `speech.greetings` blocks from `config.yaml` as applicable.
