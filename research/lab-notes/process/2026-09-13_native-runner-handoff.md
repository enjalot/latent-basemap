# Native runner health and urgent steering

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/runner_native_rpc.py`, `gsv:/data/latent-basemap/sandbox/overseer-codex/send_runner_active.py`, `gsv:/data/latent-basemap/sandbox/overseer-codex/runner-native-health.json`

At18:34 UTC, native read-only inspection of runner UUID01a09ad8-aec2-73c1-b615-ec89835b1c01 confirmed an active turn and two recently completed turns. The active request is the root's whole-fit forced-cleanup device-canary task; no duplicate request was sent. Thus the earlier lack of new receipts did not establish a stalled runner. Queue acceptance is not a processing acknowledgment.

The local daemon exposes its Unix control socket as a WebSocket. An initial raw JSON-line proxy probe timed out; a verified WebSocket handshake and JSON-RPC initialize/thread-read/turn-list succeeded. The health probe never starts/resumes/interferes with a thread and filters output to the intended runner.

A separate urgent-message helper is prepared, leaving ordinary notify.py reports unchanged. It uses turn/steer with the observed expectedTurnId for an active runner; only an idle/not-loaded runner falls back to native queue. It never types into the composer, clears queued inputs, interrupts, or retries ambiguous delivery. Five mocked delivery cases pass: active, idle, timeout, changed turn and inconsistent active-without-turn. Only actual read-only inspection has been exercised against the daemon; no real steering message was sent during this check.

The behavior follows [official OpenAI App Server documentation](https://learn.chatgpt.com/docs/app-server), specifically thread/read, thread/turns/list and turn/steer. Source and protocol controls are local engineering evidence, not GPU or quality results.
