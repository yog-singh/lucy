# 0029: Hosted chat, extraction and summary on Anthropic's API

Date: 2026-12-12
Status: Accepted

## Context

Every LLM role ran on `gemma4:12b-mlx` through Ollama. To stay usable it needs workarounds: thinking off, a detector for silent replies that repeat an empty thought block (`hidden_loop_repeats`, which slows generation by a third), retries and a `chat_deep` fallback, and the residency policy (ADR 0017) that unloads and re-warms the model to keep its memory bounded, which in turn keeps the conversation history short. The model takes about 8 GB of the machine's 24 GB. ADR 0001 says Lucy must run entirely on one machine.

## Decision

This amends ADR 0001: the LLM roles may run on a hosted model.

- **A new `anthropic` LLM adapter** calls the Anthropic Messages API. The `chat`, `extraction` and `summary` roles move to `claude-sonnet-5-5`. Options: `model`, `max_tokens` (default 1024), `effort`, `thinking` (unset is adaptive; `"between_tools"` is no thinking before a reply), `context_window` (default 200000), `cache` (prompt caching, default true), `timeout`, `extra`. There is no `temperature`: the model rejects non-default sampling.
- **Voice starts at `effort = "low"`.** Thinking cannot be switched off on this model; `thinking = "between_tools"` is the next step if the first word still comes too late.
- **What stays local.** The optional `vision` role stays on a local Ollama model, so camera frames never leave the machine. The embedder (`embeddinggemma-2`; Anthropic has no embeddings endpoint), speech recognition and speech synthesis (`phonon`) stay local, so Ollama keeps running without the chat model.
- **`[residency]` applies to the `ollama` adapter only** and switches itself off for other adapters. `chat_deep`, its fallback and `hidden_loop_repeats` are not needed.
- **Credentials are not in `lucy.toml`.** The SDK reads `ANTHROPIC_API_KEY` or a profile from `ant auth login`.
- **The local configuration stays supported** and is the way back: it is still the first block in `lucy.example.toml`.

## Consequences

- Each turn's conversation, the profile, the retrieved memories and every tool result (calendar, reminders, email, MCP servers) go to Anthropic, and so does the text sent for memory extraction and summaries. The private-data guard (ADR 0022) decides which tools may send data out; it does not cover the model itself.
- Without a network connection the hosted roles do not answer.
- Costs money per token: $2 per million input tokens, $10 per million output tokens, $0.10 per million cached input tokens read.
- The model's thinking blocks are not replayed in tool loops (the core `Message` type has no field for them); this has to be checked live.
- No re-warm cost, so `[context] history_tokens` can be raised.
- Not yet measured with this model: the grounding, tool-choice and memory evaluations and the voice latency. Every figure in the docs so far was measured with Gemma.
