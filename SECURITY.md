# Security & Privacy Policy

## Local-First Architecture

**agy-thought-drift** is designed to run 100% locally on your machine:

- **No Default External Network Calls:** All 34D Thought, 16D Prompt, 14D Prompt-vs-Task, `ruptures.Pelt` change-point detection, Markov/Causal inference, and `drift-judge` cross-verification run locally with zero external API keys.
- **Local SQLite Telemetry:** Turn telemetry is stored locally in `~/.agy-thought-drift/telemetry.db` (outside the repo, never committed).
- **Tamper-Evident Auditability:** Every turn is SHA-256 Merkle hash-chained (`verify_merkle_chain`) so any post-hoc alteration of stored turn scores or vectors is immediately detected.
- **Optional AI Reviewer:** External/local LLM evaluation (`evaluate_turn_with_llm` / `configure_llm_reviewer`) is strictly opt-in. When set to `ollama`, inference stays on `127.0.0.1:11434`.

## Reporting a Vulnerability

If you discover a security issue (for example, prompt injection in telemetry parsing, SQLite injection, or CSP bypass in the MCP App UI), please open a private security advisory or issue on GitHub at:

https://github.com/Rishav1996/agy-thought-drift/issues
