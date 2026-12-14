# Contributing to agy-thought-drift

Thank you for contributing to **Thought Drift Inspector** (`agy-thought-drift`)!

## Development Setup

```bash
git clone https://github.com/Rishav1996/agy-thought-drift.git
cd agy-thought-drift
python -m pip install -e ".[dev]"
```

Run the full test suite:

```bash
python -m pytest -q
```

## Architecture & Invariants

1. **Single-File MCP App UI (`src/agy_thought_drift/ui/index.html`):**
   - Must remain a single self-contained HTML document with inline CSS/JS/SVG.
   - **Zero external URLs:** Do not add `<script src=...>`, CDN links, or `http(s)://` URLs (only `http://www.w3.org/2000/svg` is permitted for SVG namespaces).
   - **DOM Integrity:** Every `document.getElementById("...")` in `<script>` must exist in HTML, and every `els.<prop>` reference must be defined in `const els = { ... }`.
2. **SHA-256 Merkle Chain (`src/agy_thought_drift/db.py`):**
   - Never alter `merkle_payload` fields for existing `merkle_version` 2 or 3 rows; existing SQLite databases must continue to pass `verify_merkle_chain`.
3. **Pure `ruptures.Pelt` Change-Point Detection (`src/agy_thought_drift/changepoint.py`):**
   - All change-point segmentation and cumulative growth-spike detection must use `ruptures.Pelt`.
4. **Subagent Contracts (`agents/`):**
   - `agents/drift-explainer.md` is read-only and must not reference `call_mcp_tool`.

## Pull Request Checklist

- [ ] All tests pass (`python -m pytest -q`).
- [ ] Version numbers match across `src/agy_thought_drift/__init__.py`, `pyproject.toml`, `plugin.json`, and `CITATION.cff` (when bumping a release).
- [ ] Documentation (`README.md`, `CHANGELOG.md`, `skills/inspect-drift/SKILL.md`) reflects any new or changed MCP tools.
