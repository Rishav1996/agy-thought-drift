<p align="left">
  <img src="assets/logo.png" width="56" alt="Thought Drift Inspector Logo" />
</p>

# agy-thought-drift (Thought Drift Inspector)

An Antigravity plugin that tells you whether your AI coding agent is still on your goal or drifting off track. It runs locally and needs no API key.

It checks three things on every turn:
- **Planner Thought:** is the agent's reasoning and tool use staying consistent?
- **User Prompt:** how your own requests change over a session.
- **Prompt vs Task:** did the agent actually do what you asked?

## Install

```bash
git clone https://github.com/Rishav1996/agy-thought-drift.git ~/.gemini/config/plugins/agy-thought-drift
python -m pip install -e ~/.gemini/config/plugins/agy-thought-drift
```

On Windows PowerShell, use `"$env:USERPROFILE\.gemini\config\plugins\agy-thought-drift"` as the path. Then enable **Thought Drift Inspector** in Antigravity's Plugins Manager.

## Use

- Run `/inspect-drift` to get a plain-English verdict and open the Thought Drift panel.
- The `drift-judge` subagent runs automatically to score new turns, and every score is cross-checked against the real tool trace.
- If a session drifted, choose **Bring back to original goal** or **Keep new direction** in the panel.
- Click **Setup** in the panel to check your install. An AI reviewer (local Ollama or Hugging Face) is optional.

## Tests

```bash
python -m pytest -q
```

## License

Apache 2.0. See [LICENSE](LICENSE). Citation info: [CITATION.cff](CITATION.cff).
