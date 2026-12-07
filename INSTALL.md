# Thought Drift Inspector (`agy-thought-drift`) — Installation & Pre-Flight Guide

Follow these quick steps so every check is green before you inspect your first session.

## 1. Install the Antigravity Plugin & Python Package
```powershell
git clone https://github.com/Rishav1996/agy-thought-drift.git "$env:USERPROFILE\.gemini\config\plugins\agy-thought-drift"
python -m pip install -e "$env:USERPROFILE\.gemini\config\plugins\agy-thought-drift"
```
Reload or enable **Thought Drift Inspector** in Antigravity's **Plugins Manager**.

## 2. Optional: Connect a Free, Private Local AI Reviewer (Ollama)
All 3 drift engines (**Planner Thought 34D**, **User Prompt 16D**, **Prompt vs Task 14D**) work out of the box with **zero external API keys**.
If you also want an AI Reviewer second opinion locally:
```powershell
# Install Ollama from https://ollama.com/download, then pull a compact fast model:
ollama pull llama3.2:3b
# (or: ollama pull qwen2.5:7b)
```
The plugin auto-detects Ollama at `http://127.0.0.1:11434`.

## 3. Optional: Connect Hugging Face Open-Source Models
If you prefer Hugging Face Inference Router instead of local Ollama:
```powershell
setx HF_TOKEN "hf_your_token_here"
```
Restart Antigravity and select **Hugging Face** in the dashboard's **Setup** page (default model: `Qwen/Qwen2.5-7B-Instruct`).

## 4. Verify Zero Blockers Inside the Dashboard
Open **Thought Drift** and click **Setup** in the top bar to run the live 5-point pre-flight check:
1. Python ≥ 3.10 & core libraries (`numpy`, `scipy`, `scikit-learn`, `ruptures`, `mcp`, `pydantic`)
2. Telemetry database (`~/.agy_thought_drift/telemetry.db`, v3 Tri-Modal schema)
3. MCP server version sync
4. Local Ollama daemon & pulled model picker
5. Hugging Face token & model selector
