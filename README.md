# Anvil Code

**An autonomous coding agent for your terminal that runs on your own LLM server.**

Point it at any OpenAI-compatible endpoint (vLLM, Ollama, LM Studio, a hosted API) and it reads your code, edits files, runs commands and reports back, with the approvals and safeguards you would expect from a commercial coding assistant. No vendor API required, so it works inside air-gapped and regulated networks.

[한국어 README](README.ko.md) · [Full guide (Korean)](INTRODUCTION.md) · [Architecture](docs/anvil-code-architecture.md)

![Anvil Code fixing a failing test](docs/demo.gif)

<sub>Recorded against a scripted model server; every tool call in the clip ran for real.</sub>

## Why Anvil Code

- **Runs where your data lives.** Any OpenAI-compatible server works, including small open-weight models served on-premises. Ships as a single-file executable for Linux and Windows, no Python install needed, and its evaluation extras can be installed offline.
- **Autonomy you can trust.** Commands that change state wait for approval; `rm`, `git push` and `curl` are asked every time. A file can only be edited after it has been read, and every edit is snapshotted so you can rewind the conversation, the files, or both.
- **Built for long sessions.** The context is compacted automatically before it overflows. If a stream breaks, partial output is kept and finished tool calls are never replayed; stalled models are retried. A 100-turn stress test keeps memory and screen state bounded.
- **Improvements you can measure.** A bundled suite of 20 tasks (bug fixes, features, multi-file edits, search, git, "don't touch that file") is graded only on the result, so every prompt, tool or model change can be compared before and after on pass rate, tool calls and tokens.
- **RAG evaluation built in.** `anvil qa-eval` scores question-answering services on the four standard RAGAS metrics (Context Recall, Context Precision, Faithfulness, Factual Correctness), with Korean judge prompts, human-agreement checks and score-stability checks.
- **Feels familiar.** Keyboard shortcuts, slash commands, plan mode, todo lists and sub-agents work the way users of modern coding assistants expect, and `anvil -p` runs headless for scripts and CI.

## Quick start

Download a single-file executable for Linux or Windows from [Releases](https://github.com/RionHwang0/anvil-code/releases), or run from source:


```bash
git clone https://github.com/RionHwang0/anvil-code
cd anvil-code
pip install -r requirements.txt

export OPENAI_BASE_URL=http://localhost:8000/v1   # your server
export OPENAI_API_KEY=any-string
export OPENAI_MODEL=qwen-3.6-35b                  # any model it serves

python bin/anvil                      # interactive terminal UI
python bin/anvil -p "explain this repo"   # one headless run
```

Settings can also live in `.env.local` (see [.env.example](.env.example)).

## Features

| Area | What you get |
|---|---|
| Agent loop | ReAct-style loop with no fixed round limit, parallel read-only tools, streaming output |
| Tools | `Bash`, `Read`, `Write`, `Edit`, `ApplyPatch`, `Glob`, `Grep`, `LS`, `Task` (sub-agents), plus todo, question and plan-approval tools |
| Permissions | Four modes (default → accept edits → plan/read-only → approvals off), standing rules, deny lists |
| Sessions | Resume, rewind to any earlier message, per-project memory file |
| Headless | `-p`, `--json`, `--output-format stream-json`, `--max-turns`, stdin input |
| Documents | Reads PDF and Office files; optional OCR endpoint for images |
| Evaluation | `evals/` coding-task suite, `anvil qa-eval` for RAG services |

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party attributions.
