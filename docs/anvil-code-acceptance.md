# Anvil Code Acceptance Evidence

## Supported Surface

- Product name: `Anvil Code`
- Runtime directory: `.anvil-code`
- Entry point: `bin/anvil` or `python assistant.py`
- Python: 3.10 or newer
- Provider: OpenAI-compatible Chat Completions API
- Default internal profile: `qwen-3.6-35b`
- UI: Textual terminal application

`assistant.py` is the entry script; the program is the `anvil_code` package
(see `anvil-code-architecture.md`). There is one runtime, so CLI, provider
recovery, permissions, and tool execution cannot drift between implementations.

## Verification

```bash
python -m pip install -r requirements-dev.txt
python scripts/verify_anvil_code.py
```

Fast checks without the full test suite:

```bash
python scripts/verify_anvil_code.py --skip-tests
```

Live model acceptance with hidden key input:

```bash
python scripts/verify_anvil_code.py --live --model "$OPENAI_MODEL"
```

The live key is passed through standard input and is not written to project
files or command arguments.

## Required Gates

1. Python compilation and Ruff correctness checks pass.
2. `assistant.py --self-check --json` reports `ok: true`.
3. `bin/anvil --version --json` reports `Anvil Code`.
4. The complete pytest suite passes on macOS and Ubuntu.
5. Packages are made from tracked files only (`git archive`), so `.env*`,
   virtual environments, caches, build outputs, and local runtime state stay out.
