---
description: Draft a precise commit message from current changes
---

Draft a concise commit message for the current changes.

Rules:

- Use a clear prefix such as `core:`, `runtime:`, `docs:`, `test:`, or `wip:`.
- Prefer why the change matters to the user or maintainer.
- Avoid vague messages such as "improve assistant".
- Do not commit anything. Only propose the message.

## Git Status

!`git status --short 2>/dev/null || true`

## Staged Diff

!`git diff --cached 2>/dev/null || true`

## Unstaged Diff

!`git diff 2>/dev/null || true`

$ARGUMENTS

