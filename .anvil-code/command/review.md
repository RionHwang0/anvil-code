---
description: Review current workspace changes for bugs and risks
agent: review
---

Review the current workspace changes with a code-review stance.

Prioritize concrete bugs, regressions, security risks, and missing tests.
Lead with findings ordered by severity. Include file and line references when possible.
If there are no issues, say that clearly and mention residual test risk.

## Workspace Status

!`git status --short 2>/dev/null || true`

## Current Branch

!`git branch --show-current 2>/dev/null || true`

## Diff Summary

!`git diff --stat 2>/dev/null || true`

## Staged Diff

!`git diff --cached -- 2>/dev/null || true`

## Unstaged Diff

!`git diff 2>/dev/null || true`

## Untracked Files

!`git ls-files --others --exclude-standard 2>/dev/null || true`

$ARGUMENTS
