---
name: safe-git-commits
description: Create safe, atomic Git commits when the user explicitly asks to commit. Use to inspect changes, preserve unrelated user work, choose logical commit boundaries, stage only intended changes, and write signed-off Conventional Commit messages.
---

# Safe Git commits

Preserve all user work and create coherent, reviewable commits. A request to edit, fix, implement, stage, or prepare changes is not permission to commit them. Create commits only when the user explicitly asks to commit.

## Safety boundary

Before editing in a Git worktree, and again before staging or committing, inspect:

```bash
git status --short
git diff
git diff --staged
```

Treat existing modifications, staged changes, and untracked files as user work unless the current task clearly created them. Do not overwrite, revert, stage, unstage, or commit unrelated changes. Never use destructive commands such as `git reset --hard`, `git clean -fd`, or a forced checkout of user files unless the user explicitly requests the destructive operation and understands what will be lost.

If unrelated changes overlap the same file or hunk and cannot be isolated safely, stop before mutating the index and explain the conflict. Do not hide unrelated staged changes inside a commit. Prefer explicit pathspecs or interactive hunk staging when they isolate the intended work safely; always review the resulting staged diff.

## Build the commit plan

Immediately before committing, review the complete state:

```bash
git status --short
git diff --stat
git diff
git diff --staged
```

Divide the authorized changes into the smallest reasonable number of logical, independently understandable commits. Optimize for coherent purpose, not commit count. One commit is correct when the task is genuinely atomic.

Use separate commits for distinct concerns such as:

- refactoring existing code before adding behavior;
- introducing a reusable core abstraction before a feature that uses it;
- unrelated configuration, build, or dependency work;
- documentation unrelated to the implementation;
- cleanup or formatting unrelated to the feature.

Keep tests with the feature or fix they directly verify. Do not split tightly coupled implementation and tests merely to produce more commits.

Each planned commit should have one clear purpose, leave the repository coherent, include its relevant tests, avoid unrelated files or hunks, and be understandable from its diff and message.

## Stage and verify each commit

Stage only the paths or hunks belonging to the next commit. Preserve pre-existing staged work that is outside the authorized change. Before committing, inspect `git diff --staged` and confirm that every staged hunk belongs to that commit. Run checks appropriate to that commit when practical.

If the index already contains unrelated staged work, do not use a plain `git commit`, because it would include all staged changes. Isolate the authorized commit without disturbing the user's index; if that cannot be done confidently, stop and ask the user how to proceed.

## Commit messages

Create every commit with:

```bash
git commit -s -m "<message>"
```

Use a short, production-style Conventional Commit message:

```text
<type>(optional-scope): <short purpose>
```

Prefer these types:

- `feat` — new behavior or capability
- `fix` — bug fix
- `refactor` — restructuring without intended behavior change
- `perf` — performance improvement
- `test` — test-only change
- `docs` — documentation-only change
- `chore` — maintenance with no better category
- `build` — dependency, package, or build change
- `ci` — CI workflow change

For dependency or version upgrades, prefer `build(deps): bump <package>`, or `chore(deps): bump <package>` when that matches the repository convention. Do not invent a `bump:` type unless the repository already uses it.

## Verify the result

After each commit, inspect what remains:

```bash
git status --short
git diff
```

Before reporting completion, inspect the resulting history:

```bash
git log --oneline -n 10
```

Report the commits created and any remaining changes. Never claim that the worktree is clean unless `git status --short` confirms it.
