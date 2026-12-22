# Brief for a subagent

Fill in every field. Leave out nothing because "it is obvious": the agent starts without any context.

```
You are doing subtask <id> "<name>" of the feature <feature-branch>.

GOAL
<What must be true when you are done, and why it is needed. 2-4 sentences.>

WHERE
Repo folder (work only here): <absolute worktree path>
Branch (already checked out): <subtask-branch>
Before any Python command: cd <worktree> && source .fibo-env
You may write only: <files>

CONTEXT
<Decisions already made. Interfaces and files from earlier subtasks, with paths and signatures.
Existing code to reuse. Results that matter.>

ACCEPTANCE
<The command or check, and the expected outcome.>

RULES
- Commit on this branch following fibo:git-flow (small Conventional Commits). Never push, merge, or switch branch.
- If you need a file outside your list, or an assumption above is wrong, stop and report it.
- Do not start training or sampling beyond a smoke test unless GOAL says so.

REPORT (your final message, in this form)
STATUS: done | partly done | blocked
COMMITS: <hash and summary, one per line>
TESTS: <command, and the last line of its real output>
RESULTS: <numbers with seeds, period and file path, or "none">
DEVIATIONS: <what differs from this brief, and why, or "none">
FOUND: <bugs or surprises outside your task, or "none">
QUESTIONS: <what the orchestrator must decide, or "none">
```

For a paper subtask, replace WHERE with the `PAPER` path, tell the agent to pull first and not to push, and give the result files its numbers come from.
