---
name: kb-update
description: Record what was learned in the OrchardScout knowledge base (docs/knowledge) after an experiment, a design decision, a new or fixed failure mode, or a change of plan, and keep STATUS.md current. Use before finishing any session that changed code or produced results, or when the Stop hook asks for it.
---

# Updating the knowledge base

1. Choose the file:
   - `experiments.md`: a run or evaluation with numbers. Also update the seed registry if new
     orchard seeds were run.
   - `decisions.md`: a choice and why (also process choices).
   - `failures.md`: a failure mode, its cause and status; mark fixed ones with the commit.
   - `concepts.md`: how a technique works, when you add or change one.
   - `STATUS.md`: now / next steps / open questions. It is loaded every session, so keep it
     under about 50 lines and move details to the other files.
2. Add or edit a `## Heading` in plain words (no punctuation): its slug becomes the node id.
   Use these fields:
   - experiment: Date, Commit, Command, Seeds, Result (numbers), Conclusion.
   - decision: Date, Decision, Why, Alternatives, Revisit when.
   - failure: Seen in, What happened, Cause, Status.
3. Link with `[[id]]`: modules by file stem (`[[vo]]`, `[[mapping]]`), scripts as
   `[[script:eval_vo]]`, notes by slug (`[[row-lattice]]`). Check ids with
   `python tools/kb.py search <words>`.
4. Prefer updating an existing entry over adding a near-duplicate. Mark replaced decisions
   "Superseded by [[new-id]]".
5. Run `.venv\Scripts\python tools\kb.py build --check` and fix any broken links or duplicate
   ids. Commit the notes together with the code they describe.

Write facts, numbers and causes, not narration. If a result is not reproducible or not yet
understood, say so.
