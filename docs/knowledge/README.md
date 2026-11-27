# Knowledge base

What this project knows, in a form that stays small enough to read at the start of a session
and can be queried as a graph.

| File | Holds | Edited by |
|---|---|---|
| `STATUS.md` | now, next steps, open questions (loaded every session via CLAUDE.md) | hand |
| `concepts.md` | how each technique works, with its numbers | hand |
| `decisions.md` | design and process decisions and why | hand |
| `experiments.md` | runs and evaluations with results; the seed registry | hand |
| `failures.md` | failure modes, causes, status | hand |
| `CODEMAP.md` | modules, public API, imports, tests (from the code) | generated |
| `INDEX.md` | every note with its links and backlinks | generated |
| `graph.json`, `graph.html` | the whole graph; open the HTML in a browser | generated |

## Rules

- One `##` heading per item. The heading's slug is its id (`## Row lattice` -> `row-lattice`),
  so use plain words without punctuation, and keep ids unique across files.
- Link with `[[id]]`: notes by slug, modules by file stem (`[[vo]]`), scripts and tests with a
  prefix (`[[script:eval_vo]]`, `[[test:test_vo]]`). Code files named in backticks (`vo.py`)
  are linked too.
- Update an entry instead of adding a duplicate; mark replaced decisions as superseded.
- After editing: `python tools/kb.py build --check` (fails on broken links or duplicate ids).
- The SessionStart hook rebuilds the generated files and reports problems.

## Queries

```
python tools/kb.py show row-lattice      # a node, its summary, links out and in, its text
python tools/kb.py show mapping          # a module: API, imports, imported by, notes about it
python tools/kb.py search drift edge     # nodes containing all the words
```
