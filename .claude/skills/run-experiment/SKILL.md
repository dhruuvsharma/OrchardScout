---
name: run-experiment
description: Protocol for running OrchardScout evaluations on the home PC GPU (autonomous explore runs, VO and depth evaluations, held-out rounds), so results stay comparable and honest. Use whenever launching runs whose numbers will be compared, reported or used to choose between versions.
---

# Running experiments

## Before

1. Commit the code to be tested and note `git rev-parse --short HEAD`. Runs from uncommitted
   code cannot be reported.
2. Development or held out? Held-out orchards must be fresh: check the seed registry in
   `docs/knowledge/experiments.md` and use new seeds only. Freeze the code (no edits) for the
   whole held-out round.
3. Check the GPU: `nvidia-smi`. About 3 camera-only agents fit in 8 GB at once; measure the
   first time on this PC and update CLAUDE.md if it differs.

## Run

- One autonomous run:
  `.venv\Scripts\python scripts\run_explore.py --size <small|medium|large> --seed <n> --start <alley|edge> --out runs\<experiment>`
  Add `--depth gt --pose gt` for the perfect-sensing upper bound, `--video` for a video,
  `--tag <t>` to tell variants apart. Ablations: `--no-compass`, `--no-lattice`,
  `--no-landmark`, `--no-correct`.
- Run in the background with stdout to `runs\<experiment>\<run>.log`, and check on it when
  notified rather than polling.
- Camera-only runs are not repeatable (GPU inference): judge a change on several orchards, and
  call a difference of one or two orchards noise unless it repeats.

## After

1. Summarise: `.venv\Scripts\python scripts\summarize.py runs\<experiment> --out runs\<experiment>\summary`.
2. Read the per-run JSON for failures (stuck, early stop, contacts, large drift) and find each
   cause before changing code.
3. Log it with the `kb-update` skill: an `experiments.md` entry (date, commit, command, seeds,
   results, conclusion), the seed registry, and `failures.md` for new failure modes.
4. Report failures as they happened. A held-out failure that gets fixed turns those orchards
   into development orchards; the next held-out round needs new seeds.
5. Keep `runs/` out of git; copy only curated figures to `docs/images`.
