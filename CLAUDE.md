# OrchardScout

Camera-only drone exploration of an orchard of unknown size, in MuJoCo. One RGB camera ->
Depth Anything V2 (metric) -> ground-plane rescale (known 1.0 m flight height) -> KLT + PnP
visual odometry -> trunk map + occupancy grid, with drift correction from orchard structure ->
frontier explorer -> size estimate (rows, spacing, extent), plus a 3-D voxel map (cubes
coloured by height), image filters and a drone <-> ground-station UDP video link
(`orchardscout/link`). README.md has the results, the design and what did not work.

@docs/knowledge/STATUS.md

## Orientation

- Code map (generated): `docs/knowledge/CODEMAP.md`: every module's purpose, API, imports and tests.
- Knowledge graph: `python tools/kb.py show <id>` (e.g. `row-lattice`, `mapping`,
  `script:eval_vo`), `python tools/kb.py search <words>`. Notes: `docs/knowledge/`
  (concepts, decisions, experiments, failures). Read the relevant notes before changing a
  subsystem; they record why things are the way they are.
- Pipeline entry points: `orchardscout/agent.py` (everything on the drone, one `step()`),
  `scripts/run_explore.py` (an autonomous run), `scripts/eval_vo.py`, `scripts/eval_depth.py`.

## Environment (home PC)

- Windows 10; RTX 2060 SUPER 8 GB (Turing: fp16 tensor cores, no bf16); i5-9600K; 16 GB RAM.
  C: is nearly full: keep data, caches and runs on D:.
- Venv `.venv` (Python 3.12, torch 2.7.1+cu128, opencv < 5, mujoco < 4, transformers < 5).
  Always call `.venv\Scripts\python` (or `.venv/Scripts/python` from bash). Recreate with
  `tools\setup_env.cmd`.
- Hugging Face cache `D:\Cache\huggingface` (depth model already there). This PC's Wi-Fi
  corrupts long downloads: prefer `D:\Cache\wheels` and resumable downloads.

## Commands

```
.venv\Scripts\python scripts\check_env.py                                   # versions, GPU, render test
.venv\Scripts\python scripts\run_explore.py --size medium --seed 0 --start alley --video --out runs\explore
.venv\Scripts\python scripts\run_explore.py --size medium --seed 0 --depth gt --pose gt  # perfect-sensing bound
.venv\Scripts\python scripts\summarize.py runs\explore --out runs\explore\summary
.venv\Scripts\python scripts\eval_vo.py --size medium --seed 2 --alleys 3
.venv\Scripts\python scripts\run_networked.py --world farm --size small --seed 0 --out runs\net  # drone + ground station over UDP
.venv\Scripts\python scripts\make_update_video.py --record runs\video\rec --flight runs\video\net_farm_small2_lockstep_wifi  # dashboard video (record: run_networked.py ... -- --record DIR)
.venv\Scripts\python scripts\ground_station.py --link video --video fpv.mp4 --every 1 --width 360 --vfov 70 --level roll --pitch 9 --no-rows --no-explore --model da2-large --record runs\fpv\rec  # banking FPV video (then make_fpv_video.py)
.venv\Scripts\python scripts\eval_3d.py --size small --seed 2 --alleys 2      # 3-D voxel map vs truth (farm world)
.venv\Scripts\python scripts\eval_filters.py --size small --seed 2           # image filters vs truth
.venv\Scripts\python tools\fetch_model.py depth-anything/DA3METRIC-LARGE      # resumable model download (D:\Cache\models)
.venv\Scripts\python -m pytest -q                                           # 104 tests, ~40 s
.venv\Scripts\ruff check .
.venv\Scripts\python tools\kb.py build --check                              # knowledge graph
```

## Rules

- Simulator ground truth scores runs; it is never an agent input (except the explicit
  `--depth gt` / `--pose gt` diagnostics).
- README numbers belong to the frozen reference code. Do not change them without re-running the
  protocol: commit first, then fresh seeds only (seed registry in `docs/knowledge/experiments.md`),
  and report failures as they happened.
- The only prior is the known flight height. A new prior must be stated in the README.
- Camera-only runs are not bit-for-bit repeatable (GPU inference): compare several orchards, not
  one run.
- Long runs: in the background, outputs in `runs/<experiment>/` (git-ignored), with the command
  and commit logged. Check `nvidia-smi` before starting; about 3 camera-only agents fit at once.
- After an experiment, a decision, or a new or fixed failure mode: update `docs/knowledge`
  (skill `kb-update`) and STATUS.md. Protocol for runs: skill `run-experiment`.
- Style: ruff (line length 100, py310), docstrings at the top of every module (they feed
  CODEMAP), tests in `tests/` for new logic. Keep README prose plain and exact.
- Git: small commits with descriptive messages; never force-push; ask before pushing or changing
  the repository's visibility.
