# CLAUDE.md

## What this is

MERGE (ICRA 2026, Deigmoeller et al., arXiv:2603.18988): guided Vision-Language Models for multi-actor
event reasoning and grounding in human-robot interaction. A lightweight perception front-end (OCAD:
per-person action recognition + trigger, shipped as `data/scene_*/person_actions/*.pkl`) decides *when*
to query a VLM (GPT-4o, GPT-5, Gemini 2.5 Flash, Gemini 2.5 Flash video). The VLM receives object crops,
person crops captioned with id + candidate action, and the last four scene frames, and returns
actor-action-object(-spatial relation, robot interaction) tuples, written as one JSON per event.
Evaluation compares these events with `ground_truth.json` within a temporal tolerance delta and
reports a Grounding Score (F1).

## Layout

- `src/merge/vlm_wrapper/` - `VLMWrapper.get_model()` -> `GPT4` (openai) or `Gemini` (google-genai). Needs `OPENAI_API_KEY` / `GEMINI_API_KEY`.
- `src/merge/instance_detector/` - `InstanceDetector`: prompt assembly (pre/post text) + VLM call.
- `src/merge/image_tools/` - OpenCV/PIL helpers (stitching, scaling, base64, mp4 for video mode).
- `scripts/merge_full.py` - MERGE pipeline (`Carma` class); writes `data/<scene>/runs/trigger-label-full-<vlm>-<iter>/`.
- `scripts/baselines.py` - VLM-only baselines and cropped-person variant (`<vlm>-0`, `trigger-label-<vlm>-0`).
- `scripts/evaluate.py` - evaluation; config = `model = ...` and `tolerance_s = ...` lines in `__main__`; prints per-group F1, overall F1, per-role F1, runtime/frame and LaTeX rows.
- `scripts/copy_ground_eval.sh` - copies images/object_images/person_images from the GROUND-Eval dataset into `data/`.
- `data/scene_001..016/` - bundled: ground truth, OCAD pickles, and all stored VLM outputs (`runs/`). Scene images are NOT bundled (GROUND dataset, request form, university affiliation required).

Folder-name to paper-row mapping: `<vlm>-0` = VLM-only, `trigger-label-full-<vlm>-0` = Ours,
`trigger-label-<vlm>-0` = Ours (cropped) (Table III).

## Build / run (native)

```bash
uv venv && uv sync
uv run scripts/evaluate.py      # paper numbers from stored outputs, no keys needed
uv run scripts/merge_full.py    # needs GROUND images + API key
```

## Docker (replication)

- `Dockerfile` (python:3.11-slim-bookworm + uv 0.8.17, `uv sync --frozen` from upstream `uv.lock`), CPU only.
- `docker/run_demo.sh` (default CMD): `docker/check_pipeline.py` (imports `scripts/merge_full.py`, drives
  `Carma.process` over all bundled OCAD trigger events with synthetic frames and a stubbed VLM call) +
  `docker/reproduce_tables.py` (executes the upstream `scripts/evaluate.py` for all 12 stored configurations
  and delta = 1/3/5 s, compares with paper Tables I-III). Prints `[demo] RESULT: PASS|PARTIAL|FAIL`.

```bash
docker build --progress=plain -t osrr/hri-eu__merge:demo .
docker run --rm --name osrr_merge -e NVIDIA_VISIBLE_DEVICES=void osrr/hri-eu__merge:demo
```
