---
venue: ICRA
year: 2026
repo: HRI-EU__merge
url: https://github.com/HRI-EU/merge
commit: 41f1958
paper: "MERGE: Guided Vision-Language Models for Multi-Actor Event Reasoning and Grounding in Human–Robot Interaction"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/run_demo.sh, docker/check_pipeline.py, docker/reproduce_tables.py
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: bundled (ground truth, OCAD trigger pickles and stored VLM outputs for the 16 GROUND-Eval scenes, 107 MB; scene images gated)
demo: offline MERGE pipeline plumbing check (Carma.process over 334 bundled OCAD trigger events, stubbed VLM) + upstream evaluate.py over all 12 stored method/VLM runs at delta 1/3/5 s compared to paper Tables I-III
run_command: docker build --progress=plain -t osrr/hri-eu__merge:demo . && docker run --rm --name osrr_merge -e NVIDIA_VISIBLE_DEVICES=void osrr/hri-eu__merge:demo
result: partial
result_detail: "Evaluation of shipped VLM outputs reproduces 232/243 table values (24/28 rows exact, e.g. MERGE+GPT-4o overall GS 0.42, per-role 0.56/0.68/0.53/0.70, 0.36 s/frame); 11 values off by 0.01 (Gemini VLM-only baselines only); pipeline plumbing PASS (322 VLM prompts assembled); VLM inference not run (gated GROUND images + paid API keys)"
fixes: none needed; added uv-based Dockerfile (uv.lock frozen) with libgl1/libglib2.0-0; wrapper runs upstream evaluate.py with its model/tolerance/grouping lines substituted in memory instead of hand edits
image_size: 1.92 GB
build_minutes: 1.2
work_minutes: 40
date: "2026-12-11"
---

## Summary

MERGE guides a VLM (GPT-4o, GPT-5, Gemini 2.5 Flash, Gemini 2.5 Flash video) with a lightweight
perception front-end (OCAD per-person action recognition and trigger) to produce
actor-action-object(-relation, robot-interaction) event tuples in multi-person HRI scenes. The repository
ships everything needed to re-score the paper (ground truth, OCAD pickles and every stored VLM output in
`data/scene_*/runs`), but not the scene images (GROUND dataset, request form restricted to university
researchers) and of course no API keys. The Docker demo re-runs the upstream evaluation for all 12
stored configurations and compares against paper Tables I, II and III: 232 of 243 numbers match exactly
(after 2-decimal rounding), the 11 others differ by 0.01 and all belong to the Gemini VLM-only baselines.
An offline plumbing check drives the real MERGE pipeline class (`Carma` from `scripts/merge_full.py`)
over all bundled trigger events with a stubbed VLM. Live VLM inference was not run, hence `partial`.

## Repository

- `src/merge/`: `vlm_wrapper` (OpenAI / google-genai clients), `instance_detector` (prompt assembly), `image_tools`.
- `scripts/merge_full.py` (MERGE pipeline), `scripts/baselines.py` (VLM-only and cropped variants),
  `scripts/evaluate.py` (Grounding Score = F1 of event tuples within tolerance delta; configuration by editing
  the `model` / `tolerance_s` lines), `scripts/copy_ground_eval.sh` (copies GROUND-Eval images into `data/`).
- `data/scene_001..016`: 16 scenes (sorting fruits 1P/2P/1P+R/2P+R, pouring 2P/1P+R, handover 2P/1P+R).
- Dependencies managed with uv (`pyproject.toml`, `uv.lock`); no Docker, no tests, no GPU code (all inference is remote API).

## Steps

1. Read README, scripts and package. `evaluate.py` only needs the bundled `runs/`; `merge_full.py` and
   `baselines.py` need `images/`, `object_images/`, `person_images/` from GROUND-Eval and an OpenAI/Gemini key.
2. Checked https://usa.honda-ri.com/ground: "available for non-commercial research purposes. Requesters
   must be affiliated with a university and use institutional email credentials" (request form). No API
   keys in the environment, and paid API calls are out of scope anyway.
3. Pulled the result tables from the arXiv HTML (2603.18988). Mapped stored run folders to paper rows:
   `<vlm>-0` = VLM-only, `trigger-label-full-<vlm>-0` = Ours, `trigger-label-<vlm>-0` = Ours (cropped, Table III).
   Table I uses the 8-group split in `evaluate.py`; Table II uses the 3-scenario grouping that the script
   defines first and then overrides.
4. Wrote `docker/reproduce_tables.py`: reads `scripts/evaluate.py`, substitutes the `model` and
   `tolerance_s` lines (and, for Table II, renames the second `experiments_groups` assignment), executes it,
   parses its printed F1 values and compares them with the paper (tolerance 0.0051). The GPT-4o VLM-only
   runs have no `processing_time.json`, so that runtime (0.66 s) is reported as n/a and not counted.
5. Wrote `docker/check_pipeline.py`: imports `scripts/merge_full.py` unchanged, builds `Carma` (dummy
   OpenAI key only to construct the client), replaces `instance_detector.identify_instances` with a stub,
   and feeds every bundled pickle timestamp with synthetic 512x512 frames.
6. Dockerfile: python:3.11-slim-bookworm, uv 0.8.17 copied from ghcr.io/astral-sh/uv, `uv sync --frozen`,
   apt `libgl1 libglib2.0-0 ffmpeg` for opencv-python/deface. Built first try (72 s).
7. Investigated the 0.01 mismatches with raw counts, e.g. Gemini-video VLM-only pouring 1P+R:
   TP=7, FP=74, FN=2, F1=0.1556 -> 0.16 (paper 0.15); handover 1P+R: TP=2, FP=16, FN=2, F1=0.182 -> 0.18
   (paper 0.17). These are not rounding-boundary effects, so the shipped Gemini baseline outputs probably
   differ by one or two events from those scored for the paper.

## Result

```
[check] total: 2832 pkl files, 334 trigger events, 322 VLM prompts assembled
[check] PIPELINE PLUMBING: PASS
...
===== TABLE I: GS per scenario (delta=5s) + overall GS + runtime/frame =====
GPT-4o / Ours                                  MATCH
   repro: 0.46 0.42 0.48 0.47 0.38 0.22 0.44 0.50 0.42 0.36
   paper: 0.46 0.42 0.48 0.47 0.38 0.22 0.44 0.50 0.42 0.36
GPT-5 / VLM-only                               MATCH
   repro: 0.11 0.29 0.32 0.15 0.17 0.35 0.38 0.00 0.24 5.52
   paper: 0.11 0.29 0.32 0.15 0.17 0.35 0.38 0.00 0.24 5.52
Gemini 2.5 Flash Video / VLM-only              DIFF
   repro: 0.00 0.24 0.18 0.10 0.08 0.16 0.29 0.18 0.16 2.77
   paper: 0.00 0.24 0.18 0.10 0.08 0.15 0.29 0.17 0.16 2.77
...
===== TABLE II: per-role GS ... =====
GPT-4o / Ours                                  MATCH
   repro: 0.64 0.68 0.49 0.71 0.36 0.56 0.46 0.56 0.46 0.85 0.85 0.85 0.56 0.68 0.53 0.70
Gemini 2.5 Flash / VLM-only                    DIFF   (HA spatial/robot 0.19 vs 0.18)
Gemini 2.5 Flash Video / VLM-only              DIFF   (PO action/object/spatial, HA object/spatial/robot +0.01)
...
===== TABLE III: overall GS for delta = 1s / 3s / 5s =====
GPT-4o / Ours (cropped)                        MATCH
   repro: 0.36 0.52 0.56
Gemini 2.5 Flash Video / VLM-only              DIFF
   repro: 0.15 0.16 0.16
   paper: 0.14 0.16 0.16
[demo] rows matching paper (all values within rounding): 24/28; values matching: 232/243
[demo] RESULT: PARTIAL
```

All "Ours" (MERGE) rows for all four VLMs, all GPT rows, and all cropped-variant rows match exactly. The
headline claim (MERGE roughly doubles the VLM-only GS: 0.42 vs 0.23 for GPT-4o, 0.35 vs 0.10 for Gemini
Flash) is reproduced from the shipped outputs. The verbatim `python scripts/evaluate.py` prints the paper's
default row `0.46 & 0.42 & 0.48 & 0.47 & 0.38 & 0.22 & 0.44 & 0.50 & 0.42 & 0.36`.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/HRI-EU__merge.git
cd HRI-EU__merge
docker build --progress=plain -t osrr/hri-eu__merge:demo .
docker run --rm --name osrr_merge osrr/hri-eu__merge:demo                     # demo, ends with [demo] RESULT
docker run --rm osrr/hri-eu__merge:demo python scripts/evaluate.py             # upstream evaluation verbatim
# Full pipeline (GROUND-Eval from the Honda request form, paid API key):
docker run --rm -e OPENAI_API_KEY=<key> -v <ground>/GROUND-eval:/ground osrr/hri-eu__merge:demo \
  bash -c "bash scripts/copy_ground_eval.sh /ground && python scripts/merge_full.py"
```

(On a host whose default Docker runtime is nvidia, add `-e NVIDIA_VISIBLE_DEVICES=void`; no GPU is used.)

## Limitations / notes

- The VLM inference itself (MERGE and baselines) was not run: it needs the GROUND-Eval scene and object
  images (gated, university affiliation required) and paid OpenAI/Gemini API access. Re-running would also
  not be bit-exact because hosted model versions change. CPU-only throughout; no GPU path exists or is needed.
- `scripts/merge_full.py` defaults to `show_images = True` (OpenCV window, blocks on keypress) and
  `write_results = False`; headless use needs those two flags edited.
- The GPT-4o VLM-only runs lack `processing_time.json`, so the 0.66 s runtime in Table I cannot be recomputed.
- README links `./examples/evaluate.py#L312` but the file is `scripts/evaluate.py`.
- `pydantic` is imported in `vlm_wrapper/base.py` but only arrives transitively (openai / google-genai).
- Plumbing check uses synthetic black frames and an empty object set, so it validates trigger-gated prompt
  assembly only (334 trigger events, 322 prompts: several persons triggering at the same timestamp share one prompt).
