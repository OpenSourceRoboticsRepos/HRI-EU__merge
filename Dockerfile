# MERGE (ICRA 2026) replication image -- CPU only, no API keys needed for the default demo.
#
# Build:
#   docker build --progress=plain -t osrr/hri-eu__merge:demo .
# Run the default demo (plumbing check + paper Tables I-III from the bundled VLM outputs):
#   docker run --rm --name osrr_merge -e NVIDIA_VISIBLE_DEVICES=void osrr/hri-eu__merge:demo
# Upstream evaluation script, verbatim (MERGE + GPT-4o, delta = 5 s):
#   docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/hri-eu__merge:demo python scripts/evaluate.py
# Full pipeline (needs the gated GROUND dataset and a paid API key; edit write_results/show_images
# in scripts/merge_full.py, show_images=True needs a display):
#   docker run --rm -e OPENAI_API_KEY=... -v <ground>/GROUND-eval:/ground osrr/hri-eu__merge:demo \
#     bash -c "bash scripts/copy_ground_eval.sh /ground && python scripts/merge_full.py"
FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 MPLBACKEND=Agg
WORKDIR /workspace/merge
# dependencies first (cached layer), from the upstream lock file
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-dev
COPY . .
RUN uv sync --frozen --no-dev && python -c "import merge, cv2, openai, google.genai; print('imports ok')"

CMD ["bash", "docker/run_demo.sh"]
