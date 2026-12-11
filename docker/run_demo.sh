#!/usr/bin/env bash
# Headless MERGE replication demo:
#  1) offline plumbing check of the MERGE pipeline (bundled OCAD trigger pickles, stubbed VLM)
#  2) upstream evaluation on the bundled VLM outputs (data/scene_*/runs) vs paper Tables I-III
set -uo pipefail
cd /workspace/merge
echo "[demo] step 1/2: pipeline plumbing check"
python docker/check_pipeline.py; c1=$?
echo
echo "[demo] step 2/2: reproduce paper tables from stored outputs"
python docker/reproduce_tables.py | tee /tmp/tables.log; c2=${PIPESTATUS[0]}
res=$(grep -o 'RESULT: [A-Z]*' /tmp/tables.log | tail -1 | cut -d' ' -f2)
if [[ $c1 -ne 0 || $c2 -ne 0 ]]; then res=FAIL; fi
echo "[demo] RESULT: ${res:-FAIL}"
[[ "$res" != FAIL ]]
