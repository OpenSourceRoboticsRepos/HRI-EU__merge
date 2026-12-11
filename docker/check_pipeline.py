#!/usr/bin/env python3
"""Offline plumbing check of the MERGE pipeline (scripts/merge_full.py).

The real pipeline needs (a) the gated GROUND-Eval images (scene frames and
object crops, request form at https://usa.honda-ri.com/ground) and (b) a paid
OpenAI/Gemini API key.  Neither is available here, so this check:
  * imports the package and scripts/merge_full.py unchanged,
  * loads every bundled person_actions/*.pkl (the OCAD action-trigger output,
    i.e. the 'guidance' MERGE gives the VLM) and counts trigger events,
  * drives Carma.process() for each scene over the trigger timestamps with
    synthetic 512x512 scene frames and a stubbed VLM call that records the
    multimodal prompt (images + captions) MERGE would send.
"""
import glob
import importlib.util
import os
import pickle
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("OPENAI_API_KEY", "sk-offline-dummy")  # only to construct the client; never used

spec = importlib.util.spec_from_file_location("merge_full", os.path.join(REPO, "scripts", "merge_full.py"))
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)

calls = []


def fake_identify(images, image_captions=None, response_format=None, video_images=None):
    calls.append((len(images), list(image_captions)))
    return "{}"


total_pkls = total_trig = total_prompts = 0
ok = True
for scene in sorted(glob.glob(os.path.join(REPO, "data", "scene_*"))):
    pkls = sorted(glob.glob(os.path.join(scene, "person_actions", "*.pkl")))
    carma = mf.Carma(object_images={}, use_ocad_labels=True, use_ocad_trigger=True, model="gpt-4o")
    carma.instance_detector.identify_instances = fake_identify
    trig = 0
    n_before = len(calls)
    timestamps = sorted({os.path.basename(p).split("_id_")[0] for p in pkls})
    for ts in timestamps:
        person_actions = {}
        for p in pkls:
            if os.path.basename(p).startswith(ts + "_id_"):
                for pid, data in mf.load_pickle(p).items():
                    if data[-1]["trigger"]:
                        img = data[-1]["image"]
                        assert isinstance(img, np.ndarray) and img.ndim == 3, (p, type(img))
                        person_actions[pid] = {"image": img, "action": data[-1]["action"]}
                        trig += 1
        frame = np.zeros((512, 512, 3), np.uint8)
        quad = carma.add_image(frame)
        carma.process(quad, person_actions, show_images=False)
    n_prompts = len(calls) - n_before
    total_pkls += len(pkls)
    total_trig += trig
    total_prompts += n_prompts
    print("[check] %-22s pkls=%4d trigger_events=%3d vlm_prompts=%3d" % (os.path.basename(scene), len(pkls), trig, n_prompts))
    if n_prompts == 0:
        ok = False

if calls:
    n_img, caps = calls[0]
    print("[check] example prompt: %d images, captions=%s" % (n_img, caps))
print("[check] total: %d pkl files, %d trigger events, %d VLM prompts assembled" % (total_pkls, total_trig, total_prompts))
print("[check] PIPELINE PLUMBING: %s" % ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
