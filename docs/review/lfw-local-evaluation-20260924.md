# LFW local dataset evaluation — 2026-09-24

Board card: `face-dataset-enroll`. Dataset acquisition and an exploratory local
face-service evaluation are complete. This is not an end-to-end enrollment or
anti-spoof certification.

## Dataset and provenance

Downloaded **13,233 original LFW images** (not funneled), plus `pairsDevTest.txt`
which contains 500 genuine and 500 impostor pairs. The archive is 180,566,744 bytes.
The files were verified against SHA-256 hashes published in the
[scikit-learn downloader](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py).

The [Figshare mirror](https://figshare.com/articles/dataset/lfw_tgz/3829986)
lists CC BY 4.0 in its API metadata. That describes the mirror's stated license;
it is not a blanket determination of rights in every original face photograph.
The original UMass website was unavailable during this check. This work uses the
files locally for evaluation, does not redistribute them, and does not claim that
availability alone establishes commercial or personal-data compliance.

Dataset authors: Gary B. Huang, Manu Ramesh, Tamara Berg and Erik Learned-Miller,
*Labeled Faces in the Wild: A Database for Studying Face Recognition in
Unconstrained Environments*, UMass technical report 07-49 (2007).
[Original paper](https://people.cs.umass.edu/~elm/papers/lfw.pdf).

Local artifacts (all under ignored `.build/datasets/lfw/`):

- `lfw/`: original JPEG files.
- `manifest.json`: source URLs, file hashes and extracted image count.
- `source-metadata.json`: saved Figshare publisher metadata.
- `evaluation-200.json`: aggregate metrics and runtime versions; no embeddings.

## Reproduce

```powershell
.\venv\Scripts\python.exe scripts/prepare_lfw.py
.\venv\Scripts\python.exe scripts/calibrate_thresholds.py --lfw-dir .build/datasets/lfw/lfw --pairs .build/datasets/lfw/pairsDevTest.txt --limit-per-class 100 --output .build/datasets/lfw/evaluation-next.json
```

Selects the first 100 genuine and first 100 impostor development-test pairs.
This is deterministic but not a random or population-representative sample.
Uses the actual application `extract_embedding` and `cosine_similarity`:
CLAHE + OpenCV detector + FaceNet512. Python 3.11.9, DeepFace 0.0.93,
TensorFlow 2.15.0, OpenCV 4.11.0 and NumPy 1.26.4.

## Results

188 of 200 pairs were evaluable: 94 genuine and 94 impostor. Six pairs per class
were excluded because embedding extraction failed; 12 images raised ValueError.
The report records error classes, not enough detail to attribute every failure
to a specific detection cause.

| Similarity threshold | False matches / impostor pairs | Missed matches / genuine pairs |
|---|---:|---:|
| 0.65 (duplicate reference) | 0 / 94 (0%) | 48 / 94 (51.06%) |
| 0.70 (same-device reference) | 0 / 94 (0%) | 53 / 94 (56.38%) |
| 0.80 (self-verify/new-device reference) | 0 / 94 (0%) | 78 / 94 (82.98%) |

These rates condition on successful extraction. Zero observed false matches
across only 94 impostor pairs does not demonstrate a zero false-match risk.
The large missed-match counts warrant investigation with actual enrollment and
check-in images before deciding whether thresholds need adjustment. LFW images
vary in capture conditions, while the application also uses multiple references;
these pairwise numbers are not production enrollment rejection rates.

No production thresholds were changed. Dataset processing did not initialize a
Supabase client or write images/embeddings to the application database. It does
not test browser challenges, liveness, anti-spoof, enrollment API completion,
or the identity-continuity issue identified separately.
