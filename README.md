# Matching Faces and Voices: Our Entry to the FLAG 2027 Challenge

This is the code of our entry to the FLAG 2027 challenge (Face-Voice Association across Languages and Gender,
IEEE ICASSP 2027). It is also our semester project for SE-807 Machine Learning at SEECS, NUST.

The system gets a face photo and a voice clip and gives a distance. A low distance means the face and the voice
probably belong to the same person. The challenge gives training data labelled as English only. It tests on English
(heard) and on Bengali (unheard), with standard pairs and with pairs where the face and the voice have the same
gender.

## How it works

The system has three steps.

1. **Borrow.** Seven frozen public models turn a face and a voice into numbers. Two are for faces (CLIP ViT-L/14 and
   VGG-Face) and five are for voices (ECAPA-TDNN, ResNet-34-TDNN, WavLM Base+, ReDimNet2 and ECAPA2). We also add 32
   face measurements, taken with the help of InsightFace. We train none of these. In the code each of the eight is
   called an *expert*.
2. **Train.** Two small networks, the heads, learn to match the face numbers with the voice numbers.
   - The **linear head** ([`voxvisage/deep.py`](voxvisage/deep.py), called the deep head in the code) maps the face
     and the voice to 128 numbers each and compares them by cosine similarity.
   - **HELM** ([`voxvisage/helm.py`](voxvisage/helm.py)) is our own design. It splits each face and each voice into
     an identity part and a traits part, and three scorers judge each pair.

   Each head is first pretrained on about 17,000 outside people from VoxCeleb2 and VoxBlink2. Then it is fine-tuned
   on the 70 training people of the challenge.
3. **Average.** Each head is trained 15 times with different seeds, and the runs are averaged. The two heads are then
   combined with a geometric mean ([`voxvisage/fuse.py`](voxvisage/fuse.py)), which has no weights to fit.

## Results

Equal error rate (EER) in %, the average of the four tracks. Lower is better.

| System | Configuration | Dev | Test |
|---|---|---:|---:|
| Baseline of the organizers (FOP) | | 36.92 | 35.32 |
| Pretrained on VoxCeleb2 only | `configs/fallback.json` | 17.73 | 24.07 |
| Pools A and B together, our choice when the dev phase closed | `configs/final.json` | 16.61 | 22.44 |
| Pool B, first build (seeds 42 to 56) | | 16.94 | 22.71 |
| **Pool B, seeds 57 to 71: our best submission** | `configs/pool_b_seeds57.json` | – | **21.65** |

Pool A has 12,232 outside people and pool B has 16,978. A *build* is one set of 30 runs, 15 for each head.

One score can be lucky. Eight builds of the pool B recipe on different seeds scored 21.65% to 23.20% on test, and
their average is 22.28%. Our best submission is the best of these eight.

On the test set the best submission scores 18.88% (English) and 14.21% (Bengali) on standard pairs, and 28.37% and
25.14% on same-gender pairs.

## What is here

| Part | Where |
|---|---|
| Getting the numbers from the frozen models | [`voxvisage/extract/`](voxvisage/extract/) |
| The two heads | [`voxvisage/deep.py`](voxvisage/deep.py), [`voxvisage/helm.py`](voxvisage/helm.py) |
| Pretraining and fine-tuning | [`voxvisage/training.py`](voxvisage/training.py), [`voxvisage/external.py`](voxvisage/external.py) |
| Scoring pairs and combining the heads | [`voxvisage/scoring.py`](voxvisage/scoring.py), [`voxvisage/fuse.py`](voxvisage/fuse.py) |
| The EER | [`voxvisage/metrics.py`](voxvisage/metrics.py) |
| The three systems of the table | [`configs/`](configs/) |
| Tests on small made-up data | [`tests/`](tests/) |
| The live demo of the project | [`demo/`](demo/) |
| All commands and settings | [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md) |
| The models and data we used, and the challenge rules | [docs/MODELS_AND_DATA.md](docs/MODELS_AND_DATA.md) |

## What is not here

- **The challenge's data.** They belong to the organizers and may not be shared.
- **The outside clips and their features,** and the scripts that downloaded and filtered them. The clips are cut from
  other people's videos.
- **The saved heads.** They are too large for git (about 180 MB for the best submission).
- **The weights of the frozen models.** They are downloaded from their sources on first use.

## Install

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

This installs what training and scoring need. The tests need no data and take under a minute on a CPU. The frozen
models need more libraries, in four separate environments ([docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md)).

## Run

```bash
# 1. numbers from the frozen models, here three of them for the test set
python -m voxvisage extract --expert clip_face vggface_dag ecapa2 --tracks data/raw/eval_set --cache data/cache

# 2. pretrain each head on the outside people, one model per seed
python -m voxvisage pretrain-helm --data data --cache data/cache --sets <sets> --one-group voxblink2 \
    --seeds 57-71 --epochs 20,20 --out stage1/helm_pool_b_seeds57 --device cuda
python -m voxvisage pretrain-deep --data data --cache data/cache --sets <sets> --one-group voxblink2 \
    --seeds 57-71 --out stage1/deep_pool_b_seeds57 --device cuda

# 3. fine-tune on the challenge's 70 training people and save the heads
python -m voxvisage finetune-helm --raw data/raw --cache data/cache --stage1 stage1/helm_pool_b_seeds57 \
    --seeds 57-71 --epochs 7 --out models/helm/helm_pool_b_seeds57 --device cuda
python -m voxvisage finetune-deep --raw data/raw --cache data/cache --stage1 stage1/deep_pool_b_seeds57 \
    --seeds 57-71 --epochs 1 --out models/deep/deep_pool_b_seeds57

# 4. score the test set with both heads and combine them
python -m voxvisage system --config configs/pool_b_seeds57.json \
    --models models --tracks data/raw/eval_set --cache data/cache --out out/eval
# the best submission's scores: out/eval/pool_b_seeds57.zip
```

The folder layouts, the settings of every system and what to expect are in
[docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md).

## Authors

Muhammad Kamran Chughtai, Muhammad Azlan Khattak and Aqsa Bibi, School of Electrical Engineering and Computer
Science (SEECS), National University of Sciences and Technology (NUST), Islamabad, Pakistan.

Semester project for SE-807 Machine Learning. Instructor: Dr. Neelma Naz.

## Licence

The code is under the Apache License 2.0 ([LICENSE](LICENSE)). It does not cover the frozen models, which keep their
own licences ([docs/MODELS_AND_DATA.md](docs/MODELS_AND_DATA.md)). Some of them allow non-commercial research only.
