# How to run the system

Three parts: extracting the experts' features, scoring trial lists with the saved heads, and training the heads.
The last section says how this code was checked.

Words the code uses:

| In the code | In our report |
|---|---|
| expert | one frozen model's output for a face or a voice (or the 32 face measurements) |
| deep head | the linear head |
| external speakers, external sets | the outside people the heads are pretrained on |
| track set | the dev set or the test set, with its four tracks |
| stage 1, stage 2 | pretraining, fine-tuning |
| ranked submission (`configs/pool_b_seeds57.json`) | our best submission |
| final (`configs/final.json`) | the system we chose when the dev phase closed (pools A and B) |
| fallback (`configs/fallback.json`) | the system pretrained on VoxCeleb2 only |

# Part 1: features

Every expert is a frozen public encoder. Its features of a list of media are extracted once and cached; scoring and
training read the cache only.

## Environments

The encoders need different libraries, so extraction runs in four environments. Each installs this package without
its own dependencies, then the environment's pinned list:

```bash
python -m venv .venv-vision && source .venv-vision/bin/activate
pip install -r requirements/vision.txt && pip install --no-deps -e .
```

| Environment | Extractors | Main libraries |
|---|---|---|
| `vision` | `clip_face`, `vggface_dag`, `ecapa2` | PyTorch 2.5.1, transformers 5.18.0 |
| `speechbrain` | `ecapa_vox2`, `resnet_tdnn`, `redimnet2` | PyTorch 2.5.1, SpeechBrain 1.1.1 |
| `wavlm` | `wavlm` | PyTorch 2.14.1, transformers 5.18.0 |
| `landmarks` | `face_biometrics` | InsightFace 2.0, ONNX Runtime 1.30.0 |

These are the versions the submitted features were made with. `requirements/frozen/` holds each environment's
complete package list.

## Weights

The encoders download their weights on first use: from the Hugging Face Hub, from the ReDimNet2 release on GitHub,
and (for `face_biometrics`) InsightFace's `antelopev2` pack into `~/.insightface/models/antelopev2/`.

`vggface_dag`, `ecapa_vox2` and `ecapa2` load one fixed Hub revision each, and `redimnet2` checks its file's sha256.
`clip_face`, `resnet_tdnn` and `wavlm` load the Hub's current revision. `configs/weights.sha256` records the files
they loaded for the submitted features, and this compares the files on your machine with that record:

```bash
python -m voxvisage check-weights
```

Once the weights are in place, `HF_HUB_OFFLINE=1` keeps extraction from consulting the Hub.

## Commands

```bash
# a track set (the dev set or the test inputs): four caches per extractor, eval_<condition>_<language>
python -m voxvisage extract --expert clip_face vggface_dag ecapa2 --tracks data/raw/eval_set --cache data/cache

# the challenge's training list: train_English
python -m voxvisage extract --expert clip_face ecapa2 --train data/raw --cache data/cache

# external sets, data/external/<set>/pairs.txt: ext_<set>
python -m voxvisage extract --expert clip_face vggface_dag ecapa2 --external data --set voxceleb2 vox2dev --cache data/cache
```

`--device cuda` is the default; the CPU is used where CUDA is absent. `--split-prefix dev` names a track set's caches
`dev_...`. A run that is interrupted continues where it stopped; `--force` extracts again.

Which extractors each kind of list needs:

| List | Faces | Voices |
|---|---|---|
| A track set with the organizers' feature CSVs, and the training list | `clip_face`, `face_biometrics` | `resnet_tdnn`, `wavlm`, `redimnet2`, `ecapa2` |
| A track set without them, and every external set | the same and `vggface_dag` | the same and `ecapa_vox2` |

## What each extractor sees

| Extractor | Input | Grouping | Output |
|---|---|---|---|
| `clip_face` | the whole face crop, CLIP's own preprocessing | 32 images a batch | 768-d, unit norm |
| `vggface_dag` | the crop at 224 x 224, BGR minus the mean pixel | 32 images a batch | fc7 after ReLU, 4,096-d, unit norm |
| `face_biometrics` | 68 3-D landmarks of the primary face (the detector sees the image zero-padded by 48 pixels) | one image at a time | 32 raw measurements |
| `ecapa_vox2` | the whole clip | one clip at a time | 192-d, unit norm |
| `resnet_tdnn` | the first 5 s | a batch of 8 together if all are equally long, else one at a time | 256-d, unit norm |
| `wavlm` | the first 5 s | one clip at a time | 512-d, unit norm |
| `redimnet2` | the first 60 s, in 20 s windows | one window at a time; the windows' unit embeddings are averaged | 192-d, unit norm |
| `ecapa2` | the first 10 s | one clip at a time | 192-d, unit norm |

Audio is read as mono at 16 kHz (channels averaged, other rates resampled with a polyphase filter). A clip shorter
than half a second is repeated to that length for `redimnet2` and `ecapa2`.

A media file that several rows of a list share is encoded once. Files go to an extractor in the order of their first
appearance in the list.

## What to expect

- **Seven extractors are deterministic** on one machine and device: two runs give identical caches.
- **ECAPA2 on a GPU is not.** When the development set was extracted again from the raw files with the research code
  (see the last section), seven experts' features came out identical and ECAPA2's nearly so (cosine at least
  0.999989). Scored from those features, the final system's distances moved by at most 3.6e-4, with a mean
  per-track rank correlation of 1.0000.
- **Across machines and devices** features differ in their last digits.
- **Time.** The development set's 4,864 trials took about seven hours on a laptop GPU, more than four of them for
  ECAPA2.

# Part 2: scoring

## What you need

| Input | Where | What it is |
|---|---|---|
| A track set | `--tracks` | The challenge's dev set or test inputs, in the layout below |
| Feature caches | `--cache` | Each expert's features of the tracks |
| Saved heads | `--models` | The folders named in a configuration (`configs/final.json`, `configs/fallback.json`, `configs/pool_b_seeds57.json`) |

The challenge's data come from the organizers. The saved heads are not in git, because they are too large (about
180 MB for the 30 models of the ranked submission). Part 3 trains them.

## Layouts

**A track set** (the layout the organizers ship):

```
<tracks>/
  no_gender/English_test.txt                 one trial a line: <pair id> <voice path> <face path>
  no_gender/Bangla_test.txt
  no_gender/features/English_test_faces.csv  the organizers' VGG-Face features (optional, see below)
  no_gender/features/English_test_voices.csv the organizers' ECAPA features
  ...
  gender/                                    the same four files and two folders
```

**A feature cache**, one folder per expert:

```
<cache>/<face|voice>/<expert>/<split>_embeddings.npy   float32, one row per trial
<cache>/<face|voice>/<expert>/<split>_ids.json         the pair ids, in row order
<cache>/<face|voice>/<expert>/<split>_manifest.json    counts, sha256 of both files, the extraction version
```

A track's split is `<prefix>_<condition>_<language>`, for example `eval_no_gender_bengali`; `--split-prefix` gives the
prefix (`eval` by default, `dev` for the dev set). A cache is refused if a file does not match its manifest's sha256
or if it was written by another version of its extractor.

**Saved heads:**

```
<models>/helm/<name>/training_summary.json   the experts in order, the seeds, the feature standardisation
<models>/helm/<name>/centring.npz            each expert's training mean
<models>/helm/<name>/seed<s>.pt              one model per seed
<models>/deep/<name>/...                     the same, with seed<s>.npz
```

## The organizers' two experts

`vggface` and `ecapa` are the organizers' own features. They are read from the track's CSV files. For a track that
comes without them, extract `vggface_dag` and `ecapa_vox2` (the extractors that reproduce those features) into the
cache and pass `--official-from-cache`.

## Commands

```bash
# the whole scoring path: four heads, two pool fusions, the final fusion
python -m voxvisage system --config configs/final.json --models models \
    --tracks data/raw/eval_set --cache data/cache --out out/eval

# the fallback (VoxCeleb2 only)
python -m voxvisage system --config configs/fallback.json --models models \
    --tracks data/raw/eval_set --cache data/cache --out out/eval_fallback

# the ranked submission: pool B's two heads trained again on seeds 57 to 71
python -m voxvisage system --config configs/pool_b_seeds57.json --models models \
    --tracks data/raw/eval_set --cache data/cache --out out/eval_pool_b_seeds57

# one head, then the fusions by hand
python -m voxvisage score --head models/helm/<name> --tracks data/raw/eval_set --cache data/cache --out helm.zip
python -m voxvisage score --head models/deep/<name> --tracks data/raw/eval_set --cache data/cache --out deep.zip
python -m voxvisage fuse-heads helm.zip deep.zip pool.zip
python -m voxvisage fuse-fused pool_a.zip pool_b.zip final.zip

# how far two archives are apart
python -m voxvisage compare final.zip reference.zip
```

## What to expect

- **Scoring and fusion are deterministic** on the CPU for fixed features: two runs give identical archives, byte
  for byte (the zip entries carry a fixed date), so an archive's sha256 identifies its scores.
- **Every trial is scored on its own.** The feature standardisation and centring come from the head's training rows
  and are stored with it. No statistic of a scored track is used anywhere.
- **An archive holds distances:** lower means more likely the same person. They are written as computed, with six
  decimals.
- **Threads.** The saved scores were made with four CPU threads (`--threads 4`, the default). Another thread count
  can change the last digits.

# Part 3: training

## What you need

| Input | Where | What it is |
|---|---|---|
| The challenge's training set | `--raw` | The organizers' layout: the pair list, the speakers' genders, the feature CSVs |
| Training caches | `--cache` | Each expert's features of the training rows, split `train_English` |
| External sets | `--data` | `<data>/external/<set>/` with `pairs.txt`, `speakers.csv` and `manifest.json` |
| External caches | `--cache` | Each expert's features of each set, split `ext_<set>` |

The external sets are not in git either. Their clips are cut from other people's videos, and their features take
about 2 GB.

An external set's `pairs.txt` lists one clip a line (`<id> <label> <voice> <face> <speaker> ...`, with ids of the form
`<set>_<speaker>-<video>_<clip>`); `speakers.csv` gives `<speaker>,<m|f|u>`; `manifest.json` must record that the
language filter and the identity check have run. Speakers of unknown gender are left out.

## The two stages

**Stage 1** pretrains a head on a pool of external sets. Each expert of each set is put on the unit sphere and centred
on its own set's rows (the sets named by `--one-group` together). 300 speakers are held out; after every epoch the
model is scored on trials among them, and the best epoch's model is kept. One model per seed.

**Stage 2** fine-tunes each seed's model on the challenge's 70 training speakers for a fixed number of epochs, with
every expert centred on the training rows, and saves the seed ensemble as a head folder.

## The settings of each system

All heads: the eight experts, seeds 42 to 56. The two heads of `configs/pool_b_seeds57.json` are pool B's with seeds
57 to 71 in both stages (`--seeds 57-71`); every other setting is pool B's.

| Head | Stage 1 sets | Stage 1 | Stage 2 |
|---|---|---|---|
| HELM, pools A and B | `vox2dev`, `vox2bil`, `voxceleb2` and the pool's VoxBlink2 sets, `--one-group voxblink2` | 20 + 20 epochs, lr 1e-4, shuffled batches of 128 | 7 epochs at lr 1e-4 |
| Deep, pools A and B | `vox2dev`, `voxceleb2` and the pool's VoxBlink2 sets, `--one-group voxblink2` | 30 epochs, lr 1e-3, batches of 14 speakers x 8 clips | 1 epoch at lr 1e-4 |
| HELM, fallback | `vox2dev`, `vox2bil`, `voxceleb2` | 10 + 10 epochs | 7 epochs at lr 1e-4 |
| Deep, fallback | `vox2dev`, `voxceleb2` | 30 epochs | 1 epoch at lr 1e-4 |

Pool A holds 18 VoxBlink2 sets (12,232 external speakers in all); pool B holds 44 (16,978). These are the HELM pools.
The deep heads load `vox2dev` without `vox2bil`, so their stage 1 kept 15 more speakers (86 clips), which only
`vox2bil`'s checks had dropped: 12,247 speakers for pool A, 16,993 for pool B and 5,705 for the fallback.

## What to expect

- **A seed's model depends only on the seed, the data and the settings.** On one CPU thread (`--threads 1`) two runs
  give identical models.
- **With several threads or on a GPU, runs differ in the last digits** (about 1e-5 on the weights after a few
  epochs): the HELM head's training is not bit-reproducible there. A retrained seed is as close to a saved one as the
  saved seeds are to each other, not identical to it.

# How this code was checked

This repository is a rewrite of our research code, the larger code base that produced our submissions during the
challenge: the same computations in a smaller package. Each part was compared with the research code on synthetic
data.

| Part | What was compared | Result |
|---|---|---|
| Scoring and both fusions | The seven score archives of a two-pool system (four heads, two pool fusions, the final) | Identical bytes |
| Training | The stage-1 and stage-2 models of both heads for two seeds, on one CPU thread, and the scores of the trained heads | Identical tensors and bytes |
| Extraction | All eight extractors on synthetic clips and images, with stand-in networks in place of the weights: every cache, and every call into the encoders' libraries (models, revisions, batches) | Identical values and calls |
| Weight check | The verdicts on a synthetic model cache | Identical |

The real encoders and the saved heads are not part of that comparison: it needs the weights, the challenge's data
and the saved heads.
