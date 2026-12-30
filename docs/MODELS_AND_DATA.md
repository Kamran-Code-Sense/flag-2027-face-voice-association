# Models and data we used

Everything the system uses besides the challenge's own data, and how we kept to the challenge's rules.

## Frozen models

All eight are public. We use them frozen: none was trained, fine-tuned or adapted on challenge data or on Bengali
speech.

| Name in the code | Model | Source | Licence |
|---|---|---|---|
| `clip_face` | CLIP ViT-L/14, on the face crop | Hugging Face `openai/clip-vit-large-patch14` | MIT |
| `vggface` | VGG-Face, layer fc7 | the organizers' features; for other images reproduced from `feng2022/Time-TravelRephotography_vgg_face_dag` (`vgg_face_dag.pt`) | non-commercial research |
| `face_biometrics` | 32 face measurements. InsightFace's SCRFD detector finds the face and its landmark network places 68 points on it; we compute the measurements from them | `insightface`, the `antelopev2` pack | non-commercial research |
| `ecapa` | ECAPA-TDNN trained on VoxCeleb2 | the organizers' features; for other clips reproduced from `yangwang825/ecapa-tdnn-vox2` | Apache-2.0 |
| `resnet_tdnn` | ResNet-34-TDNN | `speechbrain/spkrec-resnet-voxceleb` | Apache-2.0 |
| `wavlm` | WavLM Base+ for speaker verification | `microsoft/wavlm-base-plus-sv` | CC BY-SA 3.0 |
| `redimnet2` | ReDimNet2-B6 | torch.hub `PalabraAI/redimnet2`, release v1.0.0 | MIT |
| `ecapa2` | ECAPA2 | `Jenthe/ECAPA2` | CC BY-NC 4.0 |

Two more public models only helped to prepare the outside data and are not part of the system: the VoxLingua107
language identifier (`speechbrain/lang-id-voxlingua107-ecapa`) and Whisper-small (`openai/whisper-small`).

## Outside data

Used only to pretrain the two heads. Fine-tuning uses the challenge's 70 training people alone.

| Dataset | Source | Terms | Used in |
|---|---|---|---|
| VoxCeleb2 | Hugging Face `ProgramComputer/voxceleb` (gated) | VoxCeleb's terms, research use | all three systems |
| VoxBlink2 | the public metadata of `VoxBlink2/ScriptsForVoxBlink2`; the frames and audio come from the videos it lists | CC BY-NC-SA 4.0 (the metadata), research use | the best submission and the two-pool system |

Before pretraining we removed:

- clips detected as Bengali by the VoxLingua107 language identifier, and every clip of a person when Whisper-small
  also hears Bengali in one of them, so that pretraining adds no detected Bengali speech;
- anyone who might be one of the challenge's 70 training people;
- people who seem to be in both collections;
- VoxBlink2 people whose gender is unclear, because HELM's losses use gender. A classifier that we trained on the 70
  training people gives their genders, and we removed the people it cannot place.

After this, 16,978 outside people are left for pretraining (pool B). Pool A (12,232 people) is the same, but made
from an earlier and smaller VoxBlink2 download. In each pool, 300 more people are held out to pick the best
pretraining epoch.

## How we kept to the rules

- **Frozen models.** The two heads are the only trained parts.
- **Nothing is fitted on test data.** The statistics that prepare the features (standardising and centring) come
  from training rows only and are saved with each head. Every pair is processed and scored on its own.
- **No score normalisation or calibration.** Scores are written as computed. The geometric mean has no weights and
  no fitted scale.
- **No manual labelling** of test data.

One thing uses dev images. When no face is found in an image, the landmark network reads a default face box
(`voxvisage/extract/landmarks.py`), which is the median box of a sample of training and dev images. No test image
needed it.
