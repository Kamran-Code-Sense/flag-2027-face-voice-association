# Face Voice Matching demo - SE-807 project
# uses our FLAG 2027 ranked submission (pool B heads, seeds 57-71)

import sys
import time

import gradio as gr
import numpy as np
import soundfile as sf
import torch
from insightface.app import FaceAnalysis
from PIL import Image
from scipy.signal import resample_poly

sys.path.append("/content/VoxVisage")
from voxvisage.extract import make_encoder
from voxvisage.features import head_input
from voxvisage.heads import load_head
from voxvisage.scoring import pair_distances

face_models = ["clip_face", "face_biometrics", "vggface_dag"]
voice_models = ["ecapa_vox2", "resnet_tdnn", "wavlm", "redimnet2", "ecapa2"]
# names used by the heads
rename = {"vggface": "vggface_dag", "ecapa": "ecapa_vox2"}

# load the 8 pretrained models
models = {}
for name in face_models + voice_models:
    print("loading", name)
    device = "cuda"
    if name == "face_biometrics":
        device = "cpu"
    models[name] = make_encoder(name, device)
    models[name].load()

# load our trained heads
helm = load_head("/content/heads/models/helm/helm_pool_b_seeds57")
deep = load_head("/content/heads/models/deep/deep_pool_b_seeds57")

# face detector
detector = FaceAnalysis(name="antelopev2", allowed_modules=["detection"])
detector.prepare(ctx_id=-1, det_size=(640, 640))

# run each model once so the first real request is fast
Image.new("RGB", (224, 224), "gray").save("/tmp/face.png")
sf.write("/tmp/voice.wav", np.random.randn(160000) * 0.01, 16000)
for name in face_models:
    models[name].encode(["/tmp/face.png"])
for name in voice_models:
    with torch.jit.optimized_execution(False):
        models[name].encode(["/tmp/voice.wav"])

# where the face is in the dataset images (x1, y1, x2, y2)
box = [0.2384, 0.0165, 0.7603, 0.7147]


def crop_face(img):
    faces = detector.get(np.ascontiguousarray(img[:, :, ::-1]))
    if len(faces) == 0:
        return None
    # take the biggest face
    areas = [(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) for f in faces]
    x1, y1, x2, y2 = faces[np.argmax(areas)].bbox
    # crop so the face is at the same place as in the dataset
    size = ((x2 - x1) / (box[2] - box[0]) + (y2 - y1) / (box[3] - box[1])) / 2
    left = x1 - box[0] * size
    top = y1 - box[1] * size
    face = Image.fromarray(img).crop((int(left), int(top), int(left + size), int(top + size)))
    return face.resize((224, 224))


def face_features(img):
    face = crop_face(img)
    if face is None:
        raise gr.Error("No face found, try again")
    face.save("/tmp/face.png")
    feats = {}
    for name in face_models:
        feats[name] = models[name].encode(["/tmp/face.png"])[0]
    return feats, face


def voice_features(audio):
    sr, wav = audio
    if wav.dtype == np.int16:
        wav = wav / 32768
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    wav = resample_poly(wav, 16000, sr)
    # remove silence at start and end
    loud = np.where(np.abs(wav) > 0.05 * np.abs(wav).max())[0]
    if len(loud) == 0:
        raise gr.Error("No sound, check the microphone")
    wav = wav[loud[0] : loud[-1]]
    if len(wav) < 2 * 16000:
        raise gr.Error("Too short, speak for about 10 seconds")
    sf.write("/tmp/voice.wav", wav, 16000)
    feats = {}
    for name in voice_models:
        # jit optimization makes ecapa2 slow when clip length changes
        with torch.jit.optimized_execution(False):
            feats[name] = models[name].encode(["/tmp/voice.wav"])[0]
    return feats


def get_scores(faces, voice):
    # distance of one voice to each face, same as our submission
    dist = []
    for head in [helm, deep]:
        f = {e: np.array([face[rename.get(e, e)] for face in faces]) for e in head.faces}
        v = {e: np.array([voice[rename.get(e, e)]] * len(faces)) for e in head.voices}
        f = head_input(head.faces, "face", f, head.standardization, head.centring)
        v = head_input(head.voices, "voice", v, head.standardization, head.centring)
        d = [pair_distances(m, head.kind, f, v, "cpu") for m in head.models]
        dist.append(np.mean(d, axis=0))
    d_helm = 1 / (1 + np.exp(-dist[0]))
    d_deep = np.maximum(1 + dist[1], 0)
    return np.sqrt(d_helm * d_deep), 1 - d_helm


def add_face(img, name, people):
    if img is None:
        raise gr.Error("Take a photo first")
    feats, face = face_features(img)
    if name == "":
        name = "Person " + str(len(people) + 1)
    people = people + [{"name": name, "feats": feats, "face": face}]
    gallery = [(p["face"], p["name"]) for p in people]
    return people, gallery, ""


def match(audio, people):
    if len(people) == 0:
        raise gr.Error("Add some faces first")
    if audio is None:
        raise gr.Error("Record a voice first")
    start = time.time()
    voice = voice_features(audio)
    dist, prob = get_scores([p["feats"] for p in people], voice)
    order = np.argsort(dist)
    text = "## Voice matches: " + people[order[0]]["name"] + "\n\n"
    text += "| Rank | Name | Distance | Match |\n|---|---|---|---|\n"
    for rank, i in enumerate(order):
        text += f"| {rank + 1} | {people[i]['name']} | {dist[i]:.3f} | {prob[i] * 100:.0f}% |\n"
    text += f"\nTime: {time.time() - start:.1f} s"
    return text


def compare(img, audio):
    if img is None or audio is None:
        raise gr.Error("Need a photo and a voice")
    start = time.time()
    feats, face = face_features(img)
    voice = voice_features(audio)
    dist, prob = get_scores([feats], voice)
    if prob[0] >= 0.5:
        answer = "Same person"
    else:
        answer = "Different people"
    text = f"## {answer}\n\nMatch: {prob[0] * 100:.0f}%, distance: {dist[0]:.3f}\n\nTime: {time.time() - start:.1f} s"
    return face, text


with gr.Blocks(title="Face Voice Matching") as demo:
    gr.Markdown("# Face Voice Matching\nOur FLAG 2027 model. Lower distance = more likely the same person.")
    people = gr.State([])
    with gr.Tab("Who is speaking?"):
        with gr.Row():
            with gr.Column():
                photo = gr.Image(sources=["webcam", "upload"], label="Face")
                name = gr.Textbox(label="Name")
                add_btn = gr.Button("Add face")
                gallery = gr.Gallery(label="Faces", columns=4, height=220)
            with gr.Column():
                voice = gr.Audio(sources=["microphone", "upload"], label="Voice (speak about 10 seconds)")
                match_btn = gr.Button("Match")
                result = gr.Markdown()
        add_btn.click(add_face, [photo, name, people], [people, gallery, name])
        match_btn.click(match, [voice, people], result)
    with gr.Tab("Same person?"):
        with gr.Row():
            photo2 = gr.Image(sources=["webcam", "upload"], label="Face")
            voice2 = gr.Audio(sources=["microphone", "upload"], label="Voice (speak about 10 seconds)")
        compare_btn = gr.Button("Compare")
        with gr.Row():
            face_seen = gr.Image(label="Face used")
            answer = gr.Markdown()
        compare_btn.click(compare, [photo2, voice2], [face_seen, answer])

demo.launch(share=True)
