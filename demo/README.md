# Live demo

The live demo of our project. It is a web page that takes a face (webcam or upload) and a voice (microphone or
upload) and says how well they match. It uses the heads of our best submission.

| File | What it is |
|---|---|
| `FLAG_demo.ipynb` | A Google Colab notebook (T4 GPU). It installs the packages, copies the heads and the code, and starts the page |
| `app.py` | The page itself, made with Gradio. The notebook writes the same file |

The page has two tabs:

- **Who is speaking?** Add a few faces, then record one voice. The page ranks the faces by distance.
- **Same person?** One face and one voice. The page says if they match.

The notebook reads two things from our Google Drive that are not in git:

- our saved heads, `MyDrive/VoxVisage_archives_v1/heads-pool-b-seeds57.zip` (about 180 MB);
- the code, `MyDrive/FLAG_live_demo/VoxVisage.zip`: a zip that holds this repository's `voxvisage` folder inside a
  folder named `VoxVisage`.

A face in the demo is cropped the same way as the faces in the challenge's images, and silence at the start and the
end of a voice is cut off. After that the page runs the same eight models and the same two heads as our submission.
