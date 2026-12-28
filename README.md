# SockMatch

SockMatch is a free static site that finds socks in a photo, suggests matching pairs, and lists unmatched socks. Detection and matching run in the browser. Photos stay on the device. There is no API key, paid service, or server.

Live site: [https://hugontex-ship-it.github.io/Sockmatch-ai/](https://hugontex-ship-it.github.io/Sockmatch-ai/)

## Use it

1. Open the live site, or serve this folder locally.
2. Use **White** or **Black** in the header to switch appearance. The site remembers that choice on this device.
3. Take a photo, choose one from the gallery, or try the sample.
4. Review the boxes. Tap a box to select it, drag to move or resize, or drag on empty space to add a missed sock.
5. Read the suggested pairs and unmatched socks. Matching runs automatically.

The trained YOLO11n detector is the default. If the model cannot load, the site falls back to the colour detector and says so. After one online visit, the service worker keeps the page, fonts, model, and ONNX Runtime so a later offline visit can still use the trained detector.

## Run locally

Any static file server works. For example:

```bash
python3 -m http.server 8080
```

Then open `http://localhost:8080`.

## What stays on the device

- Photos are read in the browser and are not uploaded.
- The 10.5 MB `models/sock-yolo.onnx` detector and ONNX Runtime Web are served with the site.
- Plus Jakarta Sans is self-hosted.

## Model and training data

The detector is documented in [`models/README.md`](models/README.md). It is a YOLO11n model licensed under [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html). Training used [Sock_10335pics](https://www.kaggle.com/datasets/chehoangnam/sock-10335pics) by Che Hoang Nam ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)) and the Sock class of [Open Images](https://storage.googleapis.com/openimages/web/index.html) (annotations [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), images [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)).

The training script is [`training/train_sock_yolo.py`](training/train_sock_yolo.py).
