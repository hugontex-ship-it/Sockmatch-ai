# SockMatch sock detector

The site ships a trained single-class YOLO11n sock detector:

```
models/sock-yolo.onnx
```

SockMatch loads it by default with the self-hosted ONNX Runtime Web build in `vendor/onnxruntime/`. Detection runs in the browser. Photos are not uploaded. If the model or runtime cannot load, the site falls back to the colour detector.

## Model

| | |
|---|---|
| File | `models/sock-yolo.onnx` |
| Size | 10.5 MB (10,523,772 bytes) |
| Architecture | Ultralytics YOLO11n, one class `Sock` |
| Licence | [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html) |
| Input / output | `[1, 3, 640, 640]` in, `[1, 5, 4116]` out |
| Internal resolution | 448×448. The file resizes the 640 input down and scales the boxes back up. |
| Default confidence | 0.25 |

The default confidence of 0.25 was chosen after the detector test photos. At about 0.40, two socks on the user's desk photo were missed.

The model was trained with Ultralytics YOLO11, which is AGPL-3.0. Publishing the weights with this site uses that licence.

## Training data

The model was trained on two freely downloadable sources. Neither the user's desk photo nor the other test photos were included.

- [Sock_10335pics](https://www.kaggle.com/datasets/chehoangnam/sock-10335pics) by Che Hoang Nam, listed as [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). It is a Roboflow-style YOLO export with a `Sock` class. One copy of each source image was kept, repeated video frames were thinned, and filenames that named stock-photo sites were dropped.
- The Sock class of [Open Images](https://storage.googleapis.com/openimages/web/index.html). Annotations are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the images are listed as [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).

The training set had 2,015 images (1,346 from Kaggle, 669 from Open Images) and 243 validation images. Training ran for 15 epochs at 448×448.

## Model contract

- Input: `[1, 3, 640, 640]` float32 RGB normalized `0..1` (letterboxed with RGB `114,114,114`)
- Output: `[1, 4 + numClasses, numAnchors]` (standard Ultralytics ONNX export)
