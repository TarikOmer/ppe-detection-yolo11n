# Construction PPE Detection – Fine-tuned YOLO11n + Streamlit

Lab Assignment 2 · **Tariq Ziad Omair** (UID 56922) · Vizja University, Warsaw

An object detection web app that finds personal protective equipment (PPE) on construction sites. It detects helmets, vests, gloves, boots and goggles, and also people *missing* each of them. The model is a COCO-pretrained YOLO11n fine-tuned on the Ultralytics Construction-PPE dataset.

| | |
|---|---|
| **Live app** | https://ppe-detection-yolo11n.streamlit.app |
| **Colab notebook** | https://colab.research.google.com/github/TarikOmer/ppe-detection-yolo11n/blob/main/YOLO_PPE_Lab2.ipynb |
| **GitHub** | https://github.com/TarikOmer/ppe-detection-yolo11n |
| **Fine-tuned weights** | `models/best.pt.part0` + `part1` (5.5 MB, split for GitHub web upload; the app joins them into `best.pt` on start) |
| **Pretrained model** | `yolo11n.pt` – [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) ([GitHub](https://github.com/ultralytics/ultralytics)) |
| **Dataset** | [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) – 1,000 images, 12 classes, 14,863 boxes, CC BY 4.0 |

## Classes
helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest

## Repository contents
| File | Purpose |
|---|---|
| `YOLO_PPE_Lab2.ipynb` | Dataset exploration, pretrained baseline, fine-tuning, evaluation (Tasks 1–4) |
| `app.py` | Streamlit app (Task 5) |
| `models/best.pt.part*` | Fine-tuned weights (split), joined into `models/best.pt` by the app |
| `requirements.txt` | Python dependencies |
| `packages.txt` | System libraries for Streamlit Community Cloud |
| `results/` | Training curves, confusion matrix, metrics CSVs, sample outputs |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
The app loads `models/best.pt`. You can instead set `MODEL_REPO=<user>/<repo>` to download the weights from the Hugging Face Hub.

## App features
Upload an image → see the original image and the annotated image side by side, with class labels and confidence scores. The app also shows the total object count, a per-class count and the inference time, and lets you download the result. Confidence and IoU thresholds can be changed in the sidebar.

## Results (held-out test set, 152 unseen images)
| Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Inference |
|---|---|---|---|---|---|
| 0.892 | 0.653 | 0.754 | 0.722 | 0.501 | ~70 ms/img (CPU) |

Training: 30 epochs, 640×640, batch 16, from `yolo11n.pt`. Split: 648 train / 200 val / 152 held-out test.
Per-class metrics and curves are in `results/`.

## Credits
Dataset: Ultralytics Construction-PPE, licensed CC BY 4.0. Model: Ultralytics YOLO11 (AGPL-3.0).
