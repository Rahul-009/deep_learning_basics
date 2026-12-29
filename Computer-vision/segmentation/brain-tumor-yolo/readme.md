# Train YOLO on a Custom Dataset — Step-by-Step

## 0. Prerequisites

- Python 3.10+, conda (or venv)
- NVIDIA GPU + driver (optional but recommended)
- Roboflow account

## 1. Environment Setup

### 1.1 Create and activate the environment

```bash
conda create -n pytorch python=3.11 -y
conda activate pytorch
```

### 1.2 Install PyTorch (match your CUDA)

Check your driver's max CUDA version:

```bash
nvidia-smi   # look at "CUDA Version: X.Y"
```

Install the matching build (example: CUDA 12.6 → PyTorch 2.14):

```bash
pip install torch==2.14.0 torchvision --index-url https://download.pytorch.org/whl/cu126
```

Verify:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# expect: 2.14.0 12.6 True
```

### 1.3 Install the rest

```bash
pip install -U ultralytics roboflow
```

### 1.4 Version-mismatch check (important)

```bash
pip check
```

Watch for conflicts such as `roboflow` requiring `opencv-python-headless` while
`opencv-python` is installed. These two share the `cv2` namespace and **cannot coexist**.
If you hit it:

```bash
pip uninstall -y opencv-python
pip install opencv-python-headless
```

Then **restart the Jupyter kernel** — cached modules won't reload on their own.

## 2. Data Preparation (Roboflow)

### 2.1 Export from Roboflow

- Annotate or import images, split into train/valid/test
- Export in **YOLOv11** format (or YOLOv8 — same layout)
- Download the zip and unzip into your project, e.g. `data/`

### 2.2 Expected folder structure

```
data/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

### 2.3 Check `data.yaml`

```yaml
path: ./data # dataset root
train: train/images
val: valid/images
test: test/images
nc: 3 # number of classes
names: ["class_a", "class_b", "class_c"]
```

Common failure: `path` is absolute from the Roboflow export — change it to a
relative path or the path on your machine.

## 3. Training

### 3.1 Minimal training script

```python
from ultralytics import YOLO

if __name__ == "__main__":          # required on Windows / when using workers > 0
    model = YOLO("yolo11n-seg.pt")  # or yolo11n.pt for detection
    results = model.train(
        data="data.yaml",
        epochs=10,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,                  # safest on Windows + Jupyter
    )
```

### 3.2 Notes

- `device=0` requires `torch.cuda.is_available() == True` (see §1.2).
- On Windows + Jupyter, set `workers=0` and/or wrap in `if __name__ == "__main__"`.
- For 6 GB GPUs, reduce `batch` and/or `imgsz` if VRAM is tight.

### 3.3 Resume if interrupted

```python
model = YOLO("runs/segment/train/weights/last.pt")
model.train(resume=True)
```

## 4. Artifacts in `runs/`

After training, `runs/<task>/train/` contains:

| File                   | Purpose                                        |
| ---------------------- | ---------------------------------------------- |
| `weights/best.pt`      | Best checkpoint — use for inference and export |
| `weights/last.pt`      | Last epoch — use only to resume training       |
| `results.csv`          | Per-epoch metrics (loss, mAP)                  |
| `results.png`          | Training curves                                |
| `confusion_matrix.png` | Per-class confusion                            |
| `args.yaml`            | Hyperparameters used                           |

`best.pt` is the one you ship. `last.pt` is for resuming, not inference.

## 5. Evaluation

```python
from ultralytics import YOLO

model = YOLO("runs/segment/train/weights/best.pt")
metrics = model.val(data="data.yaml", split="test")
print(metrics.box.map)   # mAP50-95
```

Inspect `results.png` for loss/mAP trends and `confusion_matrix.png` for
class confusions.

## 6. Inference

```python
from ultralytics import YOLO

model = YOLO("runs/segment/train/weights/best.pt")
results = model.predict(source="new_image.jpg", save=True, conf=0.25)
```

CLI equivalent:

```bash
yolo predict model=runs/segment/train/weights/best.pt source=new_image.jpg save=True
```

## 7. Export to ONNX

### 7.1 Convert

```python
model = YOLO("runs/segment/train/weights/best.pt")
model.export(format="onnx", imgsz=640, opset=12)
```

### 7.2 Verify the ONNX model

Don't stop at "export succeeded" — confirm outputs match PyTorch:

```python
import onnxruntime as ort
import numpy as np

sess = ort.InferenceSession("best.onnx")
dummy = np.random.rand(1, 3, 640, 640).astype(np.float32)
out = sess.run(None, {sess.get_inputs()[0].name: dummy})
print([o.shape for o in out])
```

Also test via Ultralytics directly:

```python
model = YOLO("best.onnx")
model.predict(source="new_image.jpg")
```

### 7.3 Other formats

- `format="engine"` → TensorRT (NVIDIA GPU, fastest)
- `format="openvino"` → Intel CPU
- `format="torchscript"` → portable

## 8. Project Hygiene (`.gitignore`)

At the repo root:

```gitignore
.ipynb_checkpoints/
__pycache__/
*.pyc

runs/
data/

*.pt
*.onnx
```

Use **relative paths with forward slashes** — absolute paths (`C:\...`) and
backslashes do not work in `.gitignore`. Ignore datasets and training outputs;
keep code, `data.yaml`, and configs.

## 9. Troubleshooting

| Symptom                                      | Likely cause                                | Fix                                                    |
| -------------------------------------------- | ------------------------------------------- | ------------------------------------------------------ |
| `torch.cuda.is_available()` is `False`       | CPU build of PyTorch                        | Reinstall matching CUDA build (§1.2)                   |
| `DataLoader worker ... exited unexpectedly`  | Windows spawn / no main guard               | `workers=0` or wrap in `if __name__ == "__main__"`     |
| Jupyter "Kernel Died"                        | OOM or OpenCV/NumPy mismatch                | Lower `batch`/`imgsz`; run `pip check`; restart kernel |
| `roboflow` requires `opencv-python-headless` | `opencv-python` installed                   | Uninstall it, install headless (§1.4)                  |
| SVG won't render in notebook                 | `IPython.display.Image` doesn't support SVG | Use `IPython.display.SVG(filename=...)`                |
| ONNX output differs from PyTorch             | Wrong opset / preprocessing                 | Match `imgsz`, `opset`, and normalization              |

```

```
