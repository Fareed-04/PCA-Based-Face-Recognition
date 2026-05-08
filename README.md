# PCA Face Recognition — Project II
**Fundamentals of Autonomous Robots**

---

## Files
| File | Purpose |
|------|---------|
| `face_recognition.py` | Main system (all 3 modules) |
| `capture_images.py` | Webcam image capture helper |
| `requirements.txt` | Python dependencies |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Step 1 — Collect Images

### Option A: Use the capture helper (recommended)
```bash
python capture_images.py
```
It opens your webcam, detects your face automatically,
and saves 20 images per person to `dataset/<name>/`.

### Option B: Add images manually
Create this folder structure:

```
dataset/
├── owner_Ali/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...          (10–20 images)
├── member_Sara/
│   └── ...
└── member_Ahmed/
    └── ...
```

**Tips for good images:**
- Different lighting (bright, dim, indoor, outdoor)
- Slight angle changes (left, right, slightly up/down)
- Different expressions (neutral, smiling)
- 10–20 images per person minimum

---

## Step 2 — Train & Run

```bash
python face_recognition.py
```

The script will:
1. Load all images from `dataset/`
2. Train the PCA model (eigenfaces)
3. Save `mean_face.png` and `eigenfaces.png`
4. Print training-set accuracy
5. Ask if you want to start live webcam detection

---

## How It Works

### Module 1 — Input
- Reads all images from `dataset/`
- Converts to grayscale, resizes to 100×100
- Flattens each image into a 10,000-dimension vector

### Module 2 — Learning (PCA)
- Computes the mean face across all images
- Mean-centres the data: `X_centered = X - mean`
- Runs PCA to find top-50 eigenfaces (principal components)
- Each person's model = average of their projections in eigenspace

### Module 3 — Detection
- Opens webcam, uses Haar cascade to find faces
- Preprocesses each detected face (same as training)
- Projects into eigenspace, compares to each person's model
- Uses Euclidean distance; if distance > threshold → "Unknown"

---

## Tuning Parameters

In `face_recognition.py`, at the top:

```python
IMG_SIZE     = (100, 100)  # image resize dimensions
N_COMPONENTS = 50          # number of eigenfaces (try 20–100)
THRESHOLD    = 5000        # unknown detection threshold (lower = stricter)
```

If getting too many "Unknown" results → **raise** the threshold.  
If strangers are being recognised → **lower** the threshold.

---

## How to Report / What to Include in Report

1. **Mean face image** (`mean_face.png`)
2. **Eigenfaces grid** (`eigenfaces.png`)
3. **Training accuracy** (printed in terminal)
4. **Live demo screenshots** (press Print Screen during webcam demo)
5. **Explain in report:**
   - How PCA reduces 10,000D → 50D
   - What eigenfaces represent
   - How Euclidean distance is used for classification
   - Effect of different K values (try K=10, 30, 50, 100)
