"""
PCA-Based Face Recognition System
Project-II: Fundamentals of Autonomous Robots

Modules:
  1. Input Module     - Load & preprocess images from directory
  2. Learning Module  - PCA training, eigenfaces, per-person models
  3. Detection Module - Live webcam recognition
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
IMG_SIZE      = (100, 100)   # resize all faces to this
N_COMPONENTS  = 50           # top-K eigenfaces
THRESHOLD     = 5000         # cosine/euclidean threshold for "unknown"
DATASET_DIR   = "dataset"    # root folder containing one sub-folder per person
FACE_CASCADE  = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# ═══════════════════════════════════════════════
#  MODULE 1 — INPUT MODULE
# ═══════════════════════════════════════════════

def load_dataset(root_dir: str):
    """
    Traverse root_dir.  Each sub-folder = one person.
    Returns
      X      : (N, H*W)  float32  – flattened, grayscale image vectors
      y      : (N,)      int      – integer label per image
      labels : {int: str}         – maps label → person name
    """
    X, y, labels = [], [], {}
    label_id = 0

    if not os.path.exists(root_dir):
        raise FileNotFoundError(
            f"Dataset folder '{root_dir}' not found.\n"
            "Create it with one sub-folder per person, e.g.\n"
            "  dataset/owner_Ali/img1.jpg\n"
            "  dataset/member_Sara/img1.jpg"
        )

    for person_name in sorted(os.listdir(root_dir)):
        person_dir = os.path.join(root_dir, person_name)
        if not os.path.isdir(person_dir):
            continue

        labels[label_id] = person_name
        count = 0

        for img_file in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, IMG_SIZE)          # resize
            vec = img.flatten().astype(np.float32)   # flatten
            X.append(vec)
            y.append(label_id)
            count += 1

        print(f"  Loaded {count:3d} images  →  '{person_name}'  (label {label_id})")
        label_id += 1

    if len(X) == 0:
        raise ValueError("No images found in dataset directory!")

    return np.array(X), np.array(y), labels


# ═══════════════════════════════════════════════
#  MODULE 2 — LEARNING MODULE
# ═══════════════════════════════════════════════

class FaceRecognitionModel:
    """Trains PCA eigenfaces and stores per-person mean projections."""

    def __init__(self, n_components: int = N_COMPONENTS):
        self.n_components = n_components
        self.pca          = None
        self.mean_face    = None
        self.person_models: dict[int, np.ndarray] = {}   # label → mean projection
        self.labels: dict[int, str] = {}

    # ── train ──────────────────────────────────
    def train(self, X: np.ndarray, y: np.ndarray, labels: dict):
        self.labels    = labels
        self.mean_face = X.mean(axis=0)

        # Mean-centre the data
        X_centered = X - self.mean_face

        # PCA – use min(n_components, n_samples-1, n_features) for safety
        k = min(self.n_components, X.shape[0] - 1, X.shape[1])
        self.pca = PCA(n_components=k)
        X_proj   = self.pca.fit_transform(X_centered)   # (N, K)

        # Per-person model = mean of their projections in eigenspace
        for lbl in np.unique(y):
            self.person_models[lbl] = X_proj[y == lbl].mean(axis=0)

        print(f"\nPCA trained: {k} eigenfaces, "
              f"variance explained = {self.pca.explained_variance_ratio_.sum()*100:.1f}%")

    # ── project one image ──────────────────────
    def project(self, face_vec: np.ndarray) -> np.ndarray:
        """Subtract mean, project into eigenspace."""
        centered = face_vec.astype(np.float32) - self.mean_face
        return self.pca.transform(centered.reshape(1, -1))[0]

    # ── recognise ──────────────────────────────
    def predict(self, face_vec: np.ndarray):
        """
        Returns (name, distance).
        If min distance > THRESHOLD  →  'Unknown'.
        """
        proj = self.project(face_vec)
        best_lbl, best_dist = None, float("inf")

        for lbl, model_proj in self.person_models.items():
            dist = np.linalg.norm(proj - model_proj)   # Euclidean distance
            if dist < best_dist:
                best_dist = dist
                best_lbl  = lbl

        name = self.labels[best_lbl] if best_dist < THRESHOLD else "Unknown"
        return name, best_dist

    # ── visualise eigenfaces ───────────────────
    def show_eigenfaces(self, n: int = 10):
        h, w = IMG_SIZE
        cols  = min(n, self.pca.n_components_)
        fig, axes = plt.subplots(1, cols, figsize=(2 * cols, 2.5))
        fig.suptitle("Top Eigenfaces", fontsize=13)

        for i, ax in enumerate(axes):
            ef = self.pca.components_[i].reshape(h, w)
            ef = (ef - ef.min()) / (ef.max() - ef.min() + 1e-8)
            ax.imshow(ef, cmap="gray")
            ax.set_title(f"EF {i+1}", fontsize=9)
            ax.axis("off")

        plt.tight_layout()
        plt.savefig("eigenfaces.png", dpi=120)
        plt.show()
        print("Eigenfaces saved → eigenfaces.png")

    def show_mean_face(self):
        h, w   = IMG_SIZE
        mf     = self.mean_face.reshape(h, w)
        mf_img = (mf - mf.min()) / (mf.max() - mf.min() + 1e-8)
        plt.figure(figsize=(3, 3))
        plt.imshow(mf_img, cmap="gray")
        plt.title("Mean Face")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("mean_face.png", dpi=120)
        plt.show()
        print("Mean face saved → mean_face.png")


# ═══════════════════════════════════════════════
#  MODULE 3 — DETECTION MODULE (live webcam)
# ═══════════════════════════════════════════════

def detect_and_recognise(model: FaceRecognitionModel):
    """
    Open webcam, detect faces with Haar cascade, run PCA recognition,
    draw bounding box + name on each detected face.
    Press  Q  to quit.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("\n[Detection Module] Webcam started.  Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        for (x, y, w, h) in faces:
            face_crop = gray[y:y+h, x:x+w]
            face_crop = cv2.resize(face_crop, IMG_SIZE).flatten().astype(np.float32)

            name, dist = model.predict(face_crop)
            color = (0, 200, 0) if name != "Unknown" else (0, 0, 220)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{name}  ({dist:.0f})",
                        (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, color, 2)

        cv2.imshow("PCA Face Recognition — Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped.")


# ═══════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  PCA Face Recognition — Autonomous Robots Project II")
    print("=" * 55)

    # ── 1. Load dataset ────────────────────────
    print(f"\n[1] Loading dataset from '{DATASET_DIR}/' …\n")
    X, y, labels = load_dataset(DATASET_DIR)
    print(f"\n    Total images : {len(X)}")
    print(f"    Persons      : {len(labels)}")

    # ── 2. Train PCA model ─────────────────────
    print("\n[2] Training PCA model …")
    model = FaceRecognitionModel(n_components=N_COMPONENTS)
    model.train(X, y, labels)

    # ── 3. Visualise ───────────────────────────
    print("\n[3] Saving visualisations …")
    model.show_mean_face()
    model.show_eigenfaces(n=10)

    # ── 4. Quick accuracy check on training data
    print("\n[4] Training-set accuracy check …")
    correct = 0
    for i in range(len(X)):
        pred, _ = model.predict(X[i])
        if pred == labels[y[i]]:
            correct += 1
    print(f"    Accuracy on training set: {correct}/{len(X)} "
          f"= {correct/len(X)*100:.1f}%")

    # ── 5. Live detection ──────────────────────
    ans = input("\n[5] Start live webcam detection? (y/n): ").strip().lower()
    if ans == "y":
        detect_and_recognise(model)

    print("\nDone.")
