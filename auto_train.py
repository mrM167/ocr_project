# auto_train.py
# Ground-truth training pipeline:
#   1. Reads image + matching .txt transcription pairs from ground_truth/
#   2. Trains EasyOCR (CRNN) on those pairs
#   3. Fine-tunes Tesseract LSTM via lstmtraining (Tesseract 4/5 native)
#   4. Loops until EasyOCR confidence >= 80% or max iterations reached
#
# Folder layout:
#   ocr_project/
#     ground_truth/
#       page1.png   <- scan or photo
#       page1.txt   <- perfect transcription of that image (UTF-8)
#       page2.jpg
#       page2.txt
#     input_images/ <- images used for confidence evaluation
#
# Usage:
#   python auto_train.py
#
# Install:
#   pip install easyocr pytesseract torch torchvision Pillow numpy

import os
import re
import glob
import shutil
import subprocess
import warnings
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance

warnings.filterwarnings("ignore")

# == Config ====================================================================
GT_DIR         = "ground_truth"
INPUT_DIR      = "input_images"
TRAIN_DIR      = "training_data"
EASY_DIR       = os.path.join(TRAIN_DIR, "easyocr")
TESS_GT_DIR    = os.path.join(TRAIN_DIR, "tesseract_gt")
EASY_LABELS    = os.path.join(EASY_DIR,  "labels.txt")
MODEL_OUT      = os.path.join(EASY_DIR,  "custom_model.pth")
TESS_BIN       = r"C:\Program Files\Tesseract-OCR"
TESSDATA_DIR   = os.path.join(TESS_BIN,  "tessdata")
LANG_NAME      = "custom"
IMG_HEIGHT     = 32
IMG_WIDTH      = 128
EPOCHS         = 30
BATCH_SIZE     = 8
LEARNING_RATE  = 0.001
CONFIDENCE_TARGET = 0.80
MAX_ITERATIONS    = 10
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

for d in [EASY_DIR, TESS_GT_DIR]:
    os.makedirs(d, exist_ok=True)

# == Engine imports ============================================================
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("EasyOCR not installed: pip install easyocr")

try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = os.path.join(TESS_BIN, "tesseract.exe")
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not installed: pip install torch torchvision")


# == Section 1: Pre-processing =================================================

def preprocess(image_path):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if w < 1200 or h < 1200:
        scale = max(1200 / w, 1200 / h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img = img.convert("L")
    img = ImageEnhance.Contrast(img).enhance(2.0)
    img = ImageEnhance.Sharpness(img).enhance(2.0)
    img = img.filter(ImageFilter.MedianFilter(size=3))
    return img


# == Section 2: Ground truth loader ============================================

def load_ground_truth():
    pairs = []
    if not os.path.isdir(GT_DIR):
        print(f"  Ground truth folder not found: {GT_DIR!r}")
        print("  Create it and add  image + matching .txt  pairs.")
        return pairs
    for fname in sorted(os.listdir(GT_DIR)):
        stem, ext = os.path.splitext(fname)
        if ext.lower() not in IMG_EXTS:
            continue
        txt_path = os.path.join(GT_DIR, stem + ".txt")
        img_path = os.path.join(GT_DIR, fname)
        if not os.path.exists(txt_path):
            print(f"  WARNING: no .txt for {fname} — skipping")
            continue
        with open(txt_path, encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            pairs.append((img_path, text))
    print(f"  Loaded {len(pairs)} ground truth pair(s) from {GT_DIR!r}")
    return pairs


# == Section 3: Build EasyOCR training data ====================================

def build_easyocr_labels(pairs):
    """
    Build EasyOCR training data from ground truth pairs.

    Strategy: use EasyOCR to detect line bounding boxes in each image, then
    match detected regions to ground truth lines by vertical order.  If the
    number of detected regions doesn't match the number of ground truth lines,
    fall back to equal-height bands — but log a warning so you can inspect.
    """
    open(EASY_LABELS, "w", encoding="utf-8").close()
    total = 0

    # Build a temporary reader just for region detection (no training weights needed)
    if EASYOCR_AVAILABLE:
        try:
            _det_reader = easyocr.Reader(["en"], gpu=False)
        except Exception:
            _det_reader = None
    else:
        _det_reader = None

    for img_path, full_text in pairs:
        base  = os.path.splitext(os.path.basename(img_path))[0]
        img   = preprocess(img_path)
        gt_lines = [l.strip() for l in full_text.splitlines() if l.strip()]
        if not gt_lines:
            continue

        img_w, img_h = img.width, img.height
        regions = []  # list of (y_top, y_bottom) for each detected line

        # ── Try EasyOCR detection to get real line bboxes ─────────────────
        if _det_reader is not None:
            try:
                arr     = np.array(img)
                results = _det_reader.readtext(arr, detail=1, paragraph=False)
                # Sort detections top-to-bottom by the top edge of their bbox
                results.sort(key=lambda r: min(pt[1] for pt in r[0]))
                for bbox, _, _ in results:
                    ys = [pt[1] for pt in bbox]
                    regions.append((max(0, int(min(ys))), min(img_h, int(max(ys)) + 1)))
            except Exception as e:
                print(f"  WARNING: EasyOCR detection failed for {base}: {e}")

        # ── If detection count mismatches gt lines, fall back to equal bands ─
        if len(regions) != len(gt_lines):
            if regions:
                print(f"  WARNING: {base} — detected {len(regions)} regions but "
                      f"{len(gt_lines)} gt lines. Using equal bands.")
            band_h  = img_h // len(gt_lines)
            regions = [(i * band_h,
                        (i + 1) * band_h if i < len(gt_lines) - 1 else img_h)
                       for i in range(len(gt_lines))]

        # ── Crop and save each line ────────────────────────────────────────
        for i, (y1, y2) in enumerate(regions):
            if y2 <= y1:
                y2 = y1 + 1
            crop      = img.crop((0, y1, img_w, y2))
            crop_name = f"{base}_line{i:04d}.png"
            crop_path = os.path.join(EASY_DIR, crop_name)
            crop.save(crop_path)
            with open(EASY_LABELS, "a", encoding="utf-8") as f:
                f.write(f"{os.path.abspath(crop_path)}\t{gt_lines[i]}\n")
            total += 1

    print(f"  Wrote {total} line crops to {EASY_LABELS}")
    return total


# == Section 4: Tesseract LSTM fine-tuning =====================================

def run_cmd(cmd, desc):
    print(f"  {desc}...")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        print(f"  ERROR: {r.stderr.strip()[:300]}")
        return False
    return True


def train_tesseract(pairs):
    print(f"\n{chr(61)*60}")
    print("  Fine-tuning Tesseract LSTM")
    print(f"{chr(61)*60}")

    tess_exe     = os.path.join(TESS_BIN, "tesseract.exe")
    lstmtraining = os.path.join(TESS_BIN, "lstmtraining.exe")
    combine_tess = os.path.join(TESS_BIN, "combine_tessdata.exe")

    if not os.path.exists(lstmtraining):
        print("  lstmtraining.exe not found — Tesseract fine-tuning skipped.")
        print(f"  Expected: {lstmtraining}")
        print("  Tesseract still works for OCR using the default eng model.")
        return False

    # Step 1: generate .lstmf files
    # Tesseract lstm.train requires a .box file alongside the .tif.
    # Workflow per image:
    #   a) save pre-processed image as .tif  (spaces stripped from name)
    #   b) save ground truth as  <base>.gt.txt
    #   c) run  tesseract <tif> <base> --psm 6 makebox   -> produces <base>.box
    #   d) run  tesseract <tif> <base> --psm 6 lstm.train -> produces <base>.lstmf
    lstmf_files = []
    print(f"\n  [1/4] Generating .lstmf files from {len(pairs)} pair(s)...")
    for img_path, full_text in pairs:
        # Sanitize: remove spaces and special chars from base name
        raw_base = os.path.splitext(os.path.basename(img_path))[0]
        base     = re.sub(r"[^A-Za-z0-9_-]", "_", raw_base)

        tif_path = os.path.join(TESS_GT_DIR, f"{base}.tif")
        gt_path  = os.path.join(TESS_GT_DIR, f"{base}.gt.txt")
        out_base = os.path.join(TESS_GT_DIR, base)

        # Save pre-processed TIFF and ground truth text
        preprocess(img_path).save(tif_path, format="TIFF")
        with open(gt_path, "w", encoding="utf-8") as f:
            f.write(full_text)

        # a) Generate .box file from the image
        run_cmd([tess_exe, tif_path, out_base, "--psm", "6", "makebox"],
                f"makebox {base}")

        box_path = out_base + ".box"
        if not os.path.exists(box_path):
            print(f"  Skipping {base} — .box file not created")
            continue

        # b) Generate .lstmf from image + .box
        ok = run_cmd([tess_exe, tif_path, out_base, "--psm", "6", "lstm.train"],
                     f"lstm.train {base}")
        lstmf = out_base + ".lstmf"
        if ok and os.path.exists(lstmf):
            lstmf_files.append(lstmf)
        else:
            print(f"  Skipping {base} — .lstmf not produced")

    if not lstmf_files:
        print("  No .lstmf files produced.")
        return False

    # Step 2: write list file
    list_path = os.path.join(TESS_GT_DIR, "training.list")
    with open(list_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lstmf_files) + "\n")
    print(f"\n  [2/4] List file written ({len(lstmf_files)} files)")

    # Step 3: extract base LSTM
    print("\n  [3/4] Extracting LSTM from eng.traineddata...")
    base_td   = os.path.join(TESSDATA_DIR, "eng.traineddata")
    lstm_out  = os.path.join(TESS_GT_DIR, "eng.lstm")
    if not os.path.exists(base_td):
        print(f"  eng.traineddata not found at {base_td}")
        print("  Download from: https://github.com/tesseract-ocr/tessdata_best")
        return False
    # Tesseract 4/5: combine_tessdata -e <traineddata> <output.lstm>
    run_cmd([combine_tess, "-e", base_td, lstm_out],
            "Extracting LSTM")
    if not os.path.exists(lstm_out):
        print("  LSTM extraction failed.")
        return False

    # Step 4: fine-tune
    print("\n  [4/4] Fine-tuning...")
    ckpt_dir  = os.path.join(TESS_GT_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    out_model = os.path.join(ckpt_dir, LANG_NAME)
    run_cmd([lstmtraining,
             "--continue_from",    lstm_out,
             "--model_output",     out_model,
             "--train_listfile",   list_path,
             "--traineddata",      base_td,
             "--target_error_rate","0.01",
             "--max_iterations",   "400"],
            "lstmtraining")

    checkpoints = sorted(glob.glob(out_model + "*.checkpoint"))
    if not checkpoints:
        print("  No checkpoint produced.")
        return False

    out_td = os.path.join(TESS_GT_DIR, f"{LANG_NAME}.traineddata")
    run_cmd([lstmtraining,
             "--stop_training",
             "--continue_from", checkpoints[-1],
             "--traineddata",   base_td,
             "--model_output",  out_td],
            "Converting checkpoint")

    if os.path.exists(out_td):
        dest = os.path.join(TESSDATA_DIR, f"{LANG_NAME}.traineddata")
        shutil.copy(out_td, dest)
        print(f"\n  Tesseract model saved -> {dest}")
        return True
    print("  traineddata not produced.")
    return False


# == Section 5: EasyOCR CRNN training ==========================================

class OCRDataset:
    pass

if TORCH_AVAILABLE:
    from torch.utils.data import Dataset as TorchDataset

    class OCRDataset(TorchDataset):
        def __init__(self, labels_file, transform=None):
            self.samples  = []
            self.transform = transform
            self.charset  = self._build_charset(labels_file)
            self.char2idx = {c: i+1 for i, c in enumerate(self.charset)}
            self.idx2char = {i+1: c for i, c in enumerate(self.charset)}
            with open(labels_file, encoding="utf-8") as f:
                for line in f:
                    if "\t" in line:
                        path, text = line.strip().split("\t", 1)
                        if os.path.exists(path) and text.strip():
                            self.samples.append((path, text.strip()))

        def _build_charset(self, labels_file):
            chars = set()
            with open(labels_file, encoding="utf-8") as f:
                for line in f:
                    if "\t" in line:
                        _, text = line.strip().split("\t", 1)
                        chars.update(text)
            return sorted(chars)

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            path, text = self.samples[idx]
            img = Image.open(path).convert("L").resize((IMG_WIDTH, IMG_HEIGHT), Image.LANCZOS)
            if self.transform:
                img = self.transform(img)
            # Filter out characters not in charset rather than mapping to blank (0 = CTC blank)
            indices = [self.char2idx[c] for c in text if c in self.char2idx]
            if not indices:
                indices = [1]  # fallback: first real char index
            label = torch.tensor(indices, dtype=torch.long)
            return img, label, len(label)

    class SimpleCRNN(nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 32,  3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128,3, padding=1), nn.ReLU(),
            )
            self.rnn = nn.LSTM(128 * (IMG_HEIGHT // 4), 256,
                               num_layers=2, batch_first=True, bidirectional=True)
            self.fc  = nn.Linear(512, num_classes + 1)

        def forward(self, x):
            x = self.cnn(x)
            b, c, h, w = x.size()
            x = x.permute(0, 3, 1, 2).reshape(b, w, c * h)
            x, _ = self.rnn(x)
            return self.fc(x).permute(1, 0, 2)


def collate_fn(batch):
    images, labels, lengths = zip(*batch)
    return torch.stack(images), torch.cat(labels), torch.tensor(lengths, dtype=torch.long)


def train_easyocr():
    print(f"\n{chr(61)*60}")
    print("  Training EasyOCR (CRNN)")
    print(f"{chr(61)*60}")

    if not TORCH_AVAILABLE:
        print("  PyTorch not available — skipping")
        return False
    if not os.path.exists(EASY_LABELS):
        print(f"  Labels not found: {EASY_LABELS}")
        return False

    xform   = transforms.Compose([transforms.ToTensor(),
                                   transforms.Normalize((0.5,), (0.5,))])
    dataset = OCRDataset(EASY_LABELS, transform=xform)
    if len(dataset) == 0:
        print("  No valid samples")
        return False

    loader  = DataLoader(dataset, batch_size=min(BATCH_SIZE, len(dataset)),
                         shuffle=True, collate_fn=collate_fn)
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = SimpleCRNN(len(dataset.charset)).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    print(f"  Samples: {len(dataset)}  Classes: {len(dataset.charset)}  Device: {device}")

    best_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for images, labels, lengths in loader:
            images = images.to(device)
            optimizer.zero_grad()
            out     = model(images)
            T, B    = out.size(0), out.size(1)
            inp_len = torch.full((B,), T, dtype=torch.long, device=device)
            loss    = criterion(out.log_softmax(2), labels.to(device), inp_len, lengths.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        avg = epoch_loss / len(loader)
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{EPOCHS}  Loss: {avg:.4f}")
        if avg < best_loss:
            best_loss = avg
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "charset": dataset.charset, "char2idx": dataset.char2idx,
                        "idx2char": dataset.idx2char, "loss": best_loss}, MODEL_OUT)

    print(f"  Saved -> {MODEL_OUT}  (best loss: {best_loss:.4f})")
    return True


# == Section 6: Confidence evaluation ==========================================

def evaluate_confidence(easy_reader):
    if not EASYOCR_AVAILABLE or easy_reader is None:
        return 0.0
    images = []
    for folder in [INPUT_DIR, GT_DIR]:
        if os.path.isdir(folder):
            images += [os.path.join(folder, f) for f in os.listdir(folder)
                       if os.path.splitext(f)[1].lower() in IMG_EXTS]
        if images:
            break
    all_confs = []
    for img_path in images:
        try:
            arr = np.array(preprocess(img_path))
            for _, _, conf in easy_reader.readtext(arr, detail=1, paragraph=False):
                all_confs.append(conf)
        except Exception as e:
            print(f"  WARNING: confidence eval failed for {img_path}: {e}")
    return round(sum(all_confs) / len(all_confs), 4) if all_confs else 0.0


# == Main ======================================================================

def main():
    print("\n" + "="*60)
    print("  OCR Ground Truth Training Pipeline")
    print("="*60)
    print(f"  Ground truth : {GT_DIR}/  (image + matching .txt per file)")
    print(f"  Target       : {int(CONFIDENCE_TARGET*100)}% confidence")
    print(f"  Max loops    : {MAX_ITERATIONS}")
    print("="*60 + "\n")

    easy_reader = None
    if EASYOCR_AVAILABLE:
        print("Loading EasyOCR...")
        easy_reader = easyocr.Reader(["en"], gpu=False)
        print("EasyOCR ready\n")

    pairs = load_ground_truth()
    if not pairs:
        print(f"\nNo pairs found in {GT_DIR!r}. Add image + .txt files and re-run.")
        return

    print("\nMeasuring baseline confidence...")
    confidence = evaluate_confidence(easy_reader)
    print(f"  Baseline: {confidence*100:.1f}%\n")

    iteration = 0
    while confidence < CONFIDENCE_TARGET:
        iteration += 1
        print("\n" + "="*60)
        print(f"  ITERATION {iteration}   confidence: {confidence*100:.1f}%")
        print("="*60)
        if iteration > MAX_ITERATIONS:
            print(f"  Max iterations ({MAX_ITERATIONS}) reached. Stopping.")
            break

        print("\nBuilding EasyOCR training data...")
        if build_easyocr_labels(pairs) == 0:
            print("  No data built. Stopping.")
            break

        print("\nTraining EasyOCR...")
        train_easyocr()

        print("\nFine-tuning Tesseract...")
        train_tesseract(pairs)

        print("\nEvaluating confidence...")
        new_conf    = evaluate_confidence(easy_reader)
        improvement = new_conf - confidence
        print(f"  Confidence: {new_conf*100:.1f}%  (+{improvement*100:.1f}%)")

        if improvement < 0.005 and iteration > 1:
            print("  Improvement < 0.5% — plateaued. Stopping.")
            confidence = new_conf
            break
        confidence = new_conf

    print("\n" + "="*60)
    if confidence >= CONFIDENCE_TARGET:
        print(f"  TARGET REACHED!  Confidence: {confidence*100:.1f}%  OK")
    else:
        print(f"  Stopped.  Final confidence: {confidence*100:.1f}%")
    print("="*60)
    print(f"  Iterations   : {iteration}")
    print(f"  GT pairs     : {len(pairs)}")
    print(f"  EasyOCR      : {MODEL_OUT}")
    tess_out = os.path.join(TESSDATA_DIR, LANG_NAME + ".traineddata")
    if os.path.exists(tess_out):
        print(f"  Tesseract    : {tess_out}")
        print(f"  Add  -l {LANG_NAME}  to Tesseract config in ocr_pipeline.py")
    else:
        print("  Tesseract    : not produced (lstmtraining unavailable or failed)")


if __name__ == "__main__":
    os.chdir(Path(__file__).parent)
    main()