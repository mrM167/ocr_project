# auto_train.py
# Fully automated training pipeline:
#   1. Detects text regions in all images
#   2. Runs all 3 engines on each region and votes on the correct text
#   3. Only asks for human input when all 3 engines disagree
#   4. Automatically trains both Tesseract and EasyOCR on the result
#
# Usage:
#   python auto_train.py
#
# Install:
#   pip install easyocr pytesseract torch torchvision Pillow numpy requests

import os
import re
import io
import json
import shutil
import subprocess
import glob
import warnings
import numpy as np
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageFilter, ImageEnhance

warnings.filterwarnings('ignore')

# ── Config ─────────────────────────────────────────────────────────────────────
INPUT_DIR      = 'input_images'
TRAIN_DIR      = 'training_data'
TESS_DIR       = os.path.join(TRAIN_DIR, 'tesseract')
EASY_DIR       = os.path.join(TRAIN_DIR, 'easyocr')
LABELS_JSON    = os.path.join(TRAIN_DIR, 'labels.json')
EASY_LABELS    = os.path.join(EASY_DIR,  'labels.txt')
MODEL_OUT      = os.path.join(EASY_DIR,  'custom_model.pth')
TESS_BIN       = r'C:\Program Files\Tesseract-OCR'
TESSDATA_DIR   = os.path.join(TESS_BIN,  'tessdata')
LANG_NAME      = 'custom'
IMG_HEIGHT     = 32
IMG_WIDTH      = 128
EPOCHS         = 30
BATCH_SIZE     = 8
LEARNING_RATE  = 0.001

for d in [TESS_DIR, EASY_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Engine imports ─────────────────────────────────────────────────────────────
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("EasyOCR not installed: pip install easyocr")

try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = os.path.join(TESS_BIN, 'tesseract.exe')
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("pytesseract not installed: pip install pytesseract")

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

try:
    from config import API_KEY as OCRSPACE_KEY
    import requests
    OCRSPACE_AVAILABLE = bool(OCRSPACE_KEY and OCRSPACE_KEY.strip())
except ImportError:
    OCRSPACE_AVAILABLE = False
    OCRSPACE_KEY = ''


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — IMAGE PRE-PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(image_path):
    img = Image.open(image_path).convert('RGB')
    w, h = img.size
    if w < 1200 or h < 1200:
        scale = max(1200 / w, 1200 / h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img = img.convert('L')
    img = ImageEnhance.Contrast(img).enhance(2.0)
    img = ImageEnhance.Sharpness(img).enhance(2.0)
    img = img.filter(ImageFilter.MedianFilter(size=3))
    return img


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — REGION DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def detect_regions(img, easy_reader):
    """Detect word-level regions using EasyOCR (best spatial accuracy)."""
    if not EASYOCR_AVAILABLE or easy_reader is None:
        return []
    arr = np.array(img)
    results = easy_reader.readtext(arr, detail=1, paragraph=False, allowlist=None)
    regions = []
    for bbox, text, conf in results:
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        regions.append({
            'bbox':      [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
            'easy_text': text.strip(),
            'easy_conf': round(conf, 3),
        })
    return regions


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — PER-REGION ENGINE READS
# ══════════════════════════════════════════════════════════════════════════════

def read_region_tesseract(crop_img):
    if not TESSERACT_AVAILABLE:
        return '', 0.0
    try:
        data = pytesseract.image_to_data(
            crop_img,
            config='--oem 3 --psm 7',   # PSM 7 = single line, best for crops
            output_type=pytesseract.Output.DICT
        )
        words, confs = [], []
        for i, w in enumerate(data['text']):
            c = int(data['conf'][i])
            if c > 0 and w.strip():
                words.append(w)
                confs.append(c)
        text     = ' '.join(words)
        avg_conf = (sum(confs) / len(confs) / 100) if confs else 0.0
        return text.strip(), round(avg_conf, 3)
    except Exception:
        return '', 0.0


def read_region_ocrspace(crop_img):
    if not OCRSPACE_AVAILABLE:
        return '', 0.0
    try:
        buf = io.BytesIO()
        crop_img.save(buf, format='PNG')
        buf.seek(0)
        resp = requests.post(
            'https://api.ocr.space/parse/image',
            files={'file': ('crop.png', buf)},
            data={
                'apikey':            OCRSPACE_KEY,
                'language':          'eng',
                'isTable':           'false',
                'detectOrientation': 'false',
                'scale':             'true',
                'OCREngine':         '2',
            },
            timeout=30
        )
        result = resp.json()
        if result.get('OCRExitCode') == 1:
            text = result['ParsedResults'][0].get('ParsedText', '').strip()
            return text, 0.7   # OCR.space doesn't return per-word confidence
        return '', 0.0
    except Exception:
        return '', 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — VOTING & AUTO-RESOLUTION
# ══════════════════════════════════════════════════════════════════════════════

def normalise(text):
    """Lower-case, collapse whitespace for comparison."""
    return re.sub(r'\s+', ' ', text.strip().lower())


def vote(easy_text, tess_text, ocr_text):
    """
    Compare all three engine outputs.
    Returns (winner_text, is_auto, reason)
      is_auto=True  → no human input needed
      is_auto=False → engines disagree, ask user
    """
    candidates = {
        'EasyOCR':   easy_text,
        'Tesseract': tess_text,
        'OCR.space': ocr_text,
    }
    # Filter empty results
    candidates = {k: v for k, v in candidates.items() if v.strip()}

    if not candidates:
        return '', False, 'all_empty'

    if len(candidates) == 1:
        name, text = list(candidates.items())[0]
        return text, True, f'only_{name}'

    norms = {k: normalise(v) for k, v in candidates.items()}

    # Check for majority agreement (2 or 3 match)
    from collections import Counter
    norm_counts = Counter(norms.values())
    most_common_norm, count = norm_counts.most_common(1)[0]

    if count >= 2:
        # At least two engines agree — pick the original text from the winner
        for name, norm in norms.items():
            if norm == most_common_norm:
                return candidates[name], True, f'majority_{count}_of_{len(candidates)}'

    # All disagree — human needed
    return '', False, 'all_disagree'


def ask_human(region_idx, easy_text, tess_text, ocr_text, crop_path):
    """Print options and ask user to choose or type correct text."""
    print(f"\n  [Region {region_idx}] — engines disagree")
    print(f"  Crop: {crop_path}")
    print(f"  1) EasyOCR:   [{easy_text}]")
    print(f"  2) Tesseract: [{tess_text}]")
    print(f"  3) OCR.space: [{ocr_text}]")
    print(f"  Type 1/2/3 to pick an engine, or type the correct text, or s to skip:")

    choice = input("  > ").strip()

    if choice == '1':
        return easy_text
    elif choice == '2':
        return tess_text
    elif choice == '3':
        return ocr_text
    elif choice.lower() == 's':
        return None
    elif choice:
        return choice
    else:
        # Default to EasyOCR if Enter pressed
        return easy_text or tess_text or ocr_text


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — DATA COLLECTION LOOP
# ══════════════════════════════════════════════════════════════════════════════

def collect_training_data(easy_reader):
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    images = [
        os.path.join(INPUT_DIR, f)
        for f in os.listdir(INPUT_DIR)
        if os.path.splitext(f)[1].lower() in extensions
    ]

    if not images:
        print(f"No images found in '{INPUT_DIR}'")
        return []

    # Load existing labels to allow resume
    if os.path.exists(LABELS_JSON):
        with open(LABELS_JSON) as f:
            all_labels = json.load(f)
        existing_crops = {l['crop'] for l in all_labels}
        print(f"Resuming — {len(all_labels)} labels already exist")
    else:
        all_labels     = []
        existing_crops = set()

    auto_count  = 0
    human_count = 0
    skip_count  = 0

    for img_path in images:
        base = os.path.splitext(os.path.basename(img_path))[0]
        print(f"\n{'='*60}")
        print(f"  Processing: {os.path.basename(img_path)}")
        print(f"{'='*60}")

        img       = preprocess(img_path)
        img_pil   = Image.open(img_path).convert('RGB')  # original for crops
        regions   = detect_regions(img, easy_reader)

        print(f"  Detected {len(regions)} regions")

        # Save full image as TIFF for Tesseract training
        tiff_path = os.path.join(TESS_DIR, f'{base}.tif')
        img.save(tiff_path, format='TIFF')

        annotated_regions = []

        for idx, region in enumerate(regions):
            bbox      = region['bbox']
            easy_text = region['easy_text']

            # Generate crop filename
            crop_name = f'{base}_r{idx:04d}.png'
            crop_path = os.path.join(EASY_DIR, crop_name)

            # Skip if already labelled
            if crop_name in existing_crops:
                continue

            # Crop region from original image
            x1, y1, x2, y2 = bbox
            pad = 4
            crop = img_pil.crop((
                max(0, x1-pad), max(0, y1-pad),
                min(img_pil.width, x2+pad), min(img_pil.height, y2+pad)
            ))
            crop.save(crop_path)

            # Read with Tesseract and OCR.space on the crop
            tess_text, tess_conf = read_region_tesseract(crop)
            ocr_text,  ocr_conf  = read_region_ocrspace(crop)

            # Vote
            winner_text, is_auto, reason = vote(easy_text, tess_text, ocr_text)

            if is_auto:
                correct = winner_text
                auto_count += 1
                print(f"  [{idx+1}/{len(regions)}] AUTO [{reason}]: {correct[:60]}")
            else:
                correct = ask_human(idx+1, easy_text, tess_text, ocr_text, crop_path)
                if correct is None:
                    skip_count += 1
                    os.remove(crop_path)
                    continue
                human_count += 1

            region['correct'] = correct
            annotated_regions.append(region)

            # Append to EasyOCR labels file
            with open(EASY_LABELS, 'a', encoding='utf-8') as f:
                f.write(f"{os.path.abspath(crop_path)}\t{correct}\n")

            # Append to global labels
            all_labels.append({
                'image':     os.path.basename(img_path),
                'crop':      crop_name,
                'bbox':      bbox,
                'correct':   correct,
                'easy_text': easy_text,
                'tess_text': tess_text,
                'ocr_text':  ocr_text,
                'auto':      is_auto,
                'reason':    reason,
                'timestamp': datetime.now().isoformat()
            })
            existing_crops.add(crop_name)

        # Write Tesseract .box file for this image
        if annotated_regions:
            box_path = os.path.join(TESS_DIR, f'{base}.box')
            _write_box_file(annotated_regions, img.height, box_path)

        # Save labels after each image (safe against interruption)
        with open(LABELS_JSON, 'w', encoding='utf-8') as f:
            json.dump(all_labels, f, indent=2, ensure_ascii=False)

    total = len(all_labels)
    print(f"\n  Data collection complete!")
    print(f"  Auto-labelled:  {auto_count}")
    print(f"  Human-labelled: {human_count}")
    print(f"  Skipped:        {skip_count}")
    print(f"  Total labels:   {total}")
    return all_labels


def _write_box_file(regions, img_height, path):
    with open(path, 'w', encoding='utf-8') as f:
        for r in regions:
            x1, y1, x2, y2 = r['bbox']
            t_y1 = img_height - y2
            t_y2 = img_height - y1
            for char in r.get('correct', ''):
                if char != ' ':
                    f.write(f"{char} {x1} {t_y1} {x2} {t_y2} 0\n")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — TESSERACT TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def run_cmd(cmd, desc):
    print(f"  {desc}...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  ERROR: {r.stderr.strip()[:200]}")
        return False
    return True


def train_tesseract():
    print(f"\n{'='*60}")
    print("  Training Tesseract")
    print(f"{'='*60}")

    pairs = [
        (f, f.replace('.tif', '.box'))
        for f in glob.glob(os.path.join(TESS_DIR, '*.tif'))
        if os.path.exists(f.replace('.tif', '.box'))
    ]
    if not pairs:
        print("  No .tif/.box pairs found — skipping Tesseract training")
        return False

    orig_dir = os.getcwd()
    os.chdir(TESS_DIR)

    base_names = []
    print(f"\n  [1/5] Generating feature files from {len(pairs)} image(s)...")
    for tif, box in pairs:
        b = os.path.splitext(os.path.basename(tif))[0]
        ok = run_cmd(
            [os.path.join(TESS_BIN, 'tesseract.exe'),
             os.path.basename(tif),
             f'{LANG_NAME}.{b}.exp0',
             'nobatch', 'box.train'],
            f"Processing {b}"
        )
        if ok:
            base_names.append(b)

    if not base_names:
        os.chdir(orig_dir)
        return False

    box_files = [f'{LANG_NAME}.{b}.exp0.box' for b in base_names
                 if os.path.exists(f'{LANG_NAME}.{b}.exp0.box')]
    if not box_files:
        box_files = [os.path.basename(p) for _, p in pairs]

    print("\n  [2/5] Extracting unicharset...")
    run_cmd([os.path.join(TESS_BIN, 'unicharset_extractor.exe')] + box_files,
            "unicharset_extractor")

    print("\n  [3/5] Shape clustering (mftraining)...")
    tr_files = glob.glob('*.tr')
    run_cmd([os.path.join(TESS_BIN, 'mftraining.exe'),
             '-F', os.path.join(TESSDATA_DIR, 'font_properties'),
             '-U', 'unicharset',
             '-O', f'{LANG_NAME}.unicharset'] + tr_files,
            "mftraining")

    print("\n  [4/5] Character normalization (cntraining)...")
    run_cmd([os.path.join(TESS_BIN, 'cntraining.exe')] + tr_files, "cntraining")

    for fname in ['shapetable', 'inttemp', 'pffmtable', 'normproto']:
        if os.path.exists(fname):
            shutil.move(fname, f'{LANG_NAME}.{fname}')

    print("\n  [5/5] Combining traineddata...")
    run_cmd([os.path.join(TESS_BIN, 'combine_tessdata.exe'), f'{LANG_NAME}.'],
            "combine_tessdata")

    out = f'{LANG_NAME}.traineddata'
    if os.path.exists(out):
        dest = os.path.join(TESSDATA_DIR, out)
        shutil.copy(out, dest)
        print(f"\n  Tesseract model saved to: {dest}")
        print(f"  Add  -l {LANG_NAME}  to your Tesseract config in ocr_pipeline.py")
    else:
        print("  traineddata not created — check errors above")

    os.chdir(orig_dir)
    return True


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — EASYOCR TRAINING
# ══════════════════════════════════════════════════════════════════════════════

class OCRDataset:
    pass   # defined below only if torch is available

if TORCH_AVAILABLE:
    from torch.utils.data import Dataset as TorchDataset

    class OCRDataset(TorchDataset):
        def __init__(self, labels_file, transform=None):
            self.samples   = []
            self.transform = transform
            self.charset   = self._build_charset(labels_file)
            self.char2idx  = {c: i+1 for i, c in enumerate(self.charset)}
            self.idx2char  = {i+1: c for i, c in enumerate(self.charset)}

            with open(labels_file, encoding='utf-8') as f:
                for line in f:
                    if '\t' in line:
                        path, text = line.strip().split('\t', 1)
                        if os.path.exists(path) and text.strip():
                            self.samples.append((path, text.strip()))

        def _build_charset(self, labels_file):
            chars = set()
            with open(labels_file, encoding='utf-8') as f:
                for line in f:
                    if '\t' in line:
                        _, text = line.strip().split('\t', 1)
                        chars.update(text)
            return sorted(chars)

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            path, text = self.samples[idx]
            img = Image.open(path).convert('L')
            img = img.resize((IMG_WIDTH, IMG_HEIGHT), Image.LANCZOS)
            if self.transform:
                img = self.transform(img)
            label = torch.tensor(
                [self.char2idx.get(c, 0) for c in text], dtype=torch.long
            )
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
            x = self.fc(x).permute(1, 0, 2)
            return x


def collate_fn(batch):
    images, labels, lengths = zip(*batch)
    return torch.stack(images), torch.cat(labels), torch.tensor(lengths, dtype=torch.long)


def train_easyocr():
    print(f"\n{'='*60}")
    print("  Training EasyOCR")
    print(f"{'='*60}")

    if not TORCH_AVAILABLE:
        print("  PyTorch not available — skipping EasyOCR training")
        return False

    if not os.path.exists(EASY_LABELS):
        print(f"  Labels file not found: {EASY_LABELS}")
        return False

    xform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = OCRDataset(EASY_LABELS, transform=xform)
    if len(dataset) == 0:
        print("  No valid training samples")
        return False

    loader = DataLoader(
        dataset,
        batch_size=min(BATCH_SIZE, len(dataset)),
        shuffle=True,
        collate_fn=collate_fn
    )

    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model     = SimpleCRNN(len(dataset.charset)).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    print(f"  Samples: {len(dataset)}  |  Classes: {len(dataset.charset)}  |  Device: {device}")
    print(f"  Epochs:  {EPOCHS}  |  Batch: {BATCH_SIZE}\n")

    best_loss = float('inf')
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for images, labels, lengths in loader:
            images = images.to(device)
            optimizer.zero_grad()
            out    = model(images)
            T, B   = out.size(0), out.size(1)
            inp_len = torch.full((B,), T, dtype=torch.long, device=device)
            loss   = criterion(out.log_softmax(2), labels.to(device), inp_len, lengths.to(device))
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
            torch.save({
                'epoch':       epoch,
                'model_state': model.state_dict(),
                'charset':     dataset.charset,
                'char2idx':    dataset.char2idx,
                'idx2char':    dataset.idx2char,
                'loss':        best_loss,
            }, MODEL_OUT)

    print(f"\n  EasyOCR model saved to: {MODEL_OUT}")
    print(f"  Best loss: {best_loss:.4f}")
    return True


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*60)
    print("  Automated OCR Training Pipeline")
    print("="*60)
    print("  Engines will vote on each region automatically.")
    print("  You will only be asked when all 3 engines disagree.\n")

    # Init EasyOCR reader
    easy_reader = None
    if EASYOCR_AVAILABLE:
        print("Loading EasyOCR...")
        easy_reader = easyocr.Reader(['en'], gpu=False)
        print("EasyOCR ready\n")

    # ── Step 1: Collect & auto-label training data ─────────────────────────────
    labels = collect_training_data(easy_reader)
    if not labels:
        print("No training data collected. Exiting.")
        return

    # ── Step 2: Train Tesseract ────────────────────────────────────────────────
    print("\nStarting Tesseract training...")
    train_tesseract()

    # ── Step 3: Train EasyOCR ──────────────────────────────────────────────────
    print("\nStarting EasyOCR training...")
    train_easyocr()

    print("\n" + "="*60)
    print("  All training complete!")
    print("="*60)
    print(f"  Labels saved:       {LABELS_JSON}")
    print(f"  EasyOCR model:      {MODEL_OUT}")
    print(f"  Tesseract model:    {os.path.join(TESSDATA_DIR, LANG_NAME + '.traineddata')}")
    print(f"\n  To use in ocr_pipeline.py:")
    print(f"    Tesseract: add  -l {LANG_NAME}  to the config string")
    print(f"    EasyOCR:   the pipeline auto-loads {MODEL_OUT} if it exists")


if __name__ == '__main__':
    os.chdir(Path(__file__).parent)
    main()