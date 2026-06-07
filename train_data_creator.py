# train_data_creator.py
# Step 1: Create training data from your scanned images
# Run this FIRST before training either engine
#
# Usage:
#   python train_data_creator.py
#
# It will:
#   - Load images from input_images/
#   - Show you each detected text region
#   - Ask you to type the correct text for each region
#   - Save everything to training_data/ in both Tesseract and EasyOCR formats

import os
import re
import json
import shutil
import numpy as np
from PIL import Image, ImageDraw
from datetime import datetime

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False


# ── Directories ────────────────────────────────────────────────────────────────
INPUT_DIR        = 'input_images'
TESS_TRAIN_DIR   = 'training_data/tesseract'   # box files + tiff images
EASY_TRAIN_DIR   = 'training_data/easyocr'     # crops + labels
LABELS_JSON      = 'training_data/labels.json'


class TrainingDataCreator:

    def __init__(self):
        os.makedirs(TESS_TRAIN_DIR, exist_ok=True)
        os.makedirs(EASY_TRAIN_DIR, exist_ok=True)
        os.makedirs(os.path.dirname(LABELS_JSON), exist_ok=True)

        # Load existing labels so you can resume a session
        if os.path.exists(LABELS_JSON):
            with open(LABELS_JSON) as f:
                self.labels = json.load(f)
            print(f"Loaded {len(self.labels)} existing labels from {LABELS_JSON}")
        else:
            self.labels = []

        if EASYOCR_AVAILABLE:
            print("Loading EasyOCR for region detection...")
            self.reader = easyocr.Reader(['en'], gpu=False)
        else:
            self.reader = None

    # ── Region detection ───────────────────────────────────────────────────────

    def detect_regions_easyocr(self, img_array):
        """Use EasyOCR to find text regions in the image."""
        results = self.reader.readtext(img_array, detail=1, paragraph=False)
        regions = []
        for bbox, text, conf in results:
            # bbox = [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            regions.append({
                'bbox': [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                'suggested': text,
                'conf': round(conf, 3)
            })
        return regions

    def detect_regions_tesseract(self, img):
        """Use Tesseract to find text regions."""
        data = pytesseract.image_to_data(
            img,
            config='--oem 3 --psm 3',
            output_type=pytesseract.Output.DICT
        )
        regions = []
        for i, word in enumerate(data['text']):
            conf = int(data['conf'][i])
            if conf > 30 and word.strip():
                x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                regions.append({
                    'bbox': [x, y, x + w, y + h],
                    'suggested': word,
                    'conf': round(conf / 100, 3)
                })
        return regions

    def detect_regions(self, img, img_array):
        """Pick best available engine for region detection."""
        if EASYOCR_AVAILABLE:
            return self.detect_regions_easyocr(img_array)
        elif TESSERACT_AVAILABLE:
            return self.detect_regions_tesseract(img)
        else:
            print("  No engine available for region detection.")
            return []

    # ── Save crop for a region ─────────────────────────────────────────────────

    def save_crop(self, img, bbox, out_path):
        """Crop a region from the image and save it."""
        x1, y1, x2, y2 = bbox
        # Add small padding
        pad = 4
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(img.width,  x2 + pad)
        y2 = min(img.height, y2 + pad)
        crop = img.crop((x1, y1, x2, y2))
        crop.save(out_path)
        return crop

    # ── Tesseract box file ─────────────────────────────────────────────────────

    def make_box_file(self, regions, img_height, box_path):
        """
        Write a Tesseract .box file.
        Format: char x1 y1 x2 y2 page
        Tesseract uses bottom-left origin so y is flipped.
        """
        with open(box_path, 'w', encoding='utf-8') as f:
            for r in regions:
                if not r.get('correct'):
                    continue
                x1, y1, x2, y2 = r['bbox']
                # Flip y for Tesseract coordinate system
                t_y1 = img_height - y2
                t_y2 = img_height - y1
                # Write one box per character
                for char in r['correct']:
                    if char == ' ':
                        continue
                    f.write(f"{char} {x1} {t_y1} {x2} {t_y2} 0\n")

    # ── EasyOCR label file ─────────────────────────────────────────────────────

    def make_easyocr_label(self, crop_path, correct_text, label_file):
        """Append one entry to EasyOCR labels.txt (path\ttext)."""
        with open(label_file, 'a', encoding='utf-8') as f:
            f.write(f"{os.path.abspath(crop_path)}\t{correct_text}\n")

    # ── Interactive annotation ─────────────────────────────────────────────────

    def annotate_image(self, image_path):
        """
        Walk the user through correcting each detected region
        for one image. Prints each region's suggested text and
        asks the user to confirm or correct it.
        """
        base = os.path.splitext(os.path.basename(image_path))[0]
        print(f"\n{'='*60}")
        print(f"  Annotating: {os.path.basename(image_path)}")
        print(f"{'='*60}")

        img       = Image.open(image_path).convert('RGB')
        img_array = np.array(img)

        print("  Detecting text regions...")
        regions = self.detect_regions(img, img_array)
        print(f"  Found {len(regions)} regions\n")

        if not regions:
            print("  No regions detected — skipping.")
            return

        tess_box_path   = os.path.join(TESS_TRAIN_DIR, f'{base}.box')
        tess_tiff_path  = os.path.join(TESS_TRAIN_DIR, f'{base}.tif')
        easy_label_file = os.path.join(EASY_TRAIN_DIR, 'labels.txt')

        # Save full image as TIFF for Tesseract training
        img.save(tess_tiff_path, format='TIFF')

        annotated_regions = []
        skipped = 0

        for idx, region in enumerate(regions):
            suggested = region['suggested'].strip()
            bbox      = region['bbox']
            conf      = region['conf']

            # Crop the region so user can see what we're asking about
            crop_path = os.path.join(EASY_TRAIN_DIR, f'{base}_region_{idx:04d}.png')
            self.save_crop(img, bbox, crop_path)

            print(f"  Region {idx+1}/{len(regions)}  (conf: {conf:.0%})")
            print(f"  Suggested: [{suggested}]")
            print(f"  Crop saved: {crop_path}")
            print(f"  Options:")
            print(f"    Enter  = accept suggested text")
            print(f"    Type   = your correction")
            print(f"    s      = skip this region")
            print(f"    q      = stop annotating this image")

            user_input = input("  > ").strip()

            if user_input.lower() == 'q':
                print("  Stopping annotation for this image.")
                break
            elif user_input.lower() == 's':
                skipped += 1
                os.remove(crop_path)   # Don't keep uncorrected crops
                continue
            else:
                correct = user_input if user_input else suggested

            region['correct'] = correct
            annotated_regions.append(region)

            # Save to EasyOCR labels
            self.make_easyocr_label(crop_path, correct, easy_label_file)

            # Save to global labels JSON
            self.labels.append({
                'image':    os.path.basename(image_path),
                'crop':     os.path.basename(crop_path),
                'bbox':     bbox,
                'correct':  correct,
                'conf':     conf,
                'timestamp': datetime.now().isoformat()
            })

            print(f"  Saved: [{correct}]\n")

        # Write Tesseract box file
        if annotated_regions:
            self.make_box_file(annotated_regions, img.height, tess_box_path)
            print(f"  Tesseract box file -> {tess_box_path}")
            print(f"  Tesseract TIFF     -> {tess_tiff_path}")

        # Save updated labels JSON
        with open(LABELS_JSON, 'w', encoding='utf-8') as f:
            json.dump(self.labels, f, indent=2, ensure_ascii=False)

        total = len(annotated_regions)
        print(f"\n  Done: {total} regions annotated, {skipped} skipped.")

    # ── Run ────────────────────────────────────────────────────────────────────

    def run(self):
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        images = [
            os.path.join(INPUT_DIR, f)
            for f in os.listdir(INPUT_DIR)
            if os.path.splitext(f)[1].lower() in extensions
        ]

        if not images:
            print(f"No images found in '{INPUT_DIR}'")
            return

        print(f"Found {len(images)} image(s) to annotate")
        print("For each region you will see the detected text.")
        print("Press Enter to accept, or type the correct text.\n")

        for img_path in images:
            self.annotate_image(img_path)

        total = len(self.labels)
        print(f"\nAll done! {total} total labelled regions saved to {LABELS_JSON}")
        print("Next steps:")
        print("  Tesseract training -> run: python train_tesseract.py")
        print("  EasyOCR training   -> run: python train_easyocr.py")


if __name__ == '__main__':
    creator = TrainingDataCreator()
    creator.run()