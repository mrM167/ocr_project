# train_tesseract.py
# Step 2a: Train Tesseract on your annotated data
#
# Prerequisites:
#   - Run train_data_creator.py first
#   - Tesseract must be installed with training tools:
#       https://github.com/UB-Mannheim/tesseract/wiki
#   - Install: pip install pytesseract Pillow
#
# Output:
#   training_data/tesseract/custom.traineddata
#   Copy this file to:
#   C:\Program Files\Tesseract-OCR\tessdata\custom.traineddata
#
# Then use it in ocr_pipeline.py by adding lang='custom' to pytesseract calls.

import os
import sys
import glob
import shutil
import subprocess
from pathlib import Path

TESS_DIR      = 'training_data/tesseract'
TESS_BIN      = r'C:\Program Files\Tesseract-OCR'
LANG_NAME     = 'custom'   # Name for your custom language/model
TESSDATA_DIR  = os.path.join(TESS_BIN, 'tessdata')


def run_cmd(cmd, desc):
    print(f"  {desc}...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR: {result.stderr.strip()}")
        return False
    if result.stdout.strip():
        print(f"  {result.stdout.strip()}")
    return True


def check_tools():
    """Verify Tesseract training tools are available."""
    tools = ['tesseract', 'combine_tessdata', 'unicharset_extractor', 'mftraining', 'cntraining']
    missing = []
    for tool in tools:
        path = os.path.join(TESS_BIN, f'{tool}.exe')
        if not os.path.exists(path):
            missing.append(tool)
    if missing:
        print(f"Missing Tesseract training tools: {', '.join(missing)}")
        print("Download the full Tesseract installer with training tools from:")
        print("https://github.com/UB-Mannheim/tesseract/wiki")
        return False
    return True


def get_training_files():
    """Find all .tif/.box pairs in the training directory."""
    tif_files = glob.glob(os.path.join(TESS_DIR, '*.tif'))
    pairs = []
    for tif in tif_files:
        box = tif.replace('.tif', '.box')
        if os.path.exists(box):
            pairs.append((tif, box))
        else:
            print(f"  Warning: no .box file for {os.path.basename(tif)} — skipping")
    return pairs


def train():
    print("\n" + "="*60)
    print("  Tesseract Custom Training")
    print("="*60)

    if not check_tools():
        return False

    pairs = get_training_files()
    if not pairs:
        print("No training pairs found in training_data/tesseract/")
        print("Run train_data_creator.py first.")
        return False

    print(f"Found {len(pairs)} training image(s)")
    os.chdir(TESS_DIR)

    # ── Step 1: Generate .tr files from each image+box pair ───────────────────
    print("\n[1/5] Generating feature files...")
    base_names = []
    for tif_path, box_path in pairs:
        base = os.path.splitext(os.path.basename(tif_path))[0]
        tr_file = f'{LANG_NAME}.{base}.exp0.tr'
        ok = run_cmd(
            [os.path.join(TESS_BIN, 'tesseract.exe'),
             os.path.basename(tif_path),
             f'{LANG_NAME}.{base}.exp0',
             'nobatch', 'box.train'],
            f"Processing {base}"
        )
        if ok:
            base_names.append(base)

    if not base_names:
        print("No feature files generated. Check your .box files.")
        return False

    # ── Step 2: Extract unicharset ─────────────────────────────────────────────
    print("\n[2/5] Extracting character set...")
    box_files = [f'{LANG_NAME}.{b}.exp0.box' for b in base_names
                 if os.path.exists(f'{LANG_NAME}.{b}.exp0.box')]
    if not box_files:
        # Fall back to plain .box files
        box_files = [os.path.basename(p) for _, p in pairs]

    run_cmd(
        [os.path.join(TESS_BIN, 'unicharset_extractor.exe')] + box_files,
        "Extracting unicharset"
    )

    # ── Step 3: Shape clustering ───────────────────────────────────────────────
    print("\n[3/5] Shape clustering (mftraining)...")
    tr_files = glob.glob('*.tr')
    run_cmd(
        [os.path.join(TESS_BIN, 'mftraining.exe'),
         '-F', os.path.join(TESSDATA_DIR, 'font_properties'),
         '-U', 'unicharset',
         '-O', f'{LANG_NAME}.unicharset'] + tr_files,
        "mftraining"
    )

    # ── Step 4: Character normalization ───────────────────────────────────────
    print("\n[4/5] Character normalization (cntraining)...")
    run_cmd(
        [os.path.join(TESS_BIN, 'cntraining.exe')] + tr_files,
        "cntraining"
    )

    # Rename output files with lang prefix
    for fname in ['shapetable', 'inttemp', 'pffmtable', 'normproto']:
        if os.path.exists(fname):
            dest = f'{LANG_NAME}.{fname}'
            shutil.move(fname, dest)
            print(f"  Renamed {fname} -> {dest}")

    # ── Step 5: Combine into .traineddata ──────────────────────────────────────
    print("\n[5/5] Combining into traineddata file...")
    out_file = f'{LANG_NAME}.traineddata'
    run_cmd(
        [os.path.join(TESS_BIN, 'combine_tessdata.exe'), f'{LANG_NAME}.'],
        f"Creating {out_file}"
    )

    if os.path.exists(out_file):
        dest = os.path.join(TESSDATA_DIR, out_file)
        shutil.copy(out_file, dest)
        print(f"\n  Traineddata file copied to: {dest}")
        print(f"\n  To use your custom model, change this line in ocr_pipeline.py:")
        print(f"    config = '--oem 3 --psm 3'")
        print(f"  to:")
        print(f"    config = '--oem 3 --psm 3 -l {LANG_NAME}'")
        print(f"\n  Training complete!")
        return True
    else:
        print(f"  {out_file} was not created. Check errors above.")
        return False


if __name__ == '__main__':
    os.chdir(Path(__file__).parent)
    train()