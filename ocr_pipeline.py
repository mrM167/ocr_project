 
import os
import re
import io
import json
import warnings
import numpy as np
import requests
from datetime import datetime
from PIL import Image, ImageFilter, ImageEnhance
from docx import Document
from docx.shared import Pt
from spellchecker import SpellChecker
 
warnings.filterwarnings("ignore")
 
# ── Load API key ───────────────────────────────────────────────────────────────
try:
    from config import API_KEY as OCRSPACE_API_KEY
    OCRSPACE_AVAILABLE = bool(OCRSPACE_API_KEY and OCRSPACE_API_KEY.strip())
except ImportError:
    OCRSPACE_API_KEY = ""
    OCRSPACE_AVAILABLE = False
 
# ── Engine imports ─────────────────────────────────────────────────────────────
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("  EasyOCR not installed. Run: pip install easyocr")
 
try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("  pytesseract not installed. Run: pip install pytesseract")
 
 
# ══════════════════════════════════════════════════════════════════════════════
class TripleOCRPipeline:
 
    def __init__(self):
        self.spell = SpellChecker()
 
        if EASYOCR_AVAILABLE:
            print("Loading EasyOCR model (first run may take a minute)...")
            self.easy_reader = easyocr.Reader(['en'], gpu=False)
            print("EasyOCR ready")
        else:
            self.easy_reader = None
 
    # ── Pre-processing ─────────────────────────────────────────────────────────
 
    def preprocess(self, image_path):
        """Enhance image: upscale, greyscale, contrast, sharpen, denoise."""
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
 
    def compress_for_upload(self, image_path, max_bytes=1_400_000):
        """Compress image to stay under OCR.space 1.5 MB limit."""
        with Image.open(image_path) as img:
            if img.mode not in ('RGB', 'L'):
                img = img.convert('RGB')
            for quality in [90, 80, 70, 60, 50]:
                buf = io.BytesIO()
                img.save(buf, format='JPEG', quality=quality, optimize=True)
                if buf.tell() <= max_bytes:
                    buf.seek(0)
                    return buf, 'compressed.jpg'
            # Last resort: halve dimensions
            img = img.resize((img.width // 2, img.height // 2), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format='JPEG', quality=60, optimize=True)
            buf.seek(0)
            return buf, 'compressed.jpg'
 
    # ── Engine 1: OCR.space ────────────────────────────────────────────────────
 
    def run_ocrspace(self, image_path):
        """Call OCR.space API and return (paragraphs_list, avg_confidence)."""
        if not OCRSPACE_AVAILABLE:
            return [], 0.0
        try:
            file_size = os.path.getsize(image_path)
            if file_size > 1_400_000:
                file_data, file_name = self.compress_for_upload(image_path)
            else:
                file_data = open(image_path, 'rb')
                file_name = os.path.basename(image_path)
 
            payload = {
                'apikey': OCRSPACE_API_KEY,
                'language': 'eng',
                'isCreateSearchablePdf': 'false',
                'isTable': 'true',
                'detectOrientation': 'true',
                'scale': 'true',
                'OCREngine': '2',        # Engine 2 is more accurate for printed text
            }
            response = requests.post(
                'https://api.ocr.space/parse/image',
                files={'file': (file_name, file_data)},
                data=payload,
                timeout=60
            )
            if hasattr(file_data, 'close'):
                file_data.close()
 
            result = response.json()
            if result.get('OCRExitCode') != 1:
                print(f"  OCR.space failed: {result.get('ErrorMessage', result.get('error', 'Unknown'))}")
                return [], 0.0
 
            # Extract text with line/paragraph structure from OCR.space
            paragraphs = []
            confidences = []
            for page in result.get('ParsedResults', []):
                raw = page.get('ParsedText', '')
                # OCR.space uses \r\n; double newlines = paragraph break
                paras = re.split(r'(\r?\n){2,}', raw)
                for p in paras:
                    p = p.strip()
                    if p and not re.match(r'^[\r\n]+$', p):
                        paragraphs.append(p.replace('\r\n', '\n').replace('\r', '\n'))
                # Confidence from TextOverlay if available
                overlay = page.get('TextOverlay', {})
                for line in overlay.get('Lines', []):
                    for word in line.get('Words', []):
                        conf = word.get('WordConfidence')
                        if conf is not None:
                            confidences.append(float(conf) / 100)
 
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.5
            print(f"  OCR.space  -> {len(paragraphs)} paragraphs, confidence {avg_conf:.2%}")
            return paragraphs, avg_conf
 
        except Exception as e:
            print(f"  OCR.space error: {e}")
            return [], 0.0
 
    # ── Engine 2: EasyOCR ──────────────────────────────────────────────────────
 
    def run_easyocr(self, img):
        """Run EasyOCR and return (paragraphs_list, avg_confidence)."""
        if not EASYOCR_AVAILABLE or self.easy_reader is None:
            return [], 0.0
        try:
            img_array = np.array(img)
            results = self.easy_reader.readtext(img_array, detail=1, paragraph=True, allowlist=None)
            if not results:
                return [], 0.0
 
            paragraphs = [r[1] for r in results]
            confs      = [r[2] for r in results]
            avg_conf   = sum(confs) / len(confs) if confs else 0.0
 
            print(f"  EasyOCR    -> {len(paragraphs)} paragraphs, confidence {avg_conf:.2%}")
            return paragraphs, avg_conf
        except Exception as e:
            print(f"  EasyOCR error: {e}")
            return [], 0.0
 
    # ── Engine 3: Tesseract ────────────────────────────────────────────────────
 
    def run_tesseract(self, img):
        """Run Tesseract and return (paragraphs_list, avg_confidence)."""
        if not TESSERACT_AVAILABLE:
            return [], 0.0
        try:
            config = '--oem 3 --psm 3 -c preserve_interword_spaces=1'
            data = pytesseract.image_to_data(
                img, config=config, output_type=pytesseract.Output.DICT
            )
 
            # Group words by (block, paragraph) to reconstruct paragraphs
            para_map  = {}
            para_conf = {}
            for i, word in enumerate(data['text']):
                conf = int(data['conf'][i])
                if conf > 0 and word.strip():
                    key = (data['block_num'][i], data['par_num'][i])
                    para_map.setdefault(key, []).append(word)
                    para_conf.setdefault(key, []).append(conf)
 
            paragraphs   = [' '.join(words) for words in para_map.values()]
            all_confs    = [c for clist in para_conf.values() for c in clist]
            avg_conf     = (sum(all_confs) / len(all_confs) / 100) if all_confs else 0.0
 
            print(f"  Tesseract  -> {len(paragraphs)} paragraphs, confidence {avg_conf:.2%}")
            return paragraphs, avg_conf
        except Exception as e:
            print(f"  Tesseract error: {e}")
            return [], 0.0
 
    # ── Scoring & comparison ───────────────────────────────────────────────────
 
    def score_engine(self, paragraphs, conf):
        """Score an engine's output — higher is better."""
        if not paragraphs:
            return 0.0
        text = ' '.join(paragraphs)
        if not text.strip():
            return 0.0
 
        # Spell accuracy
        words = [w for w in re.findall(r'[a-zA-Z]{3,}', text)]
        spell_score = (1 - len(self.spell.unknown(words)) / len(words)) if words else 0.0
 
        # Word count score (more complete = better, capped at 1)
        word_score = min(len(text.split()) / 400, 1.0)
 
        # Paragraph structure score (having multiple paragraphs is a good sign)
        para_score = min(len(paragraphs) / 10, 1.0)
 
        # Weighted total
        total = (conf * 0.50) + (spell_score * 0.30) + (word_score * 0.10) + (para_score * 0.10)
        return round(total, 4)
 
    def compare_and_select(self, ocr_paras, ocr_conf, easy_paras, easy_conf, tess_paras, tess_conf):
        """Score all three engines, print comparison table, return best + merged."""
        scores = {
            'OCR.space': (self.score_engine(ocr_paras,  ocr_conf),  ocr_paras,  ocr_conf),
            'EasyOCR':   (self.score_engine(easy_paras, easy_conf), easy_paras, easy_conf),
            'Tesseract': (self.score_engine(tess_paras, tess_conf), tess_paras, tess_conf),
        }
 
        print("\n  +-------------+------------+----------+-----------+")
        print("  | Engine      | Score      | Conf     | Paragraphs|")
        print("  +-------------+------------+----------+-----------+")
        for name, (score, paras, conf) in scores.items():
            print(f"  | {name:<11} | {score:<10.4f} | {conf:<8.2%} | {len(paras):<9} |")
        print("  +-------------+------------+----------+-----------+")
 
        winner = max(scores, key=lambda k: scores[k][0])
        print(f"\n  Winner: {winner} (score {scores[winner][0]:.4f})\n")
 
        best_paras = scores[winner][1]
 
        # Merge: keep best as base, add unique paragraphs from others
        merged_paras = list(best_paras)
        best_lower   = {p.lower().strip() for p in best_paras}
        for name, (_, paras, _) in scores.items():
            if name == winner:
                continue
            for p in paras:
                p_stripped = p.strip()
                if p_stripped and p_stripped.lower() not in best_lower:
                    merged_paras.append(p_stripped)
                    best_lower.add(p_stripped.lower())
 
        return best_paras, merged_paras, winner, {k: v[0] for k, v in scores.items()}
 
    # ── Paragraph & sentence correction ───────────────────────────────────────
 
    def remove_emojis(self, text):
        emoji_re = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "\U0001F900-\U0001F9FF"
            "]+", flags=re.UNICODE
        )
        return emoji_re.sub('', text)
 
    def fix_sentences(self, text):
        """
        Sentence-level corrections:
        - Ensure sentences start with capital letter
        - Ensure sentences end with punctuation
        - Fix broken sentences split across lines
        - Fix common OCR character swaps
        """
        if not text:
            return text
 
        # Remove emojis
        text = self.remove_emojis(text)
 
        # Common OCR character swaps (context-aware)
        text = re.sub(r'(?<![.\w])0(?![.\w])', 'O', text)
        text = re.sub(r'(?<![.\w])1(?![.\w])', 'I', text)
        text = re.sub(r'\brn\b', 'm', text)
        text = re.sub(r'\bvv\b', 'w', text)
        text = re.sub(r'\bl\b(?=[a-z])', 'I', text)   # lone l before lowercase = I
 
        # Fix broken lines: if a line ends without punctuation and next starts lowercase,
        # they're probably one sentence split across lines — rejoin them
        lines = text.split('\n')
        joined = []
        i = 0
        while i < len(lines):
            line = lines[i].rstrip()
            if (i + 1 < len(lines)
                    and line
                    and not re.search(r'[.!?:;]$', line)
                    and lines[i + 1]
                    and lines[i + 1][0].islower()):
                joined.append(line + ' ' + lines[i + 1].lstrip())
                i += 2
            else:
                joined.append(line)
                i += 1
        text = '\n'.join(joined)
 
        # Capitalise first letter of each sentence
        text = re.sub(
            r'(?<=[.!?]\s)([a-z])',
            lambda m: m.group(1).upper(),
            text
        )
        # Capitalise very first character
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
 
        # Spell-correct pure alpha words only
        corrected = []
        for word in text.split():
            bare = re.sub(r'[^a-zA-Z]', '', word)
            if len(bare) > 3 and word == bare:
                fix = self.spell.correction(word)
                corrected.append(fix if fix else word)
            else:
                corrected.append(word)
        text = ' '.join(corrected)
 
        # Normalise whitespace
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()
 
    def clean_paragraphs(self, paragraphs):
        """Clean and correct each paragraph individually to preserve structure."""
        cleaned = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            para = self.fix_sentences(para)
            if para:
                cleaned.append(para)
        return cleaned
 
    # ── Output writers ─────────────────────────────────────────────────────────
 
    def save_txt(self, paragraphs, path):
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write('\n\n'.join(paragraphs))
            print(f"  Saved TXT  -> {path}")
        except Exception as e:
            print(f"  TXT save failed: {e}")
 
    def save_docx(self, paragraphs, path, title=None):
        try:
            doc = Document()
            if title:
                doc.add_heading(title, level=1)
 
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                lines = para.splitlines()
 
                # Detect heading: single short line, title-case or ALL CAPS, no trailing period
                if (len(lines) == 1
                        and len(para) < 80
                        and (para.isupper() or para.istitle())
                        and not para.endswith('.')):
                    doc.add_heading(para, level=2)
                else:
                    p = doc.add_paragraph()
                    p.paragraph_format.space_after = Pt(6)
                    for j, line in enumerate(lines):
                        if j > 0:
                            p.add_run('\n')
                        run = p.add_run(line)
                        # Bold ALL CAPS short lines within a paragraph
                        if line.strip().isupper() and len(line.strip()) < 60:
                            run.bold = True
 
            doc.save(path)
            print(f"  Saved DOCX -> {path}")
        except Exception as e:
            print(f"  DOCX save failed: {e}")
 
    def save_comparison_report(self, scores, ocr_paras, easy_paras, tess_paras, winner, path):
        """Save a human-readable accuracy comparison report."""
        try:
            doc = Document()
            doc.add_heading('OCR Accuracy Comparison Report', level=1)
            doc.add_paragraph(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
 
            # Scores table
            doc.add_heading('Engine Scores', level=2)
            table = doc.add_table(rows=1, cols=3)
            table.style = 'Table Grid'
            hdr = table.rows[0].cells
            hdr[0].text = 'Engine'
            hdr[1].text = 'Score'
            hdr[2].text = 'Paragraphs'
            engine_data = [
                ('OCR.space', scores.get('OCR.space', 0), ocr_paras),
                ('EasyOCR',   scores.get('EasyOCR',   0), easy_paras),
                ('Tesseract', scores.get('Tesseract', 0), tess_paras),
            ]
            for name, score, paras in engine_data:
                row = table.add_row().cells
                row[0].text = ('*** ' if name == winner else '') + name
                row[1].text = f'{score:.4f}'
                row[2].text = str(len(paras))
 
            doc.add_paragraph(f'\nWinner: {winner}')
 
            # Side-by-side first paragraph preview
            doc.add_heading('First Paragraph Preview Per Engine', level=2)
            for name, paras in [('OCR.space', ocr_paras), ('EasyOCR', easy_paras), ('Tesseract', tess_paras)]:
                doc.add_heading(name, level=3)
                doc.add_paragraph(paras[0] if paras else '(no output)')
 
            doc.save(path)
            print(f"  Saved comparison report -> {path}")
        except Exception as e:
            print(f"  Comparison report failed: {e}")
 
    # ── Main pipeline ──────────────────────────────────────────────────────────
 
    def run_pipeline(self, image_path, output_base_dir='output'):
        print('\n' + '=' * 60)
        print(f'  {os.path.basename(image_path)}')
        print('=' * 60)
 
        if not os.path.exists(image_path):
            print(f'  File not found: {image_path}')
            return False
 
        # 1. Pre-process
        print('  Pre-processing image...')
        img = self.preprocess(image_path)
 
        # 2. Run all three engines
        print('  Running OCR engines...')
        ocr_paras,  ocr_conf  = self.run_ocrspace(image_path)
        easy_paras, easy_conf = self.run_easyocr(img)
        tess_paras, tess_conf = self.run_tesseract(img)
 
        if not ocr_paras and not easy_paras and not tess_paras:
            print('  All engines returned no text. Check the image.')
            return False
 
        # 3. Compare and select best
        print('  Comparing engines...')
        best_paras, merged_paras, winner, scores = self.compare_and_select(
            ocr_paras, ocr_conf, easy_paras, easy_conf, tess_paras, tess_conf
        )
 
        # 4. Clean paragraphs individually (preserves structure)
        print('  Cleaning and correcting text...')
        cleaned_best   = self.clean_paragraphs(best_paras)
        cleaned_merged = self.clean_paragraphs(merged_paras)
 
        # 5. Save outputs
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        out_dir   = os.path.join(output_base_dir, base_name)
        os.makedirs(out_dir, exist_ok=True)
 
        print('  Saving outputs...')
        self.save_txt (cleaned_best,   os.path.join(out_dir, f'{base_name}_best.txt'))
        self.save_docx(cleaned_best,   os.path.join(out_dir, f'{base_name}_best.docx'), title=base_name)
        self.save_txt (cleaned_merged, os.path.join(out_dir, f'{base_name}_merged.txt'))
        self.save_docx(cleaned_merged, os.path.join(out_dir, f'{base_name}_merged.docx'), title=f'{base_name} (merged)')
 
        # Raw engine outputs for manual inspection
        self.save_txt(ocr_paras,  os.path.join(out_dir, f'{base_name}_raw_ocrspace.txt'))
        self.save_txt(easy_paras, os.path.join(out_dir, f'{base_name}_raw_easyocr.txt'))
        self.save_txt(tess_paras, os.path.join(out_dir, f'{base_name}_raw_tesseract.txt'))
 
        # Comparison report
        self.save_comparison_report(
            scores, ocr_paras, easy_paras, tess_paras, winner,
            os.path.join(out_dir, f'{base_name}_comparison.docx')
        )
 
        # Metadata JSON
        try:
            with open(os.path.join(out_dir, f'{base_name}_meta.json'), 'w') as f:
                json.dump({
                    'file': os.path.basename(image_path),
                    'winner': winner,
                    'scores': scores,
                    'ocrspace_conf': round(ocr_conf, 4),
                    'easyocr_conf':  round(easy_conf, 4),
                    'tesseract_conf': round(tess_conf, 4),
                    'timestamp': datetime.now().isoformat()
                }, f, indent=2)
        except Exception as e:
            print(f'  Meta JSON failed: {e}')
 
        print(f'\n  Done! Results in: {out_dir}')
        print('=' * 60)
        return True
 
 
# ── Entry point ────────────────────────────────────────────────────────────────
 
def main():
    if not EASYOCR_AVAILABLE and not TESSERACT_AVAILABLE and not OCRSPACE_AVAILABLE:
        print('No OCR engines available.')
        print('  pip install easyocr pytesseract')
        print('  Tesseract binary: https://github.com/UB-Mannheim/tesseract/wiki')
        return
 
    pipeline = TripleOCRPipeline()
 
    input_folder = 'input_images'
    if not os.path.exists(input_folder):
        os.makedirs(input_folder)
        print(f"Created '{input_folder}' — place your images there and run again.")
        return
 
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    images = [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if os.path.splitext(f)[1].lower() in extensions
    ]
 
    if not images:
        print(f"No images found in '{input_folder}'")
        return
 
    print(f'Found {len(images)} image(s)')
    for img_path in images:
        pipeline.run_pipeline(img_path)
 
    print('\nAll images processed!')
 
 
if __name__ == '__main__':
    main()
 




    