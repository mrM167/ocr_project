# train_easyocr.py
# Step 2b: Fine-tune EasyOCR on your annotated data
#
# Prerequisites:
#   - Run train_data_creator.py first
#   - pip install easyocr torch torchvision Pillow numpy
#
# Output:
#   training_data/easyocr/custom_model.pth
#
# The pipeline will automatically use this model when it exists.

import os
import json
import shutil
import numpy as np
from pathlib import Path
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not installed. Run: pip install torch torchvision")

try:
    import easyocr
    from easyocr.model.vgg_model import VGG_FeatureExtractor
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

EASY_TRAIN_DIR = 'training_data/easyocr'
LABELS_FILE    = os.path.join(EASY_TRAIN_DIR, 'labels.txt')
MODEL_OUT      = os.path.join(EASY_TRAIN_DIR, 'custom_model.pth')
IMG_HEIGHT     = 32      # EasyOCR standard input height
IMG_WIDTH      = 128     # Fixed width (images are resized)
EPOCHS         = 30
BATCH_SIZE     = 8
LEARNING_RATE  = 0.001


# ── Dataset ────────────────────────────────────────────────────────────────────

class OCRDataset(Dataset):
    def __init__(self, labels_file, transform=None):
        self.samples = []
        self.transform = transform
        self.charset = self._build_charset(labels_file)
        self.char2idx = {c: i+1 for i, c in enumerate(self.charset)}  # 0 = blank for CTC
        self.idx2char = {i+1: c for i, c in enumerate(self.charset)}

        with open(labels_file, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if '\t' not in line:
                    continue
                path, text = line.split('\t', 1)
                if os.path.exists(path) and text.strip():
                    self.samples.append((path, text.strip()))

        print(f"  Dataset: {len(self.samples)} samples, {len(self.charset)} unique characters")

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
        img_path, text = self.samples[idx]
        img = Image.open(img_path).convert('L')  # Greyscale
        img = img.resize((IMG_WIDTH, IMG_HEIGHT), Image.LANCZOS)
        if self.transform:
            img = self.transform(img)
        # Encode text as index sequence
        label = torch.tensor([self.char2idx.get(c, 0) for c in text], dtype=torch.long)
        return img, label, len(label)


def collate_fn(batch):
    images, labels, lengths = zip(*batch)
    images  = torch.stack(images)
    labels  = torch.cat(labels)
    lengths = torch.tensor(lengths, dtype=torch.long)
    return images, labels, lengths


# ── Simple CRNN model ──────────────────────────────────────────────────────────

class SimpleCRNN(nn.Module):
    """
    Lightweight CRNN: CNN feature extractor + bidirectional LSTM + CTC output.
    Suitable for fine-tuning on small custom datasets.
    """
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32,  kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128,kernel_size=3, padding=1), nn.ReLU(),
        )
        self.rnn = nn.LSTM(
            input_size=128 * (IMG_HEIGHT // 4),
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )
        self.fc = nn.Linear(512, num_classes + 1)  # +1 for CTC blank

    def forward(self, x):
        # x: (batch, 1, H, W)
        x = self.cnn(x)                        # (batch, C, H', W')
        b, c, h, w = x.size()
        x = x.permute(0, 3, 1, 2)             # (batch, W', C, H')
        x = x.reshape(b, w, c * h)            # (batch, W', features)
        x, _ = self.rnn(x)                    # (batch, W', 512)
        x = self.fc(x)                        # (batch, W', num_classes+1)
        x = x.permute(1, 0, 2)               # (W', batch, num_classes+1) for CTC
        return x


# ── Training loop ──────────────────────────────────────────────────────────────

def train():
    print("\n" + "="*60)
    print("  EasyOCR Fine-Tuning")
    print("="*60)

    if not TORCH_AVAILABLE:
        print("PyTorch is required. Run: pip install torch torchvision")
        return False

    if not os.path.exists(LABELS_FILE):
        print(f"Labels file not found: {LABELS_FILE}")
        print("Run train_data_creator.py first.")
        return False

    # ── Dataset & loader ──────────────────────────────────────────────────────
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = OCRDataset(LABELS_FILE, transform=transform)
    if len(dataset) == 0:
        print("No valid training samples found. Check your labels.txt")
        return False

    loader = DataLoader(
        dataset,
        batch_size=min(BATCH_SIZE, len(dataset)),
        shuffle=True,
        collate_fn=collate_fn
    )

    num_classes = len(dataset.charset)
    print(f"\n  Classes: {num_classes}")
    print(f"  Samples: {len(dataset)}")
    print(f"  Epochs:  {EPOCHS}")
    print(f"  Batch:   {BATCH_SIZE}\n")

    # ── Model, loss, optimiser ─────────────────────────────────────────────────
    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model     = SimpleCRNN(num_classes).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    print(f"  Training on: {device}")

    best_loss = float('inf')

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0

        for images, labels, lengths in loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            output = model(images)                          # (T, B, C)
            T, B   = output.size(0), output.size(1)
            input_lengths = torch.full((B,), T, dtype=torch.long, device=device)
            log_probs = output.log_softmax(2)

            loss = criterion(log_probs, labels, input_lengths, lengths.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(loader)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{EPOCHS}  Loss: {avg_loss:.4f}")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch':      epoch,
                'model_state': model.state_dict(),
                'charset':    dataset.charset,
                'char2idx':   dataset.char2idx,
                'idx2char':   dataset.idx2char,
                'loss':       best_loss,
            }, MODEL_OUT)

    print(f"\n  Training complete! Best loss: {best_loss:.4f}")
    print(f"  Model saved to: {MODEL_OUT}")
    print(f"\n  The pipeline will automatically use this model.")
    print(f"  It will be loaded in ocr_pipeline.py alongside the default EasyOCR model.")
    return True


def decode_prediction(output, idx2char):
    """Greedy CTC decode — useful for testing the model after training."""
    pred_indices = output.argmax(2).squeeze(1).tolist()
    chars = []
    prev = None
    for idx in pred_indices:
        if idx != 0 and idx != prev:
            chars.append(idx2char.get(idx, '?'))
        prev = idx
    return ''.join(chars)


if __name__ == '__main__':
    os.chdir(Path(__file__).parent)
    train()