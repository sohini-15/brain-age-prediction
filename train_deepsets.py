"""
Brain Age Estimation - ResMini + DeepSets
Multi-view brain age classification using three orthogonal MRI slices
(axial, coronal, sagittal) processed through a shared ResMini encoder
and aggregated via DeepSets (permutation-invariant set function).
"""

import os
import json
import glob
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import io
import base64

# ===========================================================================
# CONFIG
# ===========================================================================

DATA_ROOT = "D:\\projects\\brain-age-prediction\\data"
OUTPUT_DIR = "D:\\projects\\brain-age-prediction\\output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===========================================================================
# LABELS
# ===========================================================================

label_to_index = {"3yo": 0, "4yo": 0, "5yo": 0, "7yo": 1, "8-12yo": 1, "Adult": 2}
index_to_label = {0: "Ages 3-5", 1: "Ages 7-12", 2: "Adult"}

# ===========================================================================
# DATASET — Pre-cached multi-view
# ===========================================================================

class MultiViewBrainDataset(Dataset):
    """Loads all MRI volumes into memory upfront, extracts three middle slices."""

    def __init__(self, nifti_paths, age_groups, label_mapping):
        self.file_paths = nifti_paths
        self.age_groups = age_groups
        self.label_mapping = label_mapping
        self.resize = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((176, 176)),
            transforms.ToTensor(),
        ])

        self.cached_views = []
        self.cached_labels = []
        for idx in range(len(nifti_paths)):
            pct = int((idx + 1) / len(nifti_paths) * 100)
            bar = "#" * (pct // 2) + "-" * (50 - pct // 2)
            print("\r  Loading MRI scans [" + bar + "] " + str(idx + 1) + "/" + str(len(nifti_paths)), end="", flush=True)
            volume = nib.load(nifti_paths[idx]).get_fdata()
            axial = volume[:, :, volume.shape[2] // 2].astype(np.float32)
            coronal = volume[:, volume.shape[1] // 2, :].astype(np.float32)
            sagittal = volume[volume.shape[0] // 2, :, :].astype(np.float32)
            views = torch.stack([
                self.resize(axial),
                self.resize(coronal),
                self.resize(sagittal),
            ], dim=0)
            self.cached_views.append(views)
            self.cached_labels.append(label_mapping[age_groups[idx]])
        print("")
        print("  All " + str(len(nifti_paths)) + " volumes cached in memory.")

    def __len__(self):
        return len(self.cached_views)

    def __getitem__(self, idx):
        return self.cached_views[idx], self.cached_labels[idx]

# ===========================================================================
# MODEL
# ===========================================================================

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResMiniEncoder(nn.Module):
    """Per-element encoder (phi) in DeepSets. Single 176x176 MRI slice -> 64-dim embedding."""

    def __init__(self):
        super().__init__()
        self.in_channels = 8
        self.conv1 = nn.Conv2d(1, 8, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.layer1 = self._make_layer(8, stride=1, num_blocks=2)
        self.layer2 = self._make_layer(16, stride=2, num_blocks=2)
        self.layer3 = self._make_layer(32, stride=2, num_blocks=2)
        self.layer4 = self._make_layer(64, stride=2, num_blocks=2)

    def _make_layer(self, out_channels, stride, num_blocks):
        layers = []
        for _ in range(num_blocks):
            layers.append(BasicBlock(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
            stride = 1
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = out.view(out.size(0), -1)
        return out


class DeepSetsResMini(nn.Module):
    """
    DeepSets for multi-view brain age estimation.

    phi: shared ResMini encoder (64-dim embedding per slice)
    Aggregation: sum pooling (permutation-invariant)
    rho: MLP classifier (64 -> 32 -> 3)
    """

    def __init__(self, num_classes=3):
        super().__init__()
        self.encoder = ResMiniEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        batch_size, num_views, C, H, W = x.shape
        x = x.view(batch_size * num_views, C, H, W)
        embeddings = self.encoder(x)
        embeddings = embeddings.view(batch_size, num_views, -1)
        aggregated = embeddings.sum(dim=1)
        out = self.classifier(aggregated)
        return out

# ===========================================================================
# DATA LOADING
# ===========================================================================

def find_nifti_files(data_root):
    """Find T1-weighted NIfTI files. Handles multiple directory structures."""
    patterns = [
        os.path.join(data_root, "sub-pixar*", "anat", "sub-pixar*_T1w.nii.gz"),
        os.path.join(data_root, "data_gz", "sub-pixar*_T1w.nii.gz"),
        os.path.join(data_root, "sub-pixar*_T1w.nii.gz"),
    ]
    for pattern in patterns:
        files = sorted(glob.glob(pattern))
        if files:
            return files
    return []


def load_labels(data_root):
    """Load participant labels from TSV."""
    for path in [
        os.path.join(data_root, "participants.tsv"),
        os.path.join(os.path.dirname(data_root), "participants.tsv"),
    ]:
        if os.path.exists(path):
            df = pd.read_csv(path, sep="\t")
            return df["AgeGroup"].tolist(), df["Age"].tolist(), df["participant_id"].tolist()
    raise FileNotFoundError("Cannot find participants.tsv")


def slice_to_base64_png(slice_2d):
    """Convert a 2D numpy slice to base64 PNG for the demo."""
    s = slice_2d.astype(np.float32)
    if s.max() > s.min():
        s = (s - s.min()) / (s.max() - s.min()) * 255
    s = s.astype(np.uint8)
    img = Image.fromarray(s, mode="L")
    img = img.resize((176, 176))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# ===========================================================================
# TRAINING
# ===========================================================================

def main():
    print("=" * 60)
    print("Brain Age Estimation - ResMini + DeepSets")
    print("Multi-view: Axial + Coronal + Sagittal")
    print("=" * 60)

    nifti_files = find_nifti_files(DATA_ROOT)
    if not nifti_files:
        print("")
        print("ERROR: No .nii.gz files found in " + DATA_ROOT)
        print("Check that your data folder contains the NIfTI files.")
        return

    age_groups, ages, pids = load_labels(DATA_ROOT)

    # Filter labels to match available files
    file_subject_ids = set()
    for f in nifti_files:
        sid = os.path.basename(f).replace("_T1w.nii.gz", "")
        file_subject_ids.add(sid)

    filtered_age_groups = []
    for i, pid in enumerate(pids):
        if pid in file_subject_ids:
            filtered_age_groups.append(age_groups[i])
    age_groups = filtered_age_groups

    print("")
    print("Found " + str(len(nifti_files)) + " MRI scans")
    print("Labels: " + str(len(age_groups)) + " entries (filtered to match)")

    assert len(nifti_files) == len(age_groups), (
        "Mismatch: " + str(len(nifti_files)) + " files vs " + str(len(age_groups)) + " labels"
    )

    print("")
    print("Pre-loading all MRI volumes into memory (one-time cost)...")
    dataset = MultiViewBrainDataset(nifti_files, age_groups, label_to_index)

    # 70/15/15 split for more stable validation
    total = len(dataset)
    train_size = int(0.7 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size
    train_set, val_set, test_set = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_set, batch_size=24, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=24, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=24, shuffle=False)

    print("")
    print("Train: " + str(len(train_set)) + ", Val: " + str(len(val_set)) + ", Test: " + str(len(test_set)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device: " + str(device))

    model = DeepSetsResMini(num_classes=3).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print("Model parameters: " + str(total_params))

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=15, factor=0.5)
    num_epochs = 200
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = 0

    print("")
    print("Training for " + str(num_epochs) + " epochs...")
    print("")

    for epoch in range(num_epochs):
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        for views, labels in train_loader:
            views, labels = views.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(views)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
            _, pred = outputs.max(1)
            t_total += labels.size(0)
            t_correct += pred.eq(labels).sum().item()

        t_acc = 100 * t_correct / t_total
        train_losses.append(t_loss / len(train_loader))
        train_accs.append(t_acc)

        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        with torch.no_grad():
            for views, labels in val_loader:
                views, labels = views.to(device), labels.to(device)
                outputs = model(views)
                loss = criterion(outputs, labels)
                v_loss += loss.item()
                _, pred = outputs.max(1)
                v_total += labels.size(0)
                v_correct += pred.eq(labels).sum().item()

        v_acc = 100 * v_correct / v_total
        val_losses.append(v_loss / len(val_loader))
        val_accs.append(v_acc)

        scheduler.step(val_losses[-1])

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "deepsets_resmini_best.pth"))

        pct = int((epoch + 1) / num_epochs * 100)
        bar = "#" * (pct // 2) + "-" * (50 - pct // 2)
        print(
            "\rEpoch " + str(epoch + 1).rjust(3) + "/" + str(num_epochs) +
            " [" + bar + "] " +
            "TrLoss:" + str(round(train_losses[-1], 3)).ljust(6) +
            " TrAcc:" + str(round(t_acc, 1)).rjust(5) + "%" +
            " VlAcc:" + str(round(v_acc, 1)).rjust(5) + "%",
            end="", flush=True
        )

    print("")
    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "deepsets_resmini_final.pth"))
    print("")
    print("Best validation accuracy: " + str(round(best_val_acc, 1)) + "%")

    # --- Test ---
    print("")
    print("Evaluating on test set...")
    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "deepsets_resmini_best.pth"), weights_only=True))
    model.eval()

    test_correct, test_total = 0, 0
    class_correct = {0: 0, 1: 0, 2: 0}
    class_total = {0: 0, 1: 0, 2: 0}

    with torch.no_grad():
        for views, labels in test_loader:
            views, labels = views.to(device), labels.to(device)
            outputs = model(views)
            _, pred = outputs.max(1)
            test_total += labels.size(0)
            test_correct += pred.eq(labels).sum().item()
            for i in range(labels.size(0)):
                l = labels[i].item()
                class_total[l] += 1
                if pred[i] == l:
                    class_correct[l] += 1

    test_acc = 100 * test_correct / test_total
    print("")
    print("Test Accuracy: " + str(round(test_acc, 1)) + "%")
    for c in range(3):
        if class_total[c] > 0:
            ca = 100 * class_correct[c] / class_total[c]
            print("  " + index_to_label[c] + ": " + str(round(ca, 1)) + "% (" + str(class_correct[c]) + "/" + str(class_total[c]) + ")")

    # --- Save sample slices for demo ---
    print("")
    print("Saving sample slices for demo...")
    samples = []
    sample_indices = list(range(min(20, len(dataset))))

    for idx in sample_indices:
        file_path = dataset.file_paths[idx]
        volume = nib.load(file_path).get_fdata()
        age_group = dataset.age_groups[idx]

        axial = volume[:, :, volume.shape[2] // 2].astype(np.float32)
        coronal = volume[:, volume.shape[1] // 2, :].astype(np.float32)
        sagittal = volume[volume.shape[0] // 2, :, :].astype(np.float32)

        views_tensor, label = dataset[idx]
        views_tensor = views_tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(views_tensor)
            prob = F.softmax(output, dim=1)[0].cpu().tolist()
            pred_class = output.argmax(dim=1).item()

        subject_id = os.path.basename(file_path).replace("_T1w.nii.gz", "")

        samples.append({
            "subject_id": subject_id,
            "true_age_group": index_to_label[label],
            "predicted_age_group": index_to_label[pred_class],
            "confidence": prob,
            "confidence_labels": [index_to_label[0], index_to_label[1], index_to_label[2]],
            "correct": pred_class == label,
            "slices": {
                "axial": slice_to_base64_png(axial),
                "coronal": slice_to_base64_png(coronal),
                "sagittal": slice_to_base64_png(sagittal),
            }
        })

    with open(os.path.join(OUTPUT_DIR, "demo_samples.json"), "w") as f:
        json.dump(samples, f)
    print("Saved " + str(len(samples)) + " demo samples")

    # --- Save metrics ---
    metrics = {
        "architecture": "DeepSets + ResMini",
        "description": "Multi-view brain age estimation using three orthogonal MRI slices",
        "views": ["axial", "coronal", "sagittal"],
        "aggregation": "sum pooling (permutation-invariant)",
        "encoder": "ResMini (10-layer ResNet, shared weights across views)",
        "classifier": "MLP (64 -> 32 -> 3)",
        "num_parameters": total_params,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "test_accuracy": test_acc,
        "best_val_accuracy": best_val_acc,
        "class_accuracy": {
            index_to_label[c]: round(100 * class_correct[c] / class_total[c], 1)
            for c in range(3) if class_total[c] > 0
        },
        "class_counts": {index_to_label[c]: class_total[c] for c in range(3)},
        "num_epochs": num_epochs,
        "dataset_size": len(dataset),
        "learning_rate": 0.0001,
        "batch_size": 24,
        "optimizer": "Adam",
        "scheduler": "ReduceLROnPlateau (patience=15, factor=0.5)",
        "weight_decay": 1e-4,
        "split": "70/15/15",
    }
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("")
    print("=" * 60)
    print("All outputs saved to: " + OUTPUT_DIR)
    print("  deepsets_resmini_best.pth  <- upload this to Claude")
    print("  deepsets_resmini_final.pth")
    print("  metrics.json               <- upload this too")
    print("  demo_samples.json          <- and this")
    print("=" * 60)


if __name__ == "__main__":
    main()
