# -*- coding: utf-8 -*-
"""
Created on Sat Sep 13 14:36:03 2025

@author: ranad
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import time
import os

# -----------------------------
# 1. Device setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# 2. Data Simulation
# -----------------------------
np.random.seed(42)
torch.manual_seed(42)

n_samples = 10000

temperature = np.random.normal(loc=75, scale=5, size=n_samples)
spike_indices = np.random.choice(n_samples, size=int(0.01 * n_samples), replace=False)
temperature[spike_indices] += np.random.uniform(10, 25, size=spike_indices.shape)

pressure = np.random.normal(loc=40, scale=8, size=n_samples)
dip_indices = np.random.choice(n_samples, size=int(0.01 * n_samples), replace=False)
pressure[dip_indices] += np.random.uniform(-15, 15, size=dip_indices.shape)

vibration = np.random.normal(loc=0.5, scale=0.1, size=n_samples)
vibration[spike_indices] += np.random.uniform(0.3, 0.7, size=spike_indices.shape)

failure = (temperature > 90) | (pressure > 60) | (vibration > 1.0)
labels = failure.astype(int)

X = np.column_stack([temperature, pressure, vibration])
y = labels

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)

dataset = TensorDataset(X, y)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_ds, test_ds = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=128)

# -----------------------------
# 3. Model
# -----------------------------
class PdMRealistic(nn.Module):
    def __init__(self):
        super(PdMRealistic, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )
    def forward(self, x):
        return self.net(x)

# -----------------------------
# 4. Save / Load Config
# -----------------------------
save_path = "pdm_model.pth"
train_new_model = not os.path.exists(save_path)  # Train if model file does not exist

# -----------------------------
# 5. Training or Loading
# -----------------------------
if train_new_model:
    print("🔄 No saved model found, training a new one...")

    model = PdMRealistic().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    n_epochs = 150
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []

    print("🚀 Starting training...")
    start_time = time.time()

    for epoch in range(1, n_epochs + 1):
        # --- Training ---
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            preds = outputs.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

        avg_train_loss = running_loss / len(train_loader)
        train_acc = correct / total
        train_losses.append(avg_train_loss)
        train_accs.append(train_acc)

        # --- Validation ---
        model.eval()
        running_test_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                outputs = model(xb)
                loss = criterion(outputs, yb)
                running_test_loss += loss.item()

                preds = outputs.argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)

        avg_test_loss = running_test_loss / len(test_loader)
        test_acc = correct / total
        test_losses.append(avg_test_loss)
        test_accs.append(test_acc)

        print(f"Epoch {epoch}/{n_epochs} — "
              f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Test Loss: {avg_test_loss:.4f}, Test Acc: {test_acc:.4f}")

    end_time = time.time()
    training_time = end_time - start_time
    print(f"⏱️ Training completed in {training_time:.2f} seconds")

    # Save model
    torch.save(model.state_dict(), save_path)
    print(f"✅ Model saved to {save_path}")

    # Plot Loss & Accuracy Curves
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training vs Test Loss')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(train_accs, label='Train Accuracy')
    plt.plot(test_accs, label='Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training vs Test Accuracy')
    plt.legend()
    plt.show()

else:
    print(f"📂 Found saved model at {save_path}, loading instead of training...")
    model = PdMRealistic().to(device)
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()
    print("✅ Model loaded successfully!")

# -----------------------------
# 6. Evaluate Model
# -----------------------------
y_true, y_pred = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        preds = out.argmax(dim=1)
        y_true.extend(yb.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

acc = accuracy_score(y_true, y_pred)
print(f"📊 Final Test Accuracy: {acc:.4f}")

cm = confusion_matrix(y_true, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["No Fail soon", "Fail soon"]).plot()
plt.show()
