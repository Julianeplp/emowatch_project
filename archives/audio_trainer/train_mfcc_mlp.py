import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
from tqdm import tqdm

# CONFIGURATION
CACHE_X = "features_x_mfcc_aug.npy"
CACHE_Y = "labels_y_mfcc_aug.npy"

BATCH_SIZE = 128
EPOCHS = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# optimizer / regularization
LR = 3e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0

MIXUP_ALPHA = 0.2
LABEL_SMOOTHING = 0.05

EARLYSTOP_PATIENCE = 30  # stop if no improvement for 30 epochs

print(f"🚀 Running on {DEVICE}")

# Utility: MixUp
def mixup_data(x, y, alpha=MIXUP_ALPHA):
    if alpha <= 0:
        return x, y, None, None, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, index, lam

# Mixup loss helper
def mixup_loss(criterion, preds, y_a, y_b, lam):
    return lam * criterion(preds, y_a) + (1 - lam) * criterion(preds, y_b)

# Model (MLP)
class SELayer(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.se = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        # x shape: (batch, channels)
        w = self.se(x)
        return x * w

class ResidualBlock(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape (batch, dim)
        out = self.fc1(x)
        out = self.act(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.dropout(out)
        return self.norm(x + out)  # residual + layernorm

class EmotionMLP_Best(nn.Module):
    def __init__(self, input_dim, num_classes=7, dropout=0.3):
        super().__init__()
        # wider initial projection
        self.proj = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # series of residual blocks (keeps size 1024)
        self.res_blocks = nn.Sequential(
            ResidualBlock(1024, 2048, dropout=dropout),
            ResidualBlock(1024, 2048, dropout=dropout),
            ResidualBlock(1024, 2048, dropout=dropout)
        )

        # squeeze-and-excite on the 1024 features
        self.se = SELayer(1024, reduction=16)

        # progressive reduction to final classes (with a stronger dropout before output)
        self.head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.35),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.40),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.proj(x)
        x = self.res_blocks(x)
        x = self.se(x)
        x = self.head(x)
        return x

# Load cached features
if os.path.exists(CACHE_X) and os.path.exists(CACHE_Y):
    X = np.load(CACHE_X)
    y = np.load(CACHE_Y)
else:
    raise RuntimeError("Cached feature files not found. Run your extraction once and place the .npy files here.")

#print(f"Dataset Shape: {X.shape}")
INPUT_DIM = X.shape[1]
#print(f"Features per sample: {INPUT_DIM}")

# Train/test split + scaling
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)

mean = X_train.mean(axis=0)
std = X_train.std(axis=0) + 1e-7
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std
np.save("scaler_mean.npy", mean)
np.save("scaler_std.npy", std)

# DataLoader
train_ds = TensorDataset(torch.tensor(X_train).float(), torch.tensor(y_train).long())
test_ds = TensorDataset(torch.tensor(X_test).float(), torch.tensor(y_test).long())
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# class weights
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

# Model, loss, optimizer, scheduler
model = EmotionMLP_Best(input_dim=INPUT_DIM, num_classes=7, dropout=0.3).to(DEVICE)

# Label smoothing + class weights combined
criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=LABEL_SMOOTHING)

optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

# Cosine annealing with T_max = epochs (we'll also do a simple warmup)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# simple linear warmup helper
def warmup_lr(epoch, warmup_epochs=5):
    if epoch < warmup_epochs:
        factor = float(epoch + 1) / float(warmup_epochs)
        for g in optimizer.param_groups:
            g['lr'] = LR * factor

# Training
best_val = 0.0
best_epoch = 0
no_improve = 0

print("Training...")

for epoch in range(EPOCHS):
    model.train()
    warmup_lr(epoch, warmup_epochs=5)

    running_loss = 0.0
    train_correct = 0
    train_total = 0

    for Xb, yb in train_loader:
        Xb = Xb.to(DEVICE)
        yb = yb.to(DEVICE)

        # MixUp
        if MIXUP_ALPHA > 0:
            Xb, y_a, y_b, _, lam = mixup_data(Xb, yb, alpha=MIXUP_ALPHA)
            y_a = y_a.to(DEVICE)
            y_b = y_b.to(DEVICE)
        else:
            lam = 1.0

        optimizer.zero_grad()
        outputs = model(Xb)

        if MIXUP_ALPHA > 0:
            loss = mixup_loss(criterion, outputs, y_a, y_b, lam)
        else:
            loss = criterion(outputs, yb)

        loss.backward()
        # gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        running_loss += loss.item()
        # compute accuracy on non-mixed (approx): use argmax of outputs and compare to original yb
        _, preds = outputs.detach().max(1)
        train_total += yb.size(0)
        train_correct += (preds == yb).sum().item()

    avg_train_loss = running_loss / len(train_loader)
    train_acc = 100.0 * train_correct / train_total

    # validation
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for Xv, yv in test_loader:
            Xv = Xv.to(DEVICE)
            yv = yv.to(DEVICE)
            outputs = model(Xv)
            _, preds = outputs.max(1)
            val_total += yv.size(0)
            val_correct += (preds == yv).sum().item()
    val_acc = 100.0 * val_correct / val_total

    scheduler.step()

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    # checkpoint
    if val_acc > best_val + 1e-6:
        best_val = val_acc
        best_epoch = epoch + 1
        no_improve = 0
        torch.save(model.state_dict(), "best_mfcc_model_best.pth")
    else:
        no_improve += 1

    # no improvement -> early stop
    if no_improve >= EARLYSTOP_PATIENCE:
        print(f"Early stopping: no improvement for {EARLYSTOP_PATIENCE} epochs.")
        break

print(f"Best accuracy: {best_val:.2f}%  (epoch {best_epoch})")

# Results
model.load_state_dict(torch.load("best_mfcc_model_best.pth"))
model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for Xv, yv in test_loader:
        Xv = Xv.to(DEVICE)
        out = model(Xv)
        _, preds = out.max(1)
        y_true.extend(yv.numpy())
        y_pred.extend(preds.cpu().numpy())

target_names = ["Neutral", "Happy", "Sad", "Angry", "Fear", "Disgust", "Surprise"]
print(classification_report(y_true, y_pred, target_names=target_names, digits=3))
