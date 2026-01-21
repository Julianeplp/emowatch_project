# For archive purposes, this is the code I (Zide) used to train the wav2vec PyTorch audio emotion recognition model 


import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import librosa
import warnings
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from tqdm import tqdm
from audiomentations import Compose, AddGaussianNoise, PitchShift, TimeStretch

# CONFIGURATION

DEVICE = 'cpu'

RAVDESS_PATH = "../RAVDESS_AUDIO_DATASET/merged_audio_files/" # 
CREMA_PATH   = "../CREMA-D/AudioWAV/"

CACHE_X = "features_x.npy"
CACHE_Y = "labels_y.npy"

BATCH_SIZE = 32
EPOCHS = 120
LR = 0.001

# TUNED AUGMENTATION
augmenter = Compose([
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.010, p=0.5), 
    TimeStretch(min_rate=0.8, max_rate=1.25, p=0.5),
    PitchShift(min_semitones=-4, max_semitones=4, p=0.5),
])

# THE AI MODEL
class EmotionClassifier(nn.Module):
    def __init__(self, input_dim=1024, num_classes=7):
        super(EmotionClassifier, self).__init__()
        combined_dim = input_dim * 2 
        
        self.net = nn.Sequential(
            nn.Linear(combined_dim, 1024), 
            nn.BatchNorm1d(1024),          
            nn.LeakyReLU(0.1),             
            nn.Dropout(0.3),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.25),
            
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# FEATURE EXTRACTION (if not in cache)
MODEL_NAME = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"

try:
    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
    extractor = Wav2Vec2Model.from_pretrained(MODEL_NAME)
    
    if str(DEVICE) == 'cpu':
        extractor = torch.quantization.quantize_dynamic(
            extractor, {torch.nn.Linear}, dtype=torch.qint8
        )
    extractor.to(DEVICE)
    extractor.eval()
except Exception as e:
    print(f"Error: {e}")
    exit()

def extract_features_from_audio(y):
    try:
        inputs = processor(y, sampling_rate=16000, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            outputs = extractor(**inputs)
        
        hidden_states = outputs.last_hidden_state
        mean_pool = torch.mean(hidden_states, dim=1).squeeze()
        max_pool, _ = torch.max(hidden_states, dim=1)
        max_pool = max_pool.squeeze()
        
        return torch.cat((mean_pool, max_pool), dim=0).cpu().numpy()
    except:
        return None

# DATA LOADING (+ need to remap emotions for ravdess)

def get_label_ravdess(filename):
    # 01=Neutral, 02=Calm, 03=Happy, 04=Sad, 05=Angry, 06=Fear, 07=Disgust, 08=Surprise
    raw = int(filename.split("-")[2])
    if raw == 1 or raw == 2: return 0 # Neutral is neutral, calm is also neutral
    if raw == 3: return 1 # Happy
    if raw == 4: return 2 # Sad
    if raw == 5: return 3 # Angry
    if raw == 6: return 4 # Fear
    if raw == 7: return 5 # Disgust
    if raw == 8: return 6 # Surprise
    return -1

def get_label_crema(filename):
    code = filename.split("_")[2]
    mapping = {"NEU": 0, "HAP": 1, "SAD": 2, "ANG": 3, "FEA": 4, "DIS": 5}
    return mapping.get(code, -1)

if os.path.exists(CACHE_X) and os.path.exists(CACHE_Y):
    print(f"Loading data from the cache {CACHE_X}")
    X = np.load(CACHE_X)
    y = np.load(CACHE_Y)
else:
    print("No cache found")
    X_data, y_data = [], []
    files_to_process = []
    
    if os.path.exists(RAVDESS_PATH):
        for f in os.listdir(RAVDESS_PATH):
            if f.endswith(".wav"):
                lbl = get_label_ravdess(f)
                if lbl != -1: files_to_process.append((os.path.join(RAVDESS_PATH, f), lbl))

    if os.path.exists(CREMA_PATH):
        for f in os.listdir(CREMA_PATH):
            if f.endswith(".wav"):
                lbl = get_label_crema(f)
                if lbl != -1: files_to_process.append((os.path.join(CREMA_PATH, f), lbl))

    for file_path, label in tqdm(files_to_process, desc="Extracting"):
        try:
            y_audio, sr = librosa.load(file_path, sr=16000, duration=6)
            
            # Original
            feat = extract_features_from_audio(y_audio)
            if feat is not None:
                X_data.append(feat)
                y_data.append(label)
            
            # Data augmentation ^1
            y_aug1 = augmenter(samples=y_audio, sample_rate=16000)
            feat1 = extract_features_from_audio(y_aug1)
            if feat1 is not None:
                X_data.append(feat1)
                y_data.append(label)

            # Data augmentation ^2
            y_aug2 = augmenter(samples=y_audio, sample_rate=16000)
            feat2 = extract_features_from_audio(y_aug2)
            if feat2 is not None:
                X_data.append(feat2)
                y_data.append(label)
        except: pass

    X = np.array(X_data)
    y = np.array(y_data)
    print(f"Saving {len(X)} samples...")
    np.save(CACHE_X, X)
    np.save(CACHE_Y, y)

# TRAINING

print(f"Classes: {np.unique(y)}")
class_weights = compute_class_weight('balanced', classes=np.unique(y), y=y)
weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)

train_ds = TensorDataset(torch.tensor(X_train).float(), torch.tensor(y_train).long())
test_ds  = TensorDataset(torch.tensor(X_test).float(), torch.tensor(y_test).long())
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE)

model = EmotionClassifier(input_dim=1024, num_classes=7).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=6)

print("Training...")
best_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_acc = 100 * correct / total
    scheduler.step(val_acc)
    
    print(f"Epoch {epoch+1}/{EPOCHS} | Val Acc: {val_acc:.2f}%")
    
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "best_emotion_model.pth")

print(f"Best model's accuracy: {best_acc:.2f}%")

model.load_state_dict(torch.load("best_emotion_model.pth", weights_only=True))
model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(DEVICE)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

target_names = ["Neutral", "Happy", "Sad", "Angry", "Fear", "Disgust", "Surprise"]
print(classification_report(y_true, y_pred, target_names=target_names))
