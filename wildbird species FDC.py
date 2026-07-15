torch>=2.2.0
torchvision
torchaudio
numpy
pandas
matplotlib
librosa
opencv-python
scikit-learn
scipy
flask
tqdm
Pillow
Soundfile
utils/config.py
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 224

BATCH_SIZE = 32

EPOCHS = 50

LEARNING_RATE = 0.0001

NUM_CLASSES = 160

MODEL_NAME = "WildBirdNet"

SAMPLE_RATE = 32000

N_MELS = 128

HOP_LENGTH = 512

N_FFT = 2048

MODEL_SAVE_PATH = "weights/best_model.pth"
preprocessing/audio_processing.py
import librosa
import numpy as np

def load_audio(file_path, sample_rate=32000):

    signal, sr = librosa.load(
        file_path,
        sr=sample_rate,
        mono=True
    )

    return signal


def create_log_mel(signal,
                   sample_rate=32000,
                   n_fft=2048,
                   hop_length=512,
                   n_mels=128):

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    )

    log_mel = librosa.power_to_db(mel)

    return log_mel
import os
import cv2
import torch
import numpy as np

from torch.utils.data import Dataset

from preprocessing.audio_processing import *


class BirdDataset(Dataset):

    def __init__(self, root_dir):

        self.images = []
        self.labels = []

        classes = sorted(os.listdir(root_dir))

        for idx, cls in enumerate(classes):

            folder = os.path.join(root_dir, cls)

            for file in os.listdir(folder):

                self.images.append(os.path.join(folder, file))

                self.labels.append(idx)

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        audio = load_audio(self.images[index])

        mel = create_log_mel(audio)

        mel = cv2.resize(mel, (224,224))

        mel = np.stack([mel,mel,mel])

        mel = torch.tensor(
            mel,
            dtype=torch.float32
        )

        label = torch.tensor(
            self.labels[index]
        )

        return mel, label
import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyDynamicConv(nn.Module):
    """
    Simplified Frequency Dynamic Convolution.

    This is an original implementation inspired by the
    paper's description rather than the authors' unpublished code.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()

        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

        self.weight_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d((None, 1)),  # pool across time
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=self.padding,
            bias=False,
        )

    def forward(self, x):
        # Dynamic frequency attention
        attention = self.weight_generator(x)
        x = x * attention

        out = self.conv(x)

        return out
import torch
import torch.nn as nn


class HSwish(nn.Module):
    def forward(self, x):
        return x * torch.relu6(x + 3) / 6


class CoordinateAttention(nn.Module):

    def __init__(self, channels, reduction=32):
        super().__init__()

        hidden = max(8, channels // reduction)

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        self.conv1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.act = HSwish()

        self.conv_h = nn.Conv2d(hidden, channels, kernel_size=1)
        self.conv_w = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x):

        identity = x

        n, c, h, w = x.size()

        x_h = self.pool_h(x)

        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)

        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)

        x_w = x_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))

        out = identity * a_h * a_w

        return out
import torch
import torch.nn as nn


class FeatureFusion(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                channels * 2,
                channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(channels),

            nn.ReLU(inplace=True)

        )

    def forward(self, local_feature, global_feature):

        x = torch.cat(

            [local_feature, global_feature],

            dim=1

        )

        return self.conv(x)
import torch.nn as nn

from models.frequency_dynamic_conv import FrequencyDynamicConv
from models.coordinate_attention import CoordinateAttention


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            FrequencyDynamicConv(
                in_channels,
                out_channels
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            CoordinateAttention(out_channels),

            nn.MaxPool2d(2)

        )

    def forward(self, x):

        return self.block(x)


class Backbone(nn.Module):

    def __init__(self):

        super().__init__()

        self.layer1 = ConvBlock(3, 32)

        self.layer2 = ConvBlock(32, 64)

        self.layer3 = ConvBlock(64, 128)

        self.layer4 = ConvBlock(128, 256)

    def forward(self, x):

        f1 = self.layer1(x)

        f2 = self.layer2(f1)

        f3 = self.layer3(f2)

        f4 = self.layer4(f3)

        return f3, f4
import torch
import torch.nn as nn

from models.backbone import Backbone
from models.feature_fusion import FeatureFusion


class WildBirdNet(nn.Module):

    def __init__(self, num_classes=160):

        super().__init__()

        self.backbone = Backbone()

        self.reduce = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.fusion = FeatureFusion(128)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Linear(
            128,
            num_classes
        )

    def forward(self, x):

        local_feature, global_feature = self.backbone(x)

        global_feature = self.reduce(global_feature)

        fused = self.fusion(
            local_feature,
            global_feature
        )

        pooled = self.pool(fused)

        pooled = pooled.view(
            pooled.size(0),
            -1
        )

        output = self.fc(pooled)

        return output
import torch

from models.model import WildBirdNet

model = WildBirdNet(num_classes=160)

x = torch.randn(4, 3, 224, 224)

y = model(x)

print(y.shape)
import torch


def accuracy(outputs, labels):
    """
    Top-1 Accuracy
    """
    _, predicted = torch.max(outputs, 1)

    correct = (predicted == labels).sum().item()

    return 100 * correct / labels.size(0)


def top5_accuracy(outputs, labels):

    _, predicted = outputs.topk(5, dim=1)

    correct = predicted.eq(labels.view(-1, 1)).sum().item()

    return 100 * correct / labels.size(0)
import os

import torch
import torch.nn as nn

from torch.optim import Adam
from torch.utils.data import DataLoader

from utils.dataset import BirdDataset
from utils.metrics import accuracy

from models.model import WildBirdNet
from utils.config import *


train_dataset = BirdDataset("dataset/train")

val_dataset = BirdDataset("dataset/validation")


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

model = WildBirdNet(NUM_CLASSES).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_accuracy = 0

os.makedirs("weights", exist_ok=True)


for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    model.eval()

    total_accuracy = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            outputs = model(images)

            total_accuracy += accuracy(outputs, labels)

    val_accuracy = total_accuracy / len(val_loader)

    print(
        f"Epoch {epoch+1}/{EPOCHS}"
    )

    print(
        f"Loss : {running_loss:.4f}"
    )

    print(
        f"Validation Accuracy : {val_accuracy:.2f}%"
    )

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            MODEL_SAVE_PATH
        )

        print("Model Saved")
import torch

from torch.utils.data import DataLoader

from utils.dataset import BirdDataset
from utils.metrics import accuracy
from utils.metrics import top5_accuracy

from models.model import WildBirdNet

from utils.config import *


test_dataset = BirdDataset(
    "dataset/test"
)

loader = DataLoader(
    test_dataset,
    batch_size=32
)

model = WildBirdNet(NUM_CLASSES)

model.load_state_dict(
    torch.load(
        MODEL_SAVE_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)

model.eval()

top1 = 0

top5 = 0

with torch.no_grad():

    for images, labels in loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        outputs = model(images)

        top1 += accuracy(
            outputs,
            labels
        )

        top5 += top5_accuracy(
            outputs,
            labels
        )

print(
    "Top-1 Accuracy:",
    top1 / len(loader)
)

print(
    "Top-5 Accuracy:",
    top5 / len(loader)
)
import torch
import cv2
import numpy as np

from preprocessing.audio_processing import *

from models.model import WildBirdNet
from utils.config import *


model = WildBirdNet(NUM_CLASSES)

model.load_state_dict(
    torch.load(
        MODEL_SAVE_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)

model.eval()


audio = load_audio(
    "sample.wav"
)

mel = create_log_mel(audio)

mel = cv2.resize(
    mel,
    (224,224)
)

mel = np.stack(
    [mel,mel,mel]
)

mel = torch.tensor(
    mel,
    dtype=torch.float32
)

mel = mel.unsqueeze(0)

mel = mel.to(DEVICE)


with torch.no_grad():

    output = model(mel)

prediction = torch.argmax(
    output,
    dim=1
)

print(
    "Predicted Class:",
    prediction.item()
)
optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)
scheduler.step(val_accuracy)
if val_accuracy > best_accuracy:

    best_accuracy = val_accuracy

    torch.save(
        model.state_dict(),
        MODEL_SAVE_PATH
    )
import librosa
import numpy as np


def add_noise(signal, noise_factor=0.005):
    noise = np.random.randn(len(signal))
    return signal + noise_factor * noise


def pitch_shift(signal, sample_rate):
    return librosa.effects.pitch_shift(
        signal,
        sr=sample_rate,
        n_steps=2
    )


def time_stretch(signal):
    return librosa.effects.time_stretch(
        signal,
        rate=1.1
    )
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay


def plot_confusion_matrix(y_true,
                          y_pred,
                          class_names):

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot(
        xticks_rotation=90
    )

    plt.tight_layout()

    plt.show()
import matplotlib.pyplot as plt


def plot_history(train_loss,
                 val_accuracy):

    plt.figure(figsize=(8,5))

    plt.plot(train_loss)

    plt.title("Training Loss")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.show()


    plt.figure(figsize=(8,5))

    plt.plot(val_accuracy)

    plt.title("Validation Accuracy")

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.show()
from flask import Flask
from flask import render_template
from flask import request

import os

import cv2
import torch
import numpy as np

from preprocessing.audio_processing import *

from models.model import WildBirdNet

from utils.config import *


app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

model = WildBirdNet(NUM_CLASSES)

model.load_state_dict(
    torch.load(
        MODEL_SAVE_PATH,
        map_location=DEVICE
    )
)

model.eval()

model.to(DEVICE)


@app.route("/")

def home():

    return render_template("index.html")


@app.route("/predict", methods=["POST"])

def predict():

    file = request.files["audio"]

    path = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(path)

    signal = load_audio(path)

    mel = create_log_mel(signal)

    mel = cv2.resize(
        mel,
        (224,224)
    )

    mel = np.stack(
        [mel,mel,mel]
    )

    mel = torch.tensor(
        mel,
        dtype=torch.float32
    )

    mel = mel.unsqueeze(0)

    mel = mel.to(DEVICE)

    with torch.no_grad():

        output = model(mel)

    prediction = torch.argmax(
        output,
        dim=1
    ).item()

    return render_template(
        "result.html",
        prediction=prediction
    )


if __name__ == "__main__":

    app.run(debug=True)

