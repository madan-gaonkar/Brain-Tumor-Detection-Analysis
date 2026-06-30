import torch
import torch.nn as nn
from torchvision import models

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Class Names
classes = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


def load_model():

    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)

    num_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 4)
    )

    model.load_state_dict(
        torch.load(
            "models/resnet50_brain_tumor.pth",
            map_location=device
        )
    )

    model.to(device)
    model.eval()

    return model