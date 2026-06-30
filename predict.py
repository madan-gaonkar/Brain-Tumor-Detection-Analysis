import torch
from torchvision import transforms
from PIL import Image

from model import load_model, classes, device

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])


def predict(image):

    image = image.convert("RGB")

    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(tensor)

        probs = torch.softmax(outputs,1)

        confidence, prediction = torch.max(probs,1)

    return (
        classes[prediction.item()],
        confidence.item()*100,
        probs.squeeze().cpu().numpy()
    )