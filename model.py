from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from torchvision.transforms import Normalize, ToTensor

SIDE = 224
LIMIT_BYTES = 8 * 1024 * 1024
LIMIT_PIXELS = 24_000_000
normalize = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def prepare(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    # Keep the whole scene. The same geometry is used for training and CAM.
    preview = image.resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    return preview, normalize(ToTensor()(preview))


def decode(data):
    if not data or len(data) > LIMIT_BYTES:
        raise ValueError("Недопустимый размер файла")
    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
        if image.width * image.height > LIMIT_PIXELS or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Превышен размер кадра или файл содержит анимацию")
        image.verify()
    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
        return prepare(image)


def network(pretrained=False):
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    model.classifier = nn.Linear(1280, 1)
    return model.eval()


def classify(model, x):
    with torch.enable_grad():
        features = model.features(x.unsqueeze(0)).detach().requires_grad_()
        logit = model.classifier(model.avgpool(features).flatten(1)).squeeze()
        gradient, = torch.autograd.grad(logit, features)
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * features).sum(dim=1).clamp(min=0)[0].detach()
    cam = cam / cam.max().clamp(min=1e-12)
    return float(logit.detach().sigmoid()), cam.numpy()


def overlay(preview, cam):
    intensity = Image.fromarray(np.uint8(cam * 255)).resize(preview.size, Image.Resampling.BILINEAR)
    alpha = intensity.point(lambda v: round(v * 0.7))
    return Image.composite(Image.new("RGB", preview.size, "#ff6d00"), preview, alpha)

