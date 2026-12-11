from torchvision.models import resnet18, efficientnet_b0, vit_b_16

for factory in (resnet18, efficientnet_b0, vit_b_16):
    model = factory(weights=None)
    print(factory.__name__, sum(p.numel() for p in model.parameters()))
    del model

