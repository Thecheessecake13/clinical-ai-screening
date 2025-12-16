import torch
import torchxrayvision as xrv

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    """
    Load pretrained torchxrayvision model ONCE.
    """
    model = xrv.models.DenseNet(
        weights="densenet121-res224-all"
    )
    model = model.to(DEVICE)
    model.eval()

    pathologies = model.pathologies

    return model, pathologies
