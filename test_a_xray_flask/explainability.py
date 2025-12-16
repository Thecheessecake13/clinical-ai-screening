import torch
import numpy as np
from captum.attr import IntegratedGradients


def generate_heatmap(model, img_tensor, class_idx):
    """
    img_tensor: (1, 1, H, W)
    returns: heatmap (H, W) normalized [0,1]
    """

    model.eval()

    ig = IntegratedGradients(model)

    # Captum attribution
    attributions = ig.attribute(
        img_tensor,
        target=class_idx,
        n_steps=25
    )


    heatmap = attributions.squeeze().detach().cpu().numpy()

    # Normalize safely
    heatmap = np.abs(heatmap)
    heatmap = heatmap - heatmap.min()
    heatmap = heatmap / (heatmap.max() + 1e-8)

    return heatmap
