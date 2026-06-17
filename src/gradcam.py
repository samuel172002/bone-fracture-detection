from __future__ import annotations

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


def generate_gradcam(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    orig_img_np: np.ndarray,
    threshold: float = 0.5,
) -> tuple[np.ndarray, float, str]:
    """Return (heatmap_overlay_uint8, pred_prob, pred_label).

    Args:
        model:        EfficientNet-B3 in eval mode, on any device.
        image_tensor: Shape (1, 3, H, W), normalised — the model input.
        orig_img_np:  Shape (H, W, 3), float32 in [0, 1] — used for overlay.
        threshold:    Decision boundary for the Fractured label.
    """
    model.eval()
    target_layer = [model.features[-1]]

    with GradCAM(model=model, target_layers=target_layer) as cam:
        grayscale_cam = cam(input_tensor=image_tensor, targets=None)  # shape (1, H, W)

    grayscale_cam = grayscale_cam[0]  # (H, W)

    # Resize orig_img_np to match grayscale_cam if needed
    if orig_img_np.shape[:2] != grayscale_cam.shape:
        from PIL import Image as _Image
        h, w = grayscale_cam.shape
        orig_img_np = np.array(
            _Image.fromarray((orig_img_np * 255).astype(np.uint8)).resize((w, h))
        ) / 255.0

    overlay = show_cam_on_image(orig_img_np.astype(np.float32), grayscale_cam, use_rgb=True)

    with torch.no_grad():
        logit = model(image_tensor)
    prob  = torch.sigmoid(logit).item()
    label = "Fractured" if prob >= threshold else "Non-Fractured"

    return overlay, prob, label
