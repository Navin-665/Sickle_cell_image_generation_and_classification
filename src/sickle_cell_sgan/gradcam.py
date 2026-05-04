"""Grad-CAM implementation for ResNet18 interpretability in diagnosis."""
import torch
import torch.nn.functional as F
import numpy as np
import cv2


class GradCAM:
    """Gradient-weighted Class Activation Mapping for ResNet18."""
    def __init__(self, model, target_layer='layer4'):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_module = dict(model.named_modules())[target_layer]
        self.forward_hook = self.target_module.register_forward_hook(self.save_activation)
        self.backward_hook = self.target_module.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_image, target_class=None):
        """
        Args:
            input_image: Tensor (1, C, H, W) on device
            target_class: int or None (uses predicted class)
        Returns:
            heatmap: numpy array (H, W) in [0,1]
            cam: numpy array (H, W, 3) overlay
        """
        self.model.eval()
        input_image.requires_grad = True

        output = self.model(input_image)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, target_class]
        score.backward()

        # Pool gradients
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])

        # Weight activations
        activations = self.activations[0]
        for i in range(activations.shape[0]):
            activations[i, :, :] *= pooled_gradients[i]

        heatmap = torch.mean(activations, dim=0).cpu().numpy()
        heatmap = np.maximum(heatmap, 0)
        heatmap = heatmap / (heatmap.max() + 1e-8)

        # Resize to input size
        h, w = input_image.shape[2], input_image.shape[3]
        heatmap = cv2.resize(heatmap, (w, h))

        # Create colored heatmap
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        # Overlay
        img = input_image[0].detach().cpu().permute(1, 2, 0).numpy()
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img = np.uint8(255 * img)

        cam = heatmap_color * 0.4 + img * 0.6
        cam = np.uint8(np.clip(cam, 0, 255))

        return heatmap, cam, target_class

    def remove_hooks(self):
        self.forward_hook.remove()
        self.backward_hook.remove()
