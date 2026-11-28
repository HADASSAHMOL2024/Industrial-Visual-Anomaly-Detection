import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights


BASE_DIR = Path(__file__).resolve().parent
DEPLOYMENT_DIR = BASE_DIR / "deployment"


class AnomalyDetector:

    def __init__(self):

        self.device = torch.device("cpu")

        # Load deployment configuration
        with open(
            DEPLOYMENT_DIR / "config.json", "r"
        ) as f:
            self.config = json.load(f)

        self.threshold = float(
            self.config["threshold"]
        )

        self.image_size = self.config["image_size"]

        # Load normal reference memory bank
        self.memory_bank = torch.load(
            DEPLOYMENT_DIR / "memory_bank.pt",
            map_location=self.device,
            weights_only=True
        ).float()

        expected_shape = (
            self.config["memory_bank_samples"],
            self.config["feature_dimension"]
        )

        if tuple(self.memory_bank.shape) != expected_shape:
            raise ValueError("Invalid memory bank shape.")

        # Load pretrained ResNet18
        model = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        # Remove the final classification layer
        self.model = nn.Sequential(
            *list(model.children())[:-1]
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        # Freeze model parameters
        for param in self.model.parameters():
            param.requires_grad = False

        # Original Experiment 002 preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(
                (self.image_size, self.image_size)
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.config["normalization_mean"],
                std=self.config["normalization_std"]
            )
        ])

        print("AI inference engine initialized.")
        print("Device:", self.device)
        print("Memory bank:", self.memory_bank.shape)
        print("Threshold:", self.threshold)

    @torch.inference_mode()
    def predict(self, image):

        start_time = time.perf_counter()

        # Ensure RGB format
        image = image.convert("RGB")

        # Preprocess input image
        image_tensor = self.transform(image)
        image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        # Extract 512-dimensional features
        features = self.model(image_tensor)
        features = features.flatten(1)

        # Calculate Euclidean distance
        distances = torch.cdist(
            features,
            self.memory_bank
        )

        anomaly_score = float(
            distances.min().item()
        )

        # Generate prediction
        is_defective = anomaly_score > self.threshold

        prediction = (
            "DEFECTIVE" if is_defective else "NORMAL"
        )

        processing_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "prediction": prediction,
            "is_defective": is_defective,
            "anomaly_score": anomaly_score,
            "threshold": self.threshold,
            "processing_time_ms": processing_time,
            "feature_dimension": features.shape[1],
            "model": "ResNet18"
        }


if __name__ == "__main__":

    print("=" * 55)
    print("INDUSTRIAL AI INSPECTOR")
    print("=" * 55)

    detector = AnomalyDetector()

    print("\nAI engine loaded successfully!")
    print("Ready for image analysis.")