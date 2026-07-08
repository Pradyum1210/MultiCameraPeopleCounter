import cv2
import numpy as np
import torch
import torchreid


class PersonReID:
    def __init__(self):
        """
        Load TorchReID model.
        """

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"[INFO] ReID Device : {self.device}")

        self.model = torchreid.models.build_model(
            name="osnet_x1_0",
            num_classes=1000,
            pretrained=True
        )

        self.model.to(self.device)
        self.model.eval()

    def preprocess(self, image):
        """
        Resize and normalize image.
        """

        image = cv2.resize(image, (128, 256))

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = image.astype(np.float32) / 255.0

        image = image.transpose((2, 0, 1))

        image = torch.tensor(image).float()

        image = image.unsqueeze(0)

        return image.to(self.device)

    @torch.no_grad()
    def extract_feature(self, crop):
        """
        Extract embedding vector.
        """

        if crop.size == 0:
            return None

        image = self.preprocess(crop)

        feature = self.model(image)

        feature = feature.cpu().numpy()

        feature = feature.flatten()

        return feature