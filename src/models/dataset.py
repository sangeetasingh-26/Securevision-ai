import os
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


class DocumentDataset(Dataset):

    def __init__(self, root_dir):

        self.root_dir = root_dir

        self.classes = ["genuine", "fake"]

        self.images = []

        self.labels = []

        # Genuine Images
        genuine_path = os.path.join(root_dir, "genuine")

        for file in os.listdir(genuine_path):

            if file.lower().endswith((".png", ".jpg", ".jpeg")):

                self.images.append(
                    os.path.join(genuine_path, file)
                )

                self.labels.append(0)

        # Fake Images
        fake_path = os.path.join(root_dir, "fake")

        for file in os.listdir(fake_path):

            if file.lower().endswith((".png", ".jpg", ".jpeg")):

                self.images.append(
                    os.path.join(fake_path, file)
                )

                self.labels.append(1)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = Image.open(self.images[index]).convert("RGB")

        image = self.transform(image)

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return image, label