import torch
from torch.utils.data import Dataset

class DummyDataset(Dataset):
    def __init__(self, length=100, image_size=(256, 256)):
        self.length = length
        self.image_size = image_size

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Случайное RGB-изображение (3, H, W) и бинарная маска (1, H, W)
        image = torch.randn(3, *self.image_size)
        mask = torch.randint(0, 2, (1, *self.image_size)).float()
        return image, mask