import yaml
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from src.dataset import DummyDataset
import segmentation_models_pytorch as smp

def main():
    # Загружаем конфиг
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    device = torch.device(config['train']['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Датасеты-заглушки
    train_dataset = DummyDataset(length=100, image_size=config['data']['image_size'])
    val_dataset = DummyDataset(length=20, image_size=config['data']['image_size'])

    train_loader = DataLoader(train_dataset, batch_size=config['train']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['val']['batch_size'], shuffle=False)

    # Модель U-Net (без предобученных весов, т.к. данные случайные)
    model = smp.Unet(
        encoder_name=config['model']['encoder_name'],
        encoder_weights=None,
        in_channels=3,
        classes=config['model']['classes'],
    ).to(device)

    # Комбинированная функция потерь
    def combined_loss(pred, target):
        dice = smp.losses.DiceLoss('binary')
        bce = torch.nn.BCEWithLogitsLoss()
        return dice(pred, target) + bce(pred, target)

    loss_fn = combined_loss
    optimizer = optim.Adam(model.parameters(), lr=config['train']['learning_rate'])

    # Цикл обучения
    for epoch in range(config['train']['epochs']):
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Валидация (считаем IoU вручную)
        model.eval()
        val_iou = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                preds = (torch.sigmoid(outputs) > 0.5).float()
                intersection = (preds * masks).sum()
                union = (preds + masks).clamp(0, 1).sum()
                iou = (intersection + 1e-7) / (union + 1e-7)
                val_iou += iou.item()
        val_iou /= len(val_loader)

        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, val_iou={val_iou:.4f}")

if __name__ == "__main__":
    main()