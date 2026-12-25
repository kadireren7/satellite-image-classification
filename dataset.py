from torch.utils.data import DataLoader
from torchvision import datasets, transforms


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

train_data = datasets.ImageFolder("data/Dataset/train", transform=transform)
val_data = datasets.ImageFolder("data/Dataset/val", transform=transform)
test_data = datasets.ImageFolder("data/Dataset/test", transform=transform)

train_loader = DataLoader(
    train_data,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=32
)

test_loader = DataLoader(
    test_data,
    batch_size=32
)
