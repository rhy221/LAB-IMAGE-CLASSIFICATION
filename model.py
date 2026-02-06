"""
Model module for Cats vs Dogs Image Classification
Contains Neural Network architecture with configurable regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralNetwork(nn.Module):
    """
    Configurable Neural Network for image classification.

    Architecture:
    - Convolutional layers with BatchNorm and MaxPool
    - Fully connected layers with optional Dropout
    """

    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.0, img_size: int = 128):
        """
        Args:
            num_classes: Number of output classes
            dropout_rate: Dropout probability (0.0 = no dropout)
            img_size: Input image size (assumes square images)
        """
        super(NeuralNetwork, self).__init__()

        self.dropout_rate = dropout_rate

        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)

        # Calculate flattened size after conv layers
        # After 4 pooling layers: img_size / 16
        flatten_size = (img_size // 16) ** 2 * 256

        # Fully connected layers
        self.fc1 = nn.Linear(flatten_size, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)

        # Dropout layers
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        # Conv block 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # Conv block 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # Conv block 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # Conv block 4
        x = self.pool(F.relu(self.bn4(self.conv4(x))))

        # Flatten
        x = x.view(x.size(0), -1)

        # FC layers with dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        x = F.relu(self.fc2(x))
        x = self.dropout(x)

        x = self.fc3(x)

        return x


class SimpleCNN(nn.Module):
    """
    Simpler CNN architecture for faster training/testing.
    """

    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.0, img_size: int = 128):
        super(SimpleCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # Calculate flattened size: img_size / 8 after 3 pooling layers
        flatten_size = (img_size // 8) ** 2 * 128

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(flatten_size, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def build_model(config: dict) -> nn.Module:
    """
    Build a model based on configuration.

    Args:
        config: Dictionary containing model configuration
            - model_type: "neural_network" or "simple_cnn"
            - num_classes: Number of output classes (default: 2)
            - dropout_rate: Dropout probability (default: 0.0)
            - img_size: Input image size (default: 128)

    Returns:
        Initialized PyTorch model
    """
    model_type = config.get("model_type", "neural_network")
    num_classes = config.get("num_classes", 2)
    dropout_rate = config.get("dropout_rate", 0.0)
    img_size = config.get("img_size", 128)

    if model_type == "simple_cnn":
        model = SimpleCNN(
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            img_size=img_size
        )
    else:
        model = NeuralNetwork(
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            img_size=img_size
        )

    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {model_type}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    return model


def get_loss_fn(config: dict) -> nn.Module:
    """
    Get loss function based on configuration.

    Args:
        config: Dictionary containing loss configuration
            - loss_type: "cross_entropy" or "cross_entropy_smoothing"
            - label_smoothing: Smoothing factor for label smoothing (default: 0.0)

    Returns:
        PyTorch loss function
    """
    loss_type = config.get("loss_type", "cross_entropy")
    label_smoothing = config.get("label_smoothing", 0.0)

    if loss_type == "cross_entropy_smoothing" or label_smoothing > 0:
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    else:
        return nn.CrossEntropyLoss()


def get_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """
    Get optimizer based on configuration.

    Args:
        model: PyTorch model
        config: Dictionary containing optimizer configuration
            - optimizer_type: "adam" or "sgd"
            - learning_rate: Learning rate (default: 1e-3)
            - weight_decay: L2 regularization factor (default: 0.0)
            - momentum: Momentum for SGD (default: 0.9)

    Returns:
        PyTorch optimizer
    """
    optimizer_type = config.get("optimizer_type", "adam")
    learning_rate = config.get("learning_rate", 1e-3)
    weight_decay = config.get("weight_decay", 0.0)
    momentum = config.get("momentum", 0.9)

    if optimizer_type.lower() == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay
        )
    else:  # adam
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

    print(f"Optimizer: {optimizer_type}, LR: {learning_rate}, Weight Decay: {weight_decay}")

    return optimizer


if __name__ == "__main__":
    # Test the model module
    config = {
        "model_type": "neural_network",
        "num_classes": 2,
        "dropout_rate": 0.5,
        "img_size": 128,
        "optimizer_type": "adam",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "label_smoothing": 0.1
    }

    # Build model
    model = build_model(config)
    print(model)

    # Test forward pass
    x = torch.randn(4, 3, 128, 128)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # Get loss and optimizer
    loss_fn = get_loss_fn(config)
    optimizer = get_optimizer(model, config)
    print(f"Loss function: {loss_fn}")
    print(f"Optimizer: {optimizer}")
