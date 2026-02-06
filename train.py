"""
Training module for Cats vs Dogs Image Classification
Contains training loop, evaluation, and experiment configurations
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from tqdm import tqdm

from dataset import set_seed, get_dataloaders
from model import build_model, get_loss_fn, get_optimizer


def train_one_epoch(model, train_loader, loss_fn, optimizer, device):
    """
    Train the model for one epoch.

    Args:
        model: PyTorch model
        train_loader: Training DataLoader
        loss_fn: Loss function
        optimizer: Optimizer
        device: Device to use (cuda/cpu)

    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(train_loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Statistics
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def evaluate(model, data_loader, loss_fn, device, return_predictions=False):
    """
    Evaluate the model on a dataset.

    Args:
        model: PyTorch model
        data_loader: DataLoader for evaluation
        loss_fn: Loss function
        device: Device to use (cuda/cpu)
        return_predictions: Whether to return predictions and labels

    Returns:
        Dictionary with loss, accuracy, and optionally predictions
    """
    model.eval()
    running_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Evaluating", leave=False):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    total = len(all_labels)
    epoch_loss = running_loss / total
    epoch_acc = accuracy_score(all_labels, all_predictions)

    result = {
        "loss": epoch_loss,
        "accuracy": epoch_acc
    }

    if return_predictions:
        result["predictions"] = all_predictions
        result["labels"] = all_labels

    return result


def compute_metrics(labels, predictions, class_names=None):
    """
    Compute detailed metrics for evaluation.

    Args:
        labels: True labels
        predictions: Predicted labels
        class_names: Names of classes

    Returns:
        Dictionary with all metrics
    """
    if class_names is None:
        class_names = ["Cat", "Dog"]

    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average='weighted')
    recall = recall_score(labels, predictions, average='weighted')
    f1 = f1_score(labels, predictions, average='weighted')
    conf_matrix = confusion_matrix(labels, predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": conf_matrix.tolist(),
        "classification_report": classification_report(
            labels, predictions, target_names=class_names
        )
    }


def train(model, train_loader, val_loader, loss_fn, optimizer, config, device):
    """
    Full training loop with early stopping and model checkpointing.

    Args:
        model: PyTorch model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        loss_fn: Loss function
        optimizer: Optimizer
        config: Training configuration dictionary
        device: Device to use (cuda/cpu)

    Returns:
        Dictionary with training history and best model path
    """
    num_epochs = config.get("num_epochs", 20)
    patience = config.get("patience", None)  # None = no early stopping
    use_early_stopping = config.get("early_stopping", True) and patience is not None
    save_dir = config.get("save_dir", "./checkpoints")
    experiment_name = config.get("experiment_name", "experiment")

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    best_model_path = None

    print(f"\n{'='*60}")
    print(f"Starting training: {experiment_name}")
    print(f"Early Stopping: {'Yes (patience=' + str(patience) + ')' if use_early_stopping else 'No'}")
    print(f"{'='*60}")

    for epoch in range(num_epochs):
        start_time = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, loss_fn, optimizer, device
        )

        # Validate
        val_result = evaluate(model, val_loader, loss_fn, device)
        val_loss = val_result["loss"]
        val_acc = val_result["accuracy"]

        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        epoch_time = time.time() - start_time

        print(f"Epoch [{epoch+1}/{num_epochs}] - {epoch_time:.1f}s - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Check for best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0

            # Save best model
            best_model_path = os.path.join(save_dir, f"{experiment_name}_best.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'config': config
            }, best_model_path)
            print(f"  -> New best model saved!")
        else:
            patience_counter += 1
            # Early stopping check (only if enabled)
            if use_early_stopping and patience_counter >= patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs!")
                break

    print(f"\nTraining completed! Total epochs: {len(history['train_loss'])}")
    print(f"Best Validation Loss: {best_val_loss:.4f}, Best Validation Acc: {best_val_acc:.4f}")

    return {
        "history": history,
        "best_model_path": best_model_path,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "total_epochs": len(history["train_loss"])
    }


def plot_training_history(history, save_path=None, experiment_name=""):
    """
    Plot training history (loss and accuracy curves).

    Args:
        history: Dictionary with training history
        save_path: Path to save the plot
        experiment_name: Name for the plot title
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    axes[0].plot(history["train_loss"], label="Train Loss", marker='o')
    axes[0].plot(history["val_loss"], label="Val Loss", marker='s')
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"Train vs Validation Loss - {experiment_name}")
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy plot
    axes[1].plot(history["train_acc"], label="Train Acc", marker='o')
    axes[1].plot(history["val_acc"], label="Val Acc", marker='s')
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"Train vs Validation Accuracy - {experiment_name}")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")

    plt.show()


def plot_confusion_matrix(conf_matrix, class_names=None, save_path=None, experiment_name=""):
    """
    Plot confusion matrix.

    Args:
        conf_matrix: Confusion matrix array
        class_names: Names of classes
        save_path: Path to save the plot
        experiment_name: Name for the plot title
    """
    if class_names is None:
        class_names = ["Cat", "Dog"]

    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(len(class_names)),
           yticks=np.arange(len(class_names)),
           xticklabels=class_names, yticklabels=class_names,
           title=f"Confusion Matrix - {experiment_name}",
           ylabel='True label',
           xlabel='Predicted label')

    # Rotate tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations
    thresh = np.array(conf_matrix).max() / 2.
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, format(conf_matrix[i][j], 'd'),
                   ha="center", va="center",
                   color="white" if conf_matrix[i][j] > thresh else "black")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")

    plt.show()


def run_experiment(config, data_dir="./data"):
    """
    Run a single experiment with given configuration.

    Args:
        config: Experiment configuration dictionary
        data_dir: Base data directory

    Returns:
        Dictionary with experiment results
    """
    experiment_name = config.get("experiment_name", "experiment")
    seed = config.get("seed", 42)

    print(f"\n{'#'*60}")
    print(f"# Experiment: {experiment_name}")
    print(f"{'#'*60}")
    print(f"Config: {json.dumps(config, indent=2)}")

    # Set seed for reproducibility
    set_seed(seed)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Get dataloaders
    augment_train = config.get("augment", False)
    img_size = config.get("img_size", 128)
    batch_size = config.get("batch_size", 32)

    loaders = get_dataloaders(
        data_dir,
        img_size=img_size,
        batch_size=batch_size,
        augment_train=augment_train
    )

    # Build model
    model = build_model(config)
    model = model.to(device)

    # Get loss function and optimizer
    loss_fn = get_loss_fn(config)
    optimizer = get_optimizer(model, config)

    # Train
    train_result = train(
        model, loaders["train"], loaders["val"],
        loss_fn, optimizer, config, device
    )

    # Load best model for evaluation
    if train_result["best_model_path"]:
        checkpoint = torch.load(train_result["best_model_path"], map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_result = evaluate(model, loaders["test"], loss_fn, device, return_predictions=True)
    metrics = compute_metrics(test_result["labels"], test_result["predictions"])

    print(f"\n{'='*40}")
    print(f"Test Results for {experiment_name}:")
    print(f"{'='*40}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    print(f"\nClassification Report:\n{metrics['classification_report']}")
    print(f"\nConfusion Matrix:\n{np.array(metrics['confusion_matrix'])}")

    # Plot and save results
    save_dir = config.get("save_dir", "./checkpoints")
    plot_training_history(
        train_result["history"],
        save_path=os.path.join(save_dir, f"{experiment_name}_history.png"),
        experiment_name=experiment_name
    )
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        save_path=os.path.join(save_dir, f"{experiment_name}_confusion.png"),
        experiment_name=experiment_name
    )

    return {
        "experiment_name": experiment_name,
        "config": config,
        "history": train_result["history"],
        "test_metrics": metrics,
        "best_val_loss": train_result["best_val_loss"],
        "best_val_acc": train_result["best_val_acc"],
        "total_epochs": train_result["total_epochs"]
    }


def generate_report_txt(all_results, save_path="./checkpoints/training_report.txt"):
    """
    Generate a detailed text report with all experiment results for filling report.md.

    Args:
        all_results: List of experiment result dictionaries
        save_path: Path to save the report
    """
    lines = []
    lines.append("=" * 80)
    lines.append("BÁO CÁO KẾT QUẢ TRAINING - CATS VS DOGS CLASSIFICATION")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("")

    # ===== SUMMARY TABLE =====
    lines.append("=" * 80)
    lines.append("BẢNG TỔNG HỢP KẾT QUẢ (Copy vào report.md)")
    lines.append("=" * 80)
    lines.append("")
    lines.append("| Experiment | Accuracy | Precision | Recall | F1-Score | Best Val Acc | Epochs |")
    lines.append("|------------|----------|-----------|--------|----------|--------------|--------|")

    for r in all_results:
        m = r["test_metrics"]
        lines.append(
            f"| {r['experiment_name']:<20} | {m['accuracy']*100:.2f}% | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | "
            f"{r['best_val_acc']*100:.2f}% | {r.get('total_epochs', 'N/A')} |"
        )

    lines.append("")
    lines.append("")

    # ===== DETAILED RESULTS FOR EACH EXPERIMENT =====
    for r in all_results:
        lines.append("=" * 80)
        lines.append(f"EXPERIMENT: {r['experiment_name']}")
        lines.append("=" * 80)
        lines.append("")

        # Config
        lines.append("--- Configuration ---")
        config = r["config"]
        lines.append(f"  Model Type:      {config.get('model_type', 'N/A')}")
        lines.append(f"  Optimizer:       {config.get('optimizer_type', 'N/A')}")
        lines.append(f"  Learning Rate:   {config.get('learning_rate', 'N/A')}")
        lines.append(f"  Weight Decay:    {config.get('weight_decay', 0)}")
        lines.append(f"  Dropout Rate:    {config.get('dropout_rate', 0)}")
        lines.append(f"  Augmentation:    {config.get('augment', False)}")
        lines.append(f"  Early Stopping:  {config.get('early_stopping', False)} (patience={config.get('patience', 'N/A')})")
        lines.append(f"  Max Epochs:      {config.get('num_epochs', 'N/A')}")
        lines.append(f"  Actual Epochs:   {r.get('total_epochs', 'N/A')}")
        lines.append("")

        # Test Metrics
        m = r["test_metrics"]
        lines.append("--- Test Metrics ---")
        lines.append(f"  Accuracy:   {m['accuracy']*100:.2f}% ({m['accuracy']:.4f})")
        lines.append(f"  Precision:  {m['precision']:.4f}")
        lines.append(f"  Recall:     {m['recall']:.4f}")
        lines.append(f"  F1-Score:   {m['f1_score']:.4f}")
        lines.append("")

        # Validation Metrics
        lines.append("--- Best Validation Metrics ---")
        lines.append(f"  Best Val Loss: {r['best_val_loss']:.4f}")
        lines.append(f"  Best Val Acc:  {r['best_val_acc']*100:.2f}% ({r['best_val_acc']:.4f})")
        lines.append("")

        # Confusion Matrix
        lines.append("--- Confusion Matrix ---")
        cm = np.array(m['confusion_matrix'])
        lines.append("              Predicted")
        lines.append("              Cat    Dog")
        lines.append(f"Actual Cat    {cm[0][0]:<6} {cm[0][1]:<6}")
        lines.append(f"       Dog    {cm[1][0]:<6} {cm[1][1]:<6}")
        lines.append("")

        # Training History (first and last few epochs)
        history = r["history"]
        lines.append("--- Training History ---")
        lines.append("Epoch | Train Loss | Train Acc | Val Loss | Val Acc")
        lines.append("-" * 55)

        n_epochs = len(history["train_loss"])
        # Show first 3 epochs
        for i in range(min(3, n_epochs)):
            lines.append(
                f"  {i+1:3d} | {history['train_loss'][i]:.4f}     | "
                f"{history['train_acc'][i]:.4f}    | {history['val_loss'][i]:.4f}   | "
                f"{history['val_acc'][i]:.4f}"
            )

        if n_epochs > 6:
            lines.append("  ... | ...        | ...       | ...      | ...")

        # Show last 3 epochs
        for i in range(max(3, n_epochs - 3), n_epochs):
            lines.append(
                f"  {i+1:3d} | {history['train_loss'][i]:.4f}     | "
                f"{history['train_acc'][i]:.4f}    | {history['val_loss'][i]:.4f}   | "
                f"{history['val_acc'][i]:.4f}"
            )

        lines.append("")

        # Overfit Analysis
        final_train_acc = history['train_acc'][-1]
        final_val_acc = history['val_acc'][-1]
        gap = final_train_acc - final_val_acc
        lines.append("--- Overfit/Underfit Analysis ---")
        lines.append(f"  Final Train Acc: {final_train_acc*100:.2f}%")
        lines.append(f"  Final Val Acc:   {final_val_acc*100:.2f}%")
        lines.append(f"  Gap:             {gap*100:.2f}%")

        if gap > 0.10:
            status = "OVERFIT (gap > 10%)"
        elif gap > 0.05:
            status = "SLIGHT OVERFIT (gap 5-10%)"
        elif final_val_acc < 0.60:
            status = "UNDERFIT (val_acc < 60%)"
        else:
            status = "GOOD FIT"
        lines.append(f"  Status:          {status}")
        lines.append("")
        lines.append("")

    # ===== COMPARISON ANALYSIS =====
    lines.append("=" * 80)
    lines.append("PHÂN TÍCH SO SÁNH")
    lines.append("=" * 80)
    lines.append("")

    # Find best experiment
    best_exp = max(all_results, key=lambda x: x["test_metrics"]["accuracy"])
    lines.append(f"Best Experiment: {best_exp['experiment_name']}")
    lines.append(f"Best Accuracy:   {best_exp['test_metrics']['accuracy']*100:.2f}%")
    lines.append("")

    # Overfit comparison table
    lines.append("--- Overfit Comparison Table (Copy vào report.md) ---")
    lines.append("| Experiment | Train Acc | Val Acc | Gap | Status |")
    lines.append("|------------|-----------|---------|-----|--------|")

    for r in all_results:
        h = r["history"]
        train_acc = h['train_acc'][-1]
        val_acc = h['val_acc'][-1]
        gap = train_acc - val_acc

        if gap > 0.10:
            status = "Overfit"
        elif gap > 0.05:
            status = "Slight Overfit"
        elif val_acc < 0.60:
            status = "Underfit"
        else:
            status = "Good"

        lines.append(
            f"| {r['experiment_name']:<20} | {train_acc*100:.2f}% | "
            f"{val_acc*100:.2f}% | {gap*100:.2f}% | {status} |"
        )

    lines.append("")
    lines.append("")
    lines.append("=" * 80)
    lines.append("END OF REPORT")
    lines.append("=" * 80)

    # Write to file
    report_text = "\n".join(lines)
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(f"\n{'*'*60}")
    print(f"Training report saved to: {save_path}")
    print(f"{'*'*60}")

    return report_text


# Experiment configurations
EXPERIMENTS = {
    "exp0_baseline": {
        "experiment_name": "Exp0_Baseline_Adam",
        "model_type": "neural_network",
        "optimizer_type": "adam",
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "dropout_rate": 0.0,
        "augment": False,
        "num_epochs": 20,
        "early_stopping": False,  # Baseline: NO early stopping, run full epochs
        "patience": None,
        "batch_size": 32,
        "img_size": 128,
        "seed": 42,
        "save_dir": "./checkpoints"
    },
    "exp0_baseline_sgd": {
        "experiment_name": "Exp0_Baseline_SGD",
        "model_type": "neural_network",
        "optimizer_type": "sgd",
        "learning_rate": 1e-2,
        "momentum": 0.9,
        "weight_decay": 0.0,
        "dropout_rate": 0.0,
        "augment": False,
        "num_epochs": 20,
        "early_stopping": False,  # Baseline: NO early stopping, run full epochs
        "patience": None,
        "batch_size": 32,
        "img_size": 128,
        "seed": 42,
        "save_dir": "./checkpoints"
    },
    "exp1_weight_decay_1e4": {
        "experiment_name": "Exp1_WeightDecay_1e-4",
        "model_type": "neural_network",
        "optimizer_type": "adam",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "dropout_rate": 0.0,
        "augment": False,
        "num_epochs": 30,
        "early_stopping": True,
        "patience": 5,
        "batch_size": 32,
        "img_size": 128,
        "seed": 42,
        "save_dir": "./checkpoints"
    },
    "exp1_weight_decay_1e3": {
        "experiment_name": "Exp1_WeightDecay_1e-3",
        "model_type": "neural_network",
        "optimizer_type": "adam",
        "learning_rate": 1e-3,
        "weight_decay": 1e-3,
        "dropout_rate": 0.0,
        "augment": False,
        "num_epochs": 30,
        "early_stopping": True,
        "patience": 5,
        "batch_size": 32,
        "img_size": 128,
        "seed": 42,
        "save_dir": "./checkpoints"
    },
    "exp2_dropout_03": {
        "experiment_name": "Exp2_Dropout_0.3",
        "model_type": "neural_network",
        "optimizer_type": "adam",
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "dropout_rate": 0.3,
        "augment": False,
        "num_epochs": 30,
        "early_stopping": True,
        "patience": 5,
        "batch_size": 32,
        "img_size": 128,
        "seed": 42,
        "save_dir": "./checkpoints"
    },
    "exp2_dropout_05": {
        "experiment_name": "Exp2_Dropout_0.5",
        "model_type": "neural_network",
        "optimizer_type": "adam",
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "dropout_rate": 0.5,
        "augment": False,
        "num_epochs": 30,
        "early_stopping": True,
        "patience": 5,
        "batch_size": 32,
        "img_size": 128,
        "seed": 42,
        "save_dir": "./checkpoints"
    },
    "exp3_augmentation": {
        "experiment_name": "Exp3_DataAugmentation",
        "model_type": "neural_network",
        "optimizer_type": "adam",
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "dropout_rate": 0.0,
        "augment": True,
        "num_epochs": 30,
        "early_stopping": True,
        "patience": 5,
        "batch_size": 32,
        "img_size": 128,
        "seed": 42,
        "save_dir": "./checkpoints"
    },
    "exp4_early_stopping": {
        "experiment_name": "Exp4_EarlyStopping",
        "model_type": "neural_network",
        "optimizer_type": "adam",
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "dropout_rate": 0.0,
        "augment": False,
        "num_epochs": 50,
        "early_stopping": True,
        "patience": 5,  # Demo early stopping effect
        "batch_size": 32,
        "img_size": 128,
        "seed": 42,
        "save_dir": "./checkpoints"
    },
    "exp5_combined_best": {
        "experiment_name": "Exp5_Combined_Best",
        "model_type": "neural_network",
        "optimizer_type": "adam",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "dropout_rate": 0.3,
        "augment": True,
        "num_epochs": 50,
        "early_stopping": True,
        "patience": 5,
        "batch_size": 32,
        "img_size": 128,
        "seed": 42,
        "save_dir": "./checkpoints"
    }
}


def run_all_experiments(data_dir="./data", experiments_to_run=None):
    """
    Run all or selected experiments and save results.

    Args:
        data_dir: Base data directory
        experiments_to_run: List of experiment names to run (None = run all)

    Returns:
        List of all experiment results
    """
    if experiments_to_run is None:
        experiments_to_run = list(EXPERIMENTS.keys())

    all_results = []

    for exp_name in experiments_to_run:
        if exp_name in EXPERIMENTS:
            config = EXPERIMENTS[exp_name].copy()
            result = run_experiment(config, data_dir)
            all_results.append(result)

            # Save individual result
            save_dir = config.get("save_dir", "./checkpoints")
            result_path = os.path.join(save_dir, f"{config['experiment_name']}_results.json")
            with open(result_path, 'w') as f:
                # Convert numpy arrays to lists for JSON serialization
                result_copy = result.copy()
                result_copy["test_metrics"] = {
                    k: v if not isinstance(v, np.ndarray) else v.tolist()
                    for k, v in result["test_metrics"].items()
                }
                json.dump(result_copy, f, indent=2, default=str)

    # Create summary table
    print("\n" + "="*80)
    print("SUMMARY OF ALL EXPERIMENTS")
    print("="*80)
    print(f"{'Experiment':<30} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    print("-"*80)

    for result in all_results:
        metrics = result["test_metrics"]
        print(f"{result['experiment_name']:<30} "
              f"{metrics['accuracy']:.4f}     "
              f"{metrics['precision']:.4f}     "
              f"{metrics['recall']:.4f}     "
              f"{metrics['f1_score']:.4f}")

    # Save summary JSON
    save_dir = config.get("save_dir", "./checkpoints") if all_results else "./checkpoints"
    summary_path = os.path.join(save_dir, "experiments_summary.json")
    summary = [{
        "experiment_name": r["experiment_name"],
        "accuracy": r["test_metrics"]["accuracy"],
        "precision": r["test_metrics"]["precision"],
        "recall": r["test_metrics"]["recall"],
        "f1_score": r["test_metrics"]["f1_score"],
        "best_val_loss": r["best_val_loss"],
        "best_val_acc": r["best_val_acc"],
        "total_epochs": r.get("total_epochs", "N/A")
    } for r in all_results]

    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary JSON saved to: {summary_path}")

    # Generate detailed TXT report for filling report.md
    report_path = os.path.join(save_dir, "training_report.txt")
    generate_report_txt(all_results, save_path=report_path)

    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Cats vs Dogs classifier")
    parser.add_argument("--data_dir", type=str, default="./data", help="Data directory")
    parser.add_argument("--experiment", type=str, default=None,
                        help="Specific experiment to run (e.g., exp0_baseline)")
    parser.add_argument("--all", action="store_true", help="Run all experiments")

    args = parser.parse_args()

    if args.all:
        # Run all experiments
        results = run_all_experiments(args.data_dir)
    elif args.experiment:
        # Run specific experiment
        if args.experiment in EXPERIMENTS:
            config = EXPERIMENTS[args.experiment].copy()
            result = run_experiment(config, args.data_dir)
            # Generate report for single experiment
            save_dir = config.get("save_dir", "./checkpoints")
            report_path = os.path.join(save_dir, f"{config['experiment_name']}_report.txt")
            generate_report_txt([result], save_path=report_path)
        else:
            print(f"Unknown experiment: {args.experiment}")
            print(f"Available experiments: {list(EXPERIMENTS.keys())}")
    else:
        # Run baseline by default
        print("Running baseline experiment (exp0_baseline)")
        print("Use --all to run all experiments or --experiment <name> for specific one")
        config = EXPERIMENTS["exp0_baseline"].copy()
        result = run_experiment(config, args.data_dir)
        # Generate report for baseline
        save_dir = config.get("save_dir", "./checkpoints")
        report_path = os.path.join(save_dir, f"{config['experiment_name']}_report.txt")
        generate_report_txt([result], save_path=report_path)
