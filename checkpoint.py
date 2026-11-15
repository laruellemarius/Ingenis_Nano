
import torch
from pathlib import Path


CHECKPOINT_DIRECTORY = Path(__file__).parent / "checkpoints"

CHECKPOINT_PATH = (
    CHECKPOINT_DIRECTORY / "ingenis_0.1_training_state.pth"
)

BEST_CHECKPOINT_PATH = (
    CHECKPOINT_DIRECTORY / "ingenis_0.1_best.pth"
)


def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_validation_loss,
    epochs_without_improvement
):
    CHECKPOINT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_validation_loss": best_validation_loss,
            "epochs_without_improvement": epochs_without_improvement
        },
        CHECKPOINT_PATH
    )


def load_checkpoint(model, optimizer):
    if not CHECKPOINT_PATH.exists():
        return 0, float("inf"), 0

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return (
        checkpoint["epoch"],
        checkpoint["best_validation_loss"],
        checkpoint["epochs_without_improvement"]
    )


def save_best_checkpoint(model, epoch, validation_loss):
    CHECKPOINT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "validation_loss": validation_loss,
            "model_state_dict": model.state_dict()
        },
        BEST_CHECKPOINT_PATH
    )
