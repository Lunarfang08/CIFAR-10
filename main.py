"""Train or evaluate a configured model: python main.py train|evaluate --model cnn|resnet18."""

import argparse
from models import CIFAR10CNN, build_resnet18
from src.dataset import CIFAR10_MEAN, CIFAR10_STD, IMAGENET_MEAN, IMAGENET_STD, build_loaders
from src.evaluate import evaluate
from src.train import fit
from src.utils import get_device, load_config, set_seed
from src.visualization import plot_history, show_samples


def create_model(config):
    model_cfg = config["model"]
    if model_cfg["name"] == "cnn":
        return CIFAR10CNN(dropout=model_cfg["dropout"])
    if model_cfg["name"] == "resnet18":
        return build_resnet18(pretrained=model_cfg["pretrained"],
                              freeze_backbone=model_cfg["freeze_backbone"])
    raise ValueError(f"Unsupported model: {model_cfg['name']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", choices=("cnn", "resnet18"))
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.model:
        config["model"]["name"] = args.model
    if args.command == "evaluate" and config["model"]["name"] == "resnet18":
        # A full checkpoint already contains weights; avoid an unnecessary network request.
        config["model"]["pretrained"] = False
    set_seed(config["seed"])
    device = get_device(config["device"])
    model = create_model(config)
    image_size = config["model"]["image_size"]
    mean, std = CIFAR10_MEAN, CIFAR10_STD
    if config["model"]["name"] == "resnet18":
        image_size = config["model"].get("resnet_image_size", 96)
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    train_loader, val_loader, test_loader = build_loaders(**config["data"], seed=config["seed"],
                                                          image_size=image_size, mean=mean, std=std)
    from pathlib import Path
    sample_path = Path(config["paths"]["results"]) / "cifar10_class_samples.png"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    show_samples(test_loader.dataset, sample_path, mean, std)
    if args.command == "train":
        _, checkpoint = fit(model, train_loader, val_loader, config, device)
        history_csv = f"{config['paths']['results']}/{config['model']['name']}_history.csv"
        curve_png = f"{config['paths']['results']}/{config['model']['name']}_history.png"
        plot_history(history_csv, curve_png)
        print(f"best validation checkpoint: {checkpoint}")
    else:
        checkpoint = args.checkpoint or f"{config['paths']['checkpoints']}/{config['model']['name']}_best.pt"
    evaluate(model, test_loader, checkpoint, config, device)


if __name__ == "__main__":
    main()
