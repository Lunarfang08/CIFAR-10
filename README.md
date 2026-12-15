# CIFAR-10 Image Classification: CNN vs ResNet18

A CPU-first, modular PyTorch project for learning and comparing an original CNN with ResNet18 on the ten CIFAR-10 image classes. It is designed for the Intel x86_64 Mac target; it does not require CUDA or Apple Silicon MPS.

The results below were produced by actual five-epoch CPU runs on this project. Selected result images are included in `assets/results/`; full run metrics and histories are in the generated `results/` directory.

## Project map

```text
models/       custom CNN and ResNet18 factory
src/          data, preprocessing, training, metrics, evaluation, plots, utilities
notebooks/    guided exploration and model experiments
data/         downloaded CIFAR-10 files (ignored by Git)
checkpoints/  best validation checkpoints (ignored by Git)
results/      histories, metrics, plots, comparison.csv (generated; ignored by Git)
assets/results/ selected result PNGs embedded below
main.py       train/evaluate command line entry point
predict.py    single-image inference
config.yaml   run configuration
```

## Environment and install

The development target is Python 3.11 on Intel macOS. The workspace inspection found PyTorch 2.2.2 and torchvision 0.17.2 already installed. The requirements pin those versions and compatible numerical/visualization packages; confirm platform wheel availability before installing in a fresh environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The CIFAR-10 archive is downloaded automatically the first time `main.py` loads it. Pretrained ResNet18 weights are downloaded by torchvision only for a pretrained training run; set `model.pretrained: false` in `config.yaml` to train from scratch.

## Run

```bash
# CNN baseline: train, select best epoch by validation loss, then evaluate test once.
python main.py train --model cnn

# ResNet18 pretrained baseline (uses 96x96 resized inputs and ImageNet normalization).
python main.py train --model resnet18

# Evaluate an existing checkpoint explicitly.
python main.py evaluate --model cnn --checkpoint checkpoints/cnn_best.pt

# Predict an external image with a saved checkpoint.
python predict.py path/to/image.jpg --model cnn --checkpoint checkpoints/cnn_best.pt

```

Edit `config.yaml` to set epochs, batch size, learning rate, weight decay, optimizer, validation fraction, and model options. CPU is the default and `device: auto` also resolves to CPU intentionally for the Intel Mac target.

## Data and preprocessing

CIFAR-10 contains 50,000 training and 10,000 official test images, RGB at 32×32 across airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck. A seeded 90/10 split of the official training set creates train and validation subsets. Only training transforms apply padded random crops and horizontal flips. Validation and test transforms are deterministic. The official test set is not used to choose checkpoints or tune settings.

Normalization maps each channel to a consistent scale using `(pixel - mean) / standard_deviation`. This improves the conditioning of optimization. Augmentation creates label-preserving variations, reducing reliance on exact pixel positions and helping generalization. The CNN uses CIFAR channel statistics; pretrained ResNet uses ImageNet statistics expected by its pretrained weights.

## Models and tensor flow

### Custom CNN

Input `[N, 3, 32, 32]` passes through three blocks. Each block has two 3×3 convolutions, batch normalization and ReLU, then 2×2 max pooling. Channels and spatial sizes change as `3×32×32 → 32×16×16 → 64×8×8 → 128×4×4`. Flattening produces `N×2048`, then dense layers map to 256 hidden units and 10 output logits.

A convolutional kernel learns a local pattern detector; sliding it over an image produces a feature map. Padding preserves dimensions within a block, while pooling halves width and height. ReLU, `max(0, x)`, adds non-linearity. Batch normalization stabilizes intermediate activations and dropout randomly masks activations during training. The final logits are unnormalized class scores; `CrossEntropyLoss` combines log-softmax and negative log likelihood, so a lower loss rewards assigning higher probability to the correct class.

### ResNet18

ResNet18 uses residual blocks. A block learns a residual transform `F(x)` and adds the input through a skip path, yielding `F(x) + x` (with a projection when shapes differ). The shortcut gives gradients a direct route through depth. The ImageNet classifier is replaced with a 10-class linear layer. Inputs are resized to 96×96 to retain more spatial detail than native 32×32 while keeping CPU cost below the standard 224×224 input. The CLI can be configured for pretrained or scratch initialization and frozen or trainable backbone weights.

Pretraining can provide useful low-level visual features and faster convergence, but adds download requirements and may not transfer equally to tiny natural images. Freezing reduces trainable parameters; fine-tuning adapts the representation but costs more CPU time.

```mermaid
flowchart LR
  X[RGB 32x32] --> A[Conv block 32, pool]
  A --> B[Conv block 64, pool]
  B --> C[Conv block 128, pool]
  C --> D[Flatten 2048]
  D --> E[Dense 256]
  E --> F[10 class logits]
```

## Training concepts

For each batch the loop performs: `model.train()`, forward pass, cross-entropy loss, `optimizer.zero_grad()`, `loss.backward()`, and `optimizer.step()`. The gradient is the derivative of loss with respect to each parameter; the optimizer updates parameters in the direction that reduces the loss. One epoch is one pass over the training subset, a batch is a group of examples processed together, and an iteration is one batch update.

Validation runs after every epoch in evaluation mode under inference mode, without parameter updates. A cosine learning-rate scheduler changes the step size over training. Weight decay penalizes large parameters; augmentation and dropout provide further regularization. A growing training/validation gap can indicate overfitting; high loss on both can indicate underfitting. The generated curves help inspect these patterns.

## Evaluation and artifacts

After training, the selected best-validation checkpoint is evaluated on the held-out test data. Results include accuracy, macro precision/recall/F1, per-class report and accuracy, confusion matrix, prediction examples, and measured inference latency. `results/comparison.csv` records architecture, trainable parameter count, training duration, final train accuracy, best validation accuracy, test metrics, and latency across runs. Compare models only after both have actual recorded results; CPU duration depends on machine load and configuration.

Accuracy is the fraction of correct predictions. Precision asks how often predictions for a class are correct; recall asks how many true examples of a class were found; F1 is their harmonic mean. Macro averages weight each class equally. A confusion matrix reveals which class pairs are mixed up. Do not tune hyperparameters against test metrics.

### Recorded results

Both models used seed 42, a 90/10 train/validation split, five epochs, and the same 10,000-image test set. The CNN was trained from scratch on 32×32 images; ResNet18 used pretrained ImageNet weights and 96×96 inputs. This compares the two project approaches, including transfer learning and input resolution, rather than isolating architecture alone. Timings are from this Mac run and will vary with system load.

| Model | Trainable parameters | Train time | Train accuracy | Best validation accuracy | Test accuracy | Macro precision | Macro recall | Macro F1 | Inference ms/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 814,570 | 6m 23s | 68.26% | 74.66% | 74.29% | 74.05% | 74.29% | 74.05% | 0.440 |
| ResNet18 pretrained | 11,181,642 | 37m 28s | 94.47% | 93.44% | 92.79% | 92.83% | 92.79% | 92.79% | 2.960 |

ResNet18 scored 18.50 percentage points higher on the test set, with about 13.7× as many trainable parameters. Its measured batched CPU inference was about 6.7× slower per image, and its five-epoch training run took about 5.8× as long. In this setup, transfer learning provided a large accuracy gain at a clear compute and latency cost.

### Result images

**One test image from each CIFAR-10 class:**

![CIFAR-10 test samples, one per class](assets/results/cifar10_class_samples.png)

**Test confusion matrices:**

| Custom CNN | Pretrained ResNet18 |
|---|---|
| ![CNN test confusion matrix](assets/results/cnn_confusion_matrix.png) | ![ResNet18 test confusion matrix](assets/results/resnet18_confusion_matrix.png) |

**Example predictions (green correct, red incorrect):**

| Custom CNN | Pretrained ResNet18 |
|---|---|
| ![CNN correct and incorrect predictions](assets/results/cnn_predictions.png) | ![ResNet18 correct and incorrect predictions](assets/results/resnet18_predictions.png) |

## Checkpoints and inference

The best checkpoint is selected by validation loss and stores the model state dict, optimizer state, epoch, config, and validation loss. `predict.py` loads the checkpoint, applies matching normalization and resize, then prints all ten softmax confidence scores and displays the source image with its predicted class. Training enables gradients and parameter updates; inference disables gradient tracking and uses evaluation behavior for batch normalization and dropout.

## Interview practice

**Fundamentals**

- **What does a convolution learn?** A small filter is applied across local image regions; its learned weights respond to patterns such as edges, textures, or parts.
- **Why use pooling?** It reduces spatial resolution and computation while retaining strong local activations.
- **Why normalize images?** Similar input scales make optimization better conditioned and let pretrained models receive the scale they expect.
- **Why ReLU?** `max(0, x)` adds nonlinearity while keeping a simple gradient for positive activations.
- **CNN versus ANN?** A CNN shares local filters across an image; a dense ANN connects every input feature to every unit, ignoring spatial locality.

**Training and evaluation**

- **What does cross-entropy measure?** For correct class `y`, it is `-log(softmax(logits)[y])`. With logits `[2, 1, 0]` and class 0 correct, its probability is about `0.665`, so loss is about `-log(0.665) = 0.408`.
- **What happens in backpropagation?** The chain rule computes loss derivatives for each parameter; the optimizer uses those gradients to update weights.
- **`model.train()` versus `model.eval()`?** They switch training-dependent layers such as dropout and batch normalization; they do not enable or disable gradients by themselves.
- **How does AdamW differ from SGD?** SGD uses a momentum-style gradient update; AdamW adapts step sizes per parameter and applies decoupled weight decay.
- **What indicates overfitting?** Training metrics improve while validation loss stalls or worsens; the held-out test set should not guide tuning.
- **What does a residual connection do?** It adds an identity or projected input to a block's learned residual, creating a direct path for information and gradients.
- **How would you reduce inference latency?** Measure first, then consider smaller input size/model, batching, and optimized inference; check accuracy after each change.

**Coding exercise:** add a per-class recall plot from the classification report and explain which classes benefit most from augmentation.

The three notebooks provide a guided progression from dataset inspection to CNN and ResNet experiments. Generated training results are deliberately excluded from version control; commit selected reproducible result artifacts separately if you want them in a portfolio.
