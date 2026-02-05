"""

Copyright © 2025 Thales. All rights reserved.

 

Licensed under the Thales Non Production License Agreement; you may not

use this file except in compliance with the License. See LICENSE File provided with this software.

"""
from typing import List
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v2
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch import nn
import torch

from copy import deepcopy
from pathlib import Path
from tqdm import tqdm


import timm
from timm.models.vision_transformer import VisionTransformer

import torch_pruning as tp

from cswap.pruner import CSWAPPurner
from cswap.data.filters.classification import SubsetByClass
from cswap.scorers.classification import ProbasClassif

class ReindexedImageFolder(ImageFolder):
    def __init__(self, root, selected_indices, class_map, transform=None, target_transform=None):
        """
        Args:
            root: Path to the dataset folder.
            selected_indices: Indices of the samples belonging to the selected classes.
            class_map: A dictionary mapping original class indices to new class indices.
            transform: Transformations to apply to the images (inherited from ImageFolder).
            target_transform: Transformations to apply to the targets (inherited from ImageFolder).
        """
        # Initialize the parent ImageFolder with the root directory
        super().__init__(root, transform=transform, target_transform=target_transform)

        self.class_map = class_map

        self.samples = [self.samples[i] for i in selected_indices]
        self.OG_targets = [self.targets[i] for i in selected_indices]
        self.targets = [self.class_map[self.targets[i]] for i in selected_indices]


        self.selected_indices = selected_indices


    def __len__(self):
        return len(self.selected_indices)

    def __getitem__(self, idx):
        path, original_label = self.samples[idx]
        # Load the image
        img = self.loader(path)
        # Apply image transformation if available
        if self.transform is not None:
            img = self.transform(img)
        # Map the original label to the new reindexed label
        new_label = self.class_map[original_label]
        # Apply target transformation if available
        if self.target_transform is not None:
            new_label = self.target_transform(new_label)
        return img, new_label

def get_new_last_layer(last_layer: nn.Module, subset_classes=[0, 5, 6, 20, 21, 24, 25, 27, 30, 88]):
    """
    Creates a new linear layer for the last layer of a model, 
    selecting a specific subset of classes.

    Args:
        last_layer (nn.Module): The original last layer of the model.
        subset_classes (list): A list of integer class indices to include in the new layer.

    Returns:
        nn.Module: A new linear layer with the specified output size and selected classes.
    """
    if isinstance(last_layer, nn.Linear):
        new_last_layer = nn.Linear(in_features=last_layer.weight.data.size()[1],
                                            out_features=len(subset_classes),
                                            bias=hasattr(last_layer, "bias"))
        new_last_layer.weight.data = deepcopy(last_layer.weight.data)[subset_classes,:]
        if hasattr(last_layer, "bias"):
            new_last_layer.bias.data = deepcopy(last_layer.bias.data)[subset_classes]
    return new_last_layer

def chop_head(model: nn.Module, last_layer_name="fc", subset_classes=[0, 5, 6, 20, 21, 24, 25, 27, 30, 88]):
    """
    Modifies the last layer of a model to reflect a subset of classes.

    Args:
        model (nn.Module): The model to modify.
        last_layer_name (str, optional): The name of the last layer to modify. Defaults to "fc".
        subset_classes (list, optional): The list of integer class indices to include in the new layer. Defaults to [0, 5, 6, 20, 21, 24, 25, 27, 30, 88].

    Returns:
        nn.Module: The modified model.
    """
    last_layer = model.get_submodule(last_layer_name)
    if isinstance(last_layer, nn.Linear):
        new_last_layer = get_new_last_layer(last_layer, subset_classes=subset_classes)
        setattr(model, last_layer_name, new_last_layer)
    elif isinstance(last_layer, nn.Sequential):
        last_weight_layer = last_layer[-1]
        new_last_layer = get_new_last_layer(last_weight_layer, subset_classes=subset_classes)
        last_layer[-1] = new_last_layer
    else:
        print(last_layer)
    return model

def extract_and_reindex_classes(dataset: ImageFolder, selected_classes: List[int]):
    # Create a mapping of original class indices to new indices (0, 1, 2, 3)
    reindex_map = {original_idx: new_idx for new_idx, original_idx in enumerate(selected_classes)}

    # Get the indices of samples that belong to the selected classes
    selected_samples = [i for i, (img, label) in tqdm(enumerate(dataset)) if label in selected_classes]

    # Create a new dataset using the selected samples and reindexed labels
    new_dataset = ReindexedImageFolder(dataset.root, selected_samples, reindex_map,
                                       transform=dataset.transform,
                                       target_transform=dataset.target_transform)

    return new_dataset

# This script prunes a Vision Transformer model trained on ImageNet,
# focusing on a subset of classes defined in `IMG_NET_SUB_CLASSES`.
# It uses a weight-based pruning strategy with a custom scorer.

# Define the subset of ImageNet classes to use. These are the classes
# that the model will be trained and evaluated on.
IMG_NET_SUB_CLASSES = [0, 5, 6, 20, 21, 24, 25, 27, 30, 88]

# Define the path to the ImageNet dataset.
DATASET_PATH = Path("data/imgnet/")

DEVICE="cuda"

# Define the transformations to be applied to the images.
transform = transforms.Compose([transforms.Resize([224, 224]), 
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                                     std=[0.229, 0.224, 0.225]),])

# Load the dataset and extract the subset of interest
train_dataset = ImageFolder(root=DATASET_PATH.joinpath("train"),transform=transform,)
train_dataset = extract_and_reindex_classes(train_dataset, IMG_NET_SUB_CLASSES)
train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=False, num_workers=8)

# Load the Vision Transformer model.  Here we use a pre-trained `vit_base_patch16_224.orig_in21k_ft_in1k` model.
# The 'pretrained=False' argument indicates that we use a dummy model for the demo.
model = mobilenet_v2(num_classes=100, )
model.to(DEVICE)

# Create a new last layer for the model, which is a linear layer that maps
# the output of the model to the number of classes in the subset.
model = chop_head(model, "classifier", IMG_NET_SUB_CLASSES)

# Filter the train dataset to pass only 4 images per class to our pruning class.
# We recommand increasing to at least 64 imgs per class, but start with 4 to ensure the script works.
data_filter = SubsetByClass(train_dataloader, n_per_class=64)
filtered_loader = data_filter.filter()

# Use the "probabilty of good classification" scorer to evaluate the model's performance.
scorer = ProbasClassif()

# Count the number of parameters in the model Before pruning.
params_before = tp.utils.count_params(model)
print("# Params before pruning:", params_before)

pruner = CSWAPPurner(model, filtered_loader, scorer, last_layer_name="classifier", device=DEVICE, threshold=0.005)

pruned_model = pruner.prune()

# Count the number of parameters in the model after pruning.
params_after = tp.utils.count_params(pruned_model)

print("# Params after pruning:", params_after, f"Pruned {round(100*((params_before-params_after)/params_before), 2)}%" )