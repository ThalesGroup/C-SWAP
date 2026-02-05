"""

Copyright © 2025 Thales. All rights reserved.

 

Licensed under the Thales Non Production License Agreement; you may not

use this file except in compliance with the License. See LICENSE File provided with this software.

"""


import torch
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from torchvision.datasets import CIFAR10
from torchvision import transforms

import torch_pruning as tp
import random
import numpy as np

from tqdm import tqdm

from cswap.pruner import CSWAPPurner
from cswap.data.filters.classification import SubsetByClass
from cswap.scorers.classification import ProbasClassif

SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.backends.cudnn.benchmark = False


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate(model, dataloader, device):
    model.eval()
    model.to(device)
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    acc = 100.0 * correct / total
    return acc


transforms = transforms.Compose([transforms.Resize(32), transforms.ToTensor(), 
                                 transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),])

# Create the CIFAR10 training dataset
train_dataset = CIFAR10(root="../data",train=True, transform=transforms, download=True,)
test_dataset = CIFAR10(root="../data",train=False, transform=transforms, download=True,)

# Create a DataLoader for the training dataset
train_dataloader = DataLoader(train_dataset, batch_size=512, shuffle=False, num_workers=8)
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=8)

# Initialize the ResNet18 model with 10 classes and weights pre-trained on CIFAR-10
model = resnet18(num_classes=10)
model.load_state_dict(torch.load("models/resnet18.pth"))

# Create a SubsetByClass filter to select 64 samples per class
data_filter = SubsetByClass(train_dataloader, n_per_class=128)
filtered_loader = data_filter.filter()

acc = evaluate(model, test_dataloader, device)
print(f"Test Accuracy: {acc:.2f}%")

# Initialize the ProbasClassif scorer as described in the paper
scorer = ProbasClassif()

# Count the number of parameters before pruning
params_before = tp.utils.count_params(model)
print(f"# Params before pruning: {params_before: }")

# Initialize the CSWAPPurner wuth required arguments
pruner = CSWAPPurner(model, filtered_loader, scorer, last_layer_name="fc", device=device, threshold=0.005)

# Perform the pruning
physically_pruned_model = pruner.prune(verbose=False)

# Count the number of parameters after pruning
params_after = tp.utils.count_params(physically_pruned_model)

print(f"# Params after pruning:  {params_after: }", f"Pruned {round(100*((params_before-params_after)/params_before), 2)}%" )

acc = evaluate(physically_pruned_model, test_dataloader, device)
print(f"Post-pruning test Accuracy: {acc:.2f}%")

    