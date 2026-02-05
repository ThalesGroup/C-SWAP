"""

Copyright © 2025 Thales. All rights reserved.

 

Licensed under the Thales Non Production License Agreement; you may not

use this file except in compliance with the License. See LICENSE File provided with this software.

"""
import torch
from torch.utils.data import DataLoader

def infer_num_classes(dataloader: DataLoader):
    dataset = dataloader.dataset
    
    # 1. torchvision datasets often expose `.classes`
    if hasattr(dataset, "classes"):
        return len(dataset.classes)

    # 2. Some have `.targets` or `.labels`
    if hasattr(dataset, "targets"):
        return len(set(dataset.targets))
    if hasattr(dataset, "labels"):
        return len(set(dataset.labels))

    # 3. Subset wrapper
    if hasattr(dataset, "dataset"):  # e.g. torch.utils.data.Subset
        return infer_num_classes(
            torch.utils.data.DataLoader(dataset.dataset, batch_size=1)
        )

    # 4. As a last resort → scan one pass of labels
    try:
        labels = []
        for _, y in dataloader:
            if isinstance(y, torch.Tensor):
                labels.extend(y.view(-1).tolist())
            else:
                labels.extend(y)
        return len(set(labels))
    except Exception:
        return 1