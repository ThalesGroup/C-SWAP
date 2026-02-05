"""

Copyright © 2025 Thales. All rights reserved.

 

Licensed under the Thales Non Production License Agreement; you may not

use this file except in compliance with the License. See LICENSE File provided with this software.

"""
from typing import List, Dict
import random

import torch
from torch.utils.data import DataLoader, Subset

from cswap.data.filters.base_filter import BaseFilter
from cswap.data.utils import infer_num_classes


class SubsetByClass(BaseFilter): 
    
    def __init__(self, dataloader: DataLoader, n_per_class: int = 64):
        """
        Initializes the SubsetByClass filter.

        Args:
            dataloader: The dataloader to use.
            n_per_class: The number of samples to select per class.
        """
        self.n_per_class = n_per_class
        self.dataloader=dataloader
        super().__init__()
    
    def filter(self, ): 
        """
        Filters the dataset by selecting a specified number of samples from each class.

        Returns:
            A new DataLoader with the filtered dataset.
        """
        # Get the original dataset from the dataloader
        dataset = self.dataloader.dataset
        
        # Group all indices by class
        indices_by_class = {}
        for idx in range(len(dataset)):
            _, label = dataset[idx]
            label = int(label)
            indices_by_class.setdefault(label, []).append(idx)

        # Randomly sample from each class
        selected_indices = []
        for label, idxs in indices_by_class.items():
            if len(idxs) < self.n_per_class:
                # Warning: class has fewer samples than requested
                print(f" Warning: class {label} has only {len(idxs)} samples, less than requested ({self.n_per_class})")
                chosen = idxs  # take all available
            else:
                chosen = random.sample(idxs, self.n_per_class)
            selected_indices.extend(chosen)

        # Build the subset
        subset = Subset(dataset, selected_indices)
        new_loader = DataLoader(
            subset,
            batch_size=self.dataloader.batch_size,
            shuffle=False,
            num_workers=self.dataloader.num_workers,
            pin_memory=getattr(self.dataloader, "pin_memory", False),
            collate_fn=self.dataloader.collate_fn if hasattr(self.dataloader, "collate_fn") else None
        )
            
        return new_loader
        