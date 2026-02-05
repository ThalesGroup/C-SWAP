"""

Copyright © 2025 Thales. All rights reserved.

 

Licensed under the Thales Non Production License Agreement; you may not

use this file except in compliance with the License. See LICENSE File provided with this software.

"""
from typing import List
import torch
import numpy as np
from torch.utils.data import DataLoader

from cswap.scorers.base_scorer import BaseScorer



def get_proba_score(output:torch.Tensor, batch_targets:torch.Tensor) -> torch.Tensor:
    """Calculates the probability score for a batch of classification predictions."""
    probabilities = torch.softmax(output, dim=1).cpu()
    return probabilities.clone()[torch.arange(len(batch_targets)).tolist(),batch_targets.tolist(),]


class ProbasClassif(BaseScorer):
        
    @staticmethod
    def get_efficicent_scores(outputs: List, targets: List, device: str, n_classes: int = 10) -> np.ndarray:
        # This function calculates scores for partial classification outputs and targets.
        # It groups scores by target and returns a NumPy array with the scores.
        softmax_outputs = {}
        for output, batch_targets in zip(outputs, targets):
            # Calculate scores for each partial output and target
            scores = get_proba_score(output, batch_targets)
            # Group scores by target
            for i, target in enumerate(batch_targets.numpy()):
                if target not in softmax_outputs:
                    softmax_outputs[target] = [scores[i]]
                else:
                    softmax_outputs[target].append(scores[i])
        # Create a NumPy array to store the scores
        n_samples_by_class = len(softmax_outputs[0])
        n_targets = len(softmax_outputs)
        scores_array = np.zeros(shape=(n_targets, n_samples_by_class))
        # Populate the scores array
        for _, target in enumerate(softmax_outputs.keys()):
            scores_array[target, :] = softmax_outputs[target]
        return scores_array

    @staticmethod
    def get_scores(dataloader: DataLoader, model: torch.nn.Module, device:str, n_classes: int = 10, ):
        """
        Calculates scores for classification tasks based on model predictions.

        Args:
            dataloader: DataLoader object for the classification task.
            model: The PyTorch model used for making predictions.
            device: The device (e.g., 'cpu', 'cuda') to use for computations.
            n_classes: The number of classes in the classification problem.

        Returns:
            A NumPy array containing the scores for each target class.
        """
        softmax_outputs = {}
        batch_targets_list = []
        for batch_inputs, batch_targets in dataloader:
            batch_targets_list.append(batch_targets)
            batch_inputs = batch_inputs.to(device)
            output = model(batch_inputs)
            scores = get_proba_score(output, batch_targets)
            for i, target in enumerate(batch_targets.numpy()):
                if target not in softmax_outputs:
                    softmax_outputs[target] = [scores[i]]
                else:
                    softmax_outputs[target].append(scores[i])
        n_targets = len(softmax_outputs)
        scores_array = [[] for _ in range(n_targets)] 
        for target_index, target in enumerate(softmax_outputs.keys()):
            scores_array[target_index] = softmax_outputs[target]
        return np.array(scores_array)
    