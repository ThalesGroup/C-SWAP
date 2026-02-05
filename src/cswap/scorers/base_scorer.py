"""

Copyright © 2025 Thales. All rights reserved.

 

Licensed under the Thales Non Production License Agreement; you may not

use this file except in compliance with the License. See LICENSE File provided with this software.

"""
from abc import abstractmethod
from typing import List
from torch.utils.data import DataLoader
import torch
import numpy as np
from scipy.stats import ttest_rel

class BaseScorer:
    """
    Base class for scorers used in cswap.  Provides a foundation for calculating
    scorer metrics and relevance scores.
    """
    
    @staticmethod
    @abstractmethod
    def get_efficicent_scores(outputs: List, targets: List, device:str, n_classes: int = 19):
        """
        Calculates efficient scores based on the partiel model outputs and target values.

        Args:
            outputs (List): List of model outputs.
            targets (List): List of target values.
            device (str): Device to use ('cpu' or 'cuda').
            n_classes (int, optional): Number of classes. Defaults to 19.

        Returns:
            None.  This method should raise NotImplementedError.
        """
        raise NotImplementedError
        
    @staticmethod
    @abstractmethod
    def get_scores(dataloader: DataLoader, model: torch.nn.Module, device: str, n_classes: int = 10, ):
        """
        Calculates scores from a dataloader and model.

        Args:
            dataloader (DataLoader): DataLoader for the dataset.
            model (torch.nn.Module): The model to use for scoring.
            device (str): Device to use ('cpu' or 'cuda').
            n_classes (int, optional): Number of classes. Defaults to 10.

        Returns:
            None.  This method should raise NotImplementedError.
        """
        raise NotImplementedError
    
    @staticmethod
    @abstractmethod
    def get_neur_rel_p_val(multiclass_method: str, group_idx_vals: torch.Tensor, original_vals: torch.Tensor, ):
        """
        Calculates the p-value for neuron relevance based on the multiclass method.

        Args:
            multiclass_method (str): The multiclass method ('Mean' or 'Vote').
            group_idx_vals (torch.Tensor): Group-wise index values.
            original_vals (torch.Tensor): Original values.

        Returns:
            np.ndarray: P-value.
        """
        if multiclass_method == "Mean":
            flat_group_idx_scores = group_idx_vals.copy().flatten()
            flat_original_scores = original_vals.copy().flatten()
            pvalue: np.ndarray = ttest_rel(flat_group_idx_scores, flat_original_scores).pvalue
        elif multiclass_method == "Vote":
            pvalue: np.ndarray = ttest_rel(group_idx_vals, original_vals, axis=1).pvalue
        else:
            raise ValueError(f"multiclass_method {multiclass_method} unkown.")
        neuron_relevance = (group_idx_vals - original_vals).mean()
        return neuron_relevance, pvalue
    
    @staticmethod
    def get_current_score(group_idx_vals):
        """
        Calculates the current score based on the mean of the group index values.

        Args:
            group_idx_vals (torch.Tensor): Group-wise index values.

        Returns:
            float: The current score.
        """
        current_score = float(group_idx_vals.mean())
        return current_score