"""

Copyright © 2025 Thales. All rights reserved.

 

Licensed under the Thales Non Production License Agreement; you may not

use this file except in compliance with the License. See LICENSE File provided with this software.

"""
from typing import List
from tqdm import tqdm
import numpy as np
from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet, MobileNetV2

import torch_pruning as tp

from cswap.scorers.base_scorer import BaseScorer
from cswap.data.utils import infer_num_classes
from cswap.utils.masking import mask_model, SimplerGroup, get_magnitude_ranking
from cswap.utils.physical_pruning import prune_physically
from cswap.efficient_computers import ResNetEC, BaseEfficientComputer, MobileNetEC, ViTEC

class CSWAPPurner:
    
    def __init__(self, model: torch.nn.Module, dataloader: DataLoader, 
                 scorer: BaseScorer, last_layer_name: str, threshold: float = 0.05, 
                 replace_og_scores: bool = True, multiclass_method:str="Vote",
                 device: str="cpu", ):
        self.model= model
        self.dataloader = dataloader
        self.scorer =  scorer
        self.n_classes = infer_num_classes(dataloader)
        self.threshold = threshold
        self.device = device
        self.last_layer_name= last_layer_name
        self.replace_og_scores = replace_og_scores
        self.multiclass_method = multiclass_method
        
        images, _ = next(iter(dataloader))
        _, channels, height, width = images.shape
        self.size = (1, channels, height, width)
        
        self.efficient_computer: BaseEfficientComputer = self._get_efficient_comupter()
        
    def prune(self, verbose=False):
        base_model = deepcopy(self.model.to("cpu"))
        self.model.to(self.device)
        mask_model(self.model, example_inputs=torch.randn(size=self.size), device=self.device,
                    layers_to_mask=(nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.SyncBatchNorm),)
        mask_val = -sum([group.n_indices for group in self.model.groups])
        self.model.eval()
        
        with torch.no_grad():
            # Compute the score of the un-pruned network for reference.
            original_vals, _ = self._get_orignial_vals()
            if verbose:
                print("Base metric score: ", round(np.mean(original_vals), 2))
            # Analyze network to prune from last layer to first layer.
            new_order = self._get_group_order()
            # For each group in the model.
            for order_index, group_index in enumerate(new_order):
                # The SimplerGroup is a derivative of torch_pruning's Group object, with only relevant information plus the layer names.
                group: SimplerGroup = self.model.groups[group_index]
                # Do not prune the final neurons (output ones).
                if self._group_prunes_output(group,):
                    continue
                # Before pruning the group, we pre-compute the output of the layers that are before this group, to accelerate the computation. 
                intermediate_outputs = []
                batch_targets = []
                for batch_data, batch_target in self.dataloader:
                    batch_data = batch_data.to(self.device)
                    intermediate_output = self.efficient_computer.get_prev_outputs(self.model, 
                                                                              [layer_name for layer_name in group.layer_names], batch_data)
                    intermediate_outputs.append(intermediate_output)
                    batch_targets.append(batch_target)
                # Rank the neurons by weight magnitude (for visiting order), to add some determinism.
                indices = get_magnitude_ranking(group)
                # For each neuron in the group.
                for mask_index in tqdm(indices):
                    # Set the mask to a value <0 that will reflect the prunig order, if a ranking is required.
                    # Starts with -<number of neurons in the network>, and ends with 0 if every neuron is pruned.
                    group.mask[mask_index] = mask_val
                    mask_val += 1
                    # Compute the output of the network with the intervention. 
                    outputs = self._get_output_eff(intermediate_outputs, group)
                    # Compute the score of the network with the intervention. 
                    group_idx_vals = self.scorer.get_efficicent_scores(outputs, batch_targets, self.device, self.n_classes)
                    # Compute the score divergence with the intervention and whether the P-Value implies that it is a significant change.
                    score, predicate  = self._get_neuron_relevance(original_vals, group_idx_vals,)
                    # If the impact is significant and reduces the performance of the network. 
                    # The neuron is critical and therefore, we set its mask to a positive value.
                    if predicate and score < 0:
                        group.mask[mask_index] = 1-score
                    # Else, the neuron mask is kept <0 to mask it. 
                    # If we allow more divergence in the newtork, we update the reference score with the new network's score. 
                    elif self.replace_og_scores:
                        original_vals = group_idx_vals
                        if verbose:
                            print("Metric score: ", round(np.mean(original_vals), 2))
                    else:
                        if verbose:
                            print("Metric score: ", round(np.mean(original_vals), 2))
        with torch.enable_grad():
            return prune_physically(
                    self.model,
                    typical_input=torch.randn(size=self.size).to(self.device),
                    base_model=base_model.to(self.device),
                    verbose=True,)
                    
    def _get_orignial_vals(self,):
        """Gets original validation scores before pruning.
        Returns:
            A tuple containing:
                - original_val: The original scores.
                - original_score: The average of the original scores.
        """
        original_val = self.scorer.get_scores(self.dataloader, self.model, self.device, self.n_classes)
        original_score = float(np.nanmean([score for scores in original_val for score in scores]))
        return original_val, original_score
    
    def _get_group_order(self,):
        """Generates a new order for pruning groups based on the pruning type of each layer.
        Returns:
            A list of group indices in the new pruning order.
        """
        groups = self.model.groups
        layers = reversed([layer for layer_name, layer in self.model.named_modules() if isinstance(layer, (nn.Conv2d, nn.Linear))])
        new_order = []
        for layer in layers:
            for group_index, group in enumerate(groups):
                if group_index not in new_order and layer in group.layers:
                    if group.pruning_fns[group.layers.index(layer)] in [tp.prune_conv_in_channels, tp.prune_linear_in_channels]:
                        new_order.append(group_index)
        return new_order
                
    def _group_prunes_output(self, group: SimplerGroup):
        """Checks if the pruning logic for the last layer in the group is a conv or linear out channel pruning function.

        Args:
            group: SimplerGroup object containing layer names and pruning functions.

        Returns:
            True if the pruning function for the last layer is a conv or linear out channel pruning function, False otherwise.
        """
        for layer_name, pruning_function in zip(group.layer_names, group.pruning_fns):
            if layer_name == self.last_layer_name and pruning_function in [tp.prune_conv_out_channels, tp.prune_linear_out_channels]:
                return True
        return False
    
    def _get_efficient_comupter(self, ):
        """Finds the right efficient computer for the model to prune."""
        if isinstance(self.model, ResNet):
            return ResNetEC
        elif isinstance(self.model, MobileNetV2):
            return MobileNetEC
        else:
            return ViTEC
    
    def _get_output_eff(self, intermediate_outputs: List, group: SimplerGroup,):
        """Computes the final output of a model given intermediate outputs.

        This function takes a list of intermediate outputs from a model and uses a
        provided EfficientComputer to calculate the final output.

        Args:
            intermediate_outputs (List): A list of PyTorch tensors, where each tensor
                represents an intermediate output from the model.
            group (SimplerGroup): A SimplerGroup object containing the layers.

        Returns:
            torch.Tensor or torch.Tensor: A PyTorch tensor containing the final output
                of the model, or a PyTorch tensor containing the softmax probabilities
                of the final output if `return_prob` is True.
        """
        outputs = []
        for intermediate_output in intermediate_outputs:
            output = self.efficient_computer.get_final_output(self.model, [layer_name for layer_name in group.layer_names], intermediate_output)
            outputs.append(output)
        return outputs

    def _get_neuron_relevance(self, original_vals: np.ndarray, group_idx_vals: np.ndarray,):
        """Evaluates neuron relevance and generates pruning decisions.

        This function assesses the relevance of neurons within a SimplerGroup, 
        based on different methods, and decides whether to prune them.

        Args:
            group: A SimplerGroup object containing the neurons to evaluate.
            original_vals: The original model scores for the neurons.
            group_idx_vals: The indices of the neurons within the SimplerGroup.
            method: The pruning method to use ("Causal" or "ACDC").
            multiclass_method: The multiclass method to use ("Mean" or "Vote").
            threshold: The relevance threshold for pruning.
            group_index: The index of the current SimplerGroup.
            mask_index: The index of the current neuron's mask.
            prev_vals: The previous layer outputs.
            scorer: An object for evaluating the model's performance.

        Returns:
            tuple: A tuple containing the neuron relevance score and a boolean indicating 
                if the neuron should be pruned.
        """
        neuron_relevance, pvalue = self.scorer.get_neur_rel_p_val(self.multiclass_method, group_idx_vals, original_vals)
        if self.multiclass_method == "Mean":
            signif_predicate = pvalue <= self.threshold
        elif self.multiclass_method == "Vote":
            signif_predicate = (pvalue <= self.threshold).any()
        else:
            raise ValueError(f"multiclass_method {self.multiclass_method} unkown.")
        return neuron_relevance, signif_predicate