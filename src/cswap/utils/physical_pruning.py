"""

Copyright © 2025 Thales. All rights reserved.

 

Licensed under the Thales Non Production License Agreement; you may not

use this file except in compliance with the License. See LICENSE File provided with this software.

"""
from copy import deepcopy
from typing import List, Tuple, Union, Dict
import warnings

import torch
import torch.nn as nn
import torch_pruning as tp
from torch_pruning import _helpers

from cswap.utils.masking import SimplerGroup


def check_and_correct_groups(group_size: int, n_groups: int, indices: List[int]) -> Tuple[bool, Union[None, List[int]]]:
    """This function allow to filter the pruning indices of grouped convolution layers
    to be compatible with the DepGraph library current limitations, that do not allow
    to prune as simply as regular convolutions. See ReadMe for more information.
    The goal is to isolate the indices that are symmetrical in the groups.

    Args:
        group_size (int): The size of the groups in the convolution layer
        n_groups (int): The number of groups in the convolution layer
        indices (list): The indices to prune

    Returns:
        Tuple(bool, Union[None, List[int]]): Returns a tuple, with the first item
        being if the layer is prunable with the current DepGraph limitations.
        The second item being a list of pruning indices if the layer is prunable
        and None if not.
    """
    kept_indices = []
    for pruning_index in indices:
        if pruning_index // group_size == 0:
            keep_index = True
            indices_to_add = [pruning_index]
            for group_index in range(n_groups):
                group_valid_pruning_index = pruning_index + (group_index * group_size)
                if group_valid_pruning_index not in indices:
                    keep_index = False
                else:
                    indices_to_add.append(group_valid_pruning_index)
            if keep_index:
                kept_indices += indices_to_add
    kept_indices = list(set(kept_indices))
    if len(kept_indices) > 0:
        return True, kept_indices
    else:  # If no indices are kept, the layer (and the group) is not prunable.
        return False, None


def physically_prune_group(group: tp.Group, DG: tp.DependencyGraph, layer_name:str, verbose=False, physically_pruned_model:nn.Module=None, idxs:List[int]=None):
    group, prune_that_group = should_prune_group(group, DG)
    if not prune_that_group:
        return
    if DG.check_pruning_group(group):
        group.prune()
    else:
        if verbose:
            for dep, idxs in group:
                if DG.is_out_channel_pruning_fn(dep.handler):
                    prunable_chs = DG.get_out_channels(dep.target.module)

                    if prunable_chs is None or prunable_chs <= len(idxs):
                        print(
                            f"Failed pruning {layer_name}, asking to prune {len(idxs)} output channels, with prunable channels {prunable_chs}"
                        )
                        break

                if DG.is_in_channel_pruning_fn(dep.handler):
                    prunable_in_chs = DG.get_in_channels(dep.target.module)
                    if prunable_in_chs is None or prunable_in_chs <= len(idxs):
                        print(
                            f"Failed pruning {layer_name}, asking to prune {len(idxs)} input channels, with prunable channels {prunable_in_chs}"
                        )
                        break

def prune_physically(model: nn.Module, typical_input: torch.Tensor, verbose: bool = False, ignored_layers: List[str]=[], base_model: nn.Module=None) -> nn.Module:
    """Removes physically the input neurons of each layer that are zeroed. See Readme for more information.

    Args:
        model (nn.Module): Model to compress
        typical_input (torch.Tensor): Random input of the model
        verbose (bool, optional): Whether to print when a layer has not been pruned. Defaults to False.

    Returns:
        nn.Module: Physically compressed model
    """
    if base_model is None:
        physically_pruned_model = deepcopy(model)
    else:
        physically_pruned_model = deepcopy(base_model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        DG = tp.dependency.DependencyGraph().build_dependency(physically_pruned_model, typical_input, ignored_params=[])
    group: SimplerGroup
    for group in model.groups:
        func = group.pruning_fns[0]
        layer_name = group.layer_names[0]
        idxs = [ind for ind, val in enumerate(group.mask) if val<=0]
        phys_group = DG.get_pruning_group(module=physically_pruned_model.get_submodule(layer_name), pruning_fn=func, 
                                            idxs=idxs)
        physically_prune_group(phys_group, DG, layer_name, verbose, physically_pruned_model, idxs)

    return physically_pruned_model


def should_prune_group(group: tp.Group, DG: tp.DependencyGraph, harmonize_groups: bool = True) -> Tuple[tp.Group, bool]:
    """Checks whether to prune that group or not based on the pruning
    indices and the grouped convolution in the groups.

    Args:
        group (tp.Group): Group to check.
        DG (tp.DependencyGraph): Dependency graph of the model.
        harmonize_groups (bool, optional): Whether to re-index the group to allow pruning,
        set to False in the case of zeroing uniquely. Defaults to True.

    Returns:
        Tuple[tp.Group, bool]: Optimized group, and whether to prune that group or not.
    """
    prune_that_group = True
    new_list = None
    for dep, idx in group:
        dep: tp.Dependency
        idx: list
        target_layer: nn.Module = dep.target.module
        if hasattr(target_layer, "groups") and target_layer.groups >= 2 and harmonize_groups:
            if DG.is_in_channel_pruning_fn(dep.handler):
                n_channels = target_layer.in_channels
            else:
                n_channels = target_layer.out_channels
            group_size = n_channels // target_layer.groups
            is_prunable, new_list = check_and_correct_groups(group_size, target_layer.groups, idx)
            if not is_prunable:
                prune_that_group = False
                break
            else:
                if new_list != idx:
                    for dep_index_, (dep_, old_idx) in enumerate(group):
                        if old_idx == idx:
                            group._group[dep_index_] = _helpers.GroupItem(dep=dep_, idxs=new_list)
                        else:
                            raise ValueError(f"{dep_.target.__type__} , \n{old_idx}, \n{idx}, \n{new_list}")
    return group, prune_that_group


