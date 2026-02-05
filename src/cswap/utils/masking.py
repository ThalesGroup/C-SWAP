"""

Copyright © 2025 Thales. All rights reserved.

 

Licensed under the Thales Non Production License Agreement; you may not

use this file except in compliance with the License. See LICENSE File provided with this software.

"""
from typing import Union, Dict, List, Iterable
import math
import warnings
import pickle
import numpy as np
import itertools

import torch
import torch.nn as nn

import torch_pruning as tp
from torch_pruning import dependency, ops
from torch_pruning.dependency import Group



""" This module builds a masked network inplace of a base model.

It does not chnage the model, however, it relies heavily on forward hooks.

As a consequence, the only way to save the masked model is to use torch.save(model) and not using the state_dict verison.

In addition, as we cannot load simply the state dict, once the model is loaded,
we must re-define the optimizer to include the parameters of the newly built model object."""

class ZeroedLayerWarning(UserWarning):
    pass 

class SimplerGroup:

    def __init__(self, group: Group):
        self.layers: List[nn.Module] = [dep.layer for (dep, _) in group]
        self.idxs = [idxs for (_, idxs) in group]
        self.pruning_fns = [dep.pruning_fn for (dep, _) in group]
        self.mask: nn.Parameter = None
        self.n_indices: int = None
        self.layer_names: List[str] = [dep.target._name if dep.target._name is not None else "" for (dep, _)  in group ]


def mask_model(model: nn.Module,
               layers_to_mask = (nn.Conv2d, nn.Linear, nn.BatchNorm2d),
               ignored_layers: List[nn.Module] = [],
               example_inputs: torch.Tensor = torch.rand(size=(1,3,28,28)),
               root_module_types: List = [ops.TORCH_CONV, ops.TORCH_LINEAR, ops.TORCH_LSTM],
               device="cpu"):
    model.to(device)

    # First, we freeze all the parameters even the ones of the layer we don't want ot mask:
    for parameter in model.parameters():
        parameter.requires_grad = False

    

    # In the case of group granularity we first build all the groups with DepGraph and for each group
    # we propagate its logits in all the layers of the gorup, by reference.
    # Consequently, each layer will contribute its own gradient to the group logits.

    # To allow depgraph, we need the gradients.
    for parameter in model.parameters():
        parameter.requires_grad = True

    # We build the dependancy grpah for the model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        DG = dependency.DependencyGraph().build_dependency(
            model,
            example_inputs=example_inputs.to(device),ignored_params=[]
        )

    # We re-freeze all the parameters.
    for parameter in model.parameters():
        parameter.requires_grad = False

    model.groups = []
    # For each group
    for group in DG.get_all_groups(ignored_layers=ignored_layers, root_module_types=root_module_types, ):
        
        # We then check if the number of neuron in the grop is the same in eahc layer
        # (it can change in the case of a conv2d output flattenend to pass in a Linear).
        # In that case we consider that the smallest number of neurons in the group is the core and we'll duplicate this core if there is a flattening
        n_idxs = len(group[0].idxs)
        for dep, idxs in group:
            if len(idxs)<n_idxs:
                n_idxs = len(idxs)
        # We add the group to the model
        group = SimplerGroup(group)
        model.groups.append(group)
        # Store the number of neurons in this group
        group.n_indices = n_idxs
        # TODO if we want to have a better estimation of the number of parameters that will be removed by a group zeroing, we can store the number of elements
        # But no relevant for the moment and need to find a better way.
        # group.n_el = 0
        # We initialize the mask as a parameter of size n_idxs wihich is the number of neurons in the group
        group.mask = nn.Parameter(torch.ones(size=(n_idxs, )).to(device), requires_grad=True)
        # For each layer in the group
        for dep_index, (layer, pruning_fun, idxs) in enumerate(zip(group.layers, group.pruning_fns, group.idxs)):
            # If the neurons of the group are the ouput neurons of the layer:
            if pruning_fun.__name__ == "prune_out_channels":
                # If there is already a mask registered for this layer, we store the additional one in a new attribute mask_out_i.
                if hasattr(layer, "n_out"):
                    if len(group.mask) != len(layer.out_mask_0):
                        if len(idxs) != group.n_indices:
                            raise ValueError("The group indices len does not match the dep indices len, we cannot use concatenation.")
                        else:
                            layer.first_indices.append(min(idxs))
                            layer.combination = "concat"
                    else:
                        layer.combination = "multiplication"
                    setattr(layer, f"out_mask_{layer.n_out}", group.mask)
                    layer.n_out += 1
                    warnings.warn(f"An other out_mask is added to layer {layer} probably because of weight sharing or concatenation")
                else:
                    # If we need to mask this layer, we store a reference to the group mask in the out_mask_0 variable
                    if isinstance(layer, layers_to_mask):
                        layer.out_mask_0 = group.mask
                        layer.n_out = 1
                        if len(idxs) != group.n_indices:
                            # The following case is met in ViT where the output of a layer of size 2304 influences the input
                            # of the next layer of size 768 (/3), and therefor each neuron of the next input impacts
                            # three neurons of the 2304 layer.
                            if len(idxs) % group.n_indices == 0:
                                layer.combination = "duplicate"
                                layer.n_duplications = len(idxs)//group.n_indices
                            else:
                                raise ValueError("The group indices len does not match the dep indices len, we cannot use concatenation.")
                        else:
                            layer.first_indices = [min(idxs)]

            # If the neurons of the group are the input neurons of the layer
            elif pruning_fun.__name__ == "prune_in_channels":
                # If there is already a mask registered for this layer, we store the additional one in a new attribute mask_in_i.
                if hasattr(layer, "n_in"):
                    if len(group.mask) != len(layer.in_mask_0):
                        if len(idxs) != group.n_indices:
                            raise ValueError("The group indices len does not match the dep indices len, we cannot use concatenation.")
                        else:
                            layer.first_indices.append(min(idxs))
                            layer.combination = "concat"
                    else:
                        layer.combination = "multiplication"
                    setattr(layer, f"in_mask_{layer.n_in}", group.mask)
                    layer.n_in += 1
                    warnings.warn(f"An in_mask is added to layer {layer} probably because of weight sharing or concatenation")
                else:
                    # If we need to mask this layer, we store a reference to the group mask in the in_mask_0 variable
                    if isinstance(layer, layers_to_mask):
                        layer.in_mask_0 = group.mask
                        layer.n_in = 1
                        if len(idxs) != group.n_indices:
                            # The following case is met in ViT where the output of a layer of size 2304 influences the input
                            # of the next layer of size 768 (/3), and therefor each neuron of the next input impacts
                            # three neurons of the 2304 layer.
                            if len(idxs) % group.n_indices == 0:
                                layer.combination = "duplicate"
                                layer.n_duplications = len(idxs)//group.n_indices
                            else:
                                raise ValueError("The group indices len does not match the dep indices len, we cannot use concatenation.")
                        else:
                            layer.first_indices = [min(idxs)]

    # We register the masked model's parameters
    model.layers_to_mask = layers_to_mask

    # Here we browse all the layers of the model to remove the weight parameters and store their data in a new weight_orig attribute.
    # This ensures that we cannot learn on the weights of the masked model.
    for layer_name, layer in model.named_modules():

        # We start masking depending on the granularity needed
        if isinstance(layer, layers_to_mask):

            # Verification that all layers that are supposed to be masked are masked
            if not hasattr(layer, "in_mask_0") and not hasattr(layer, "out_mask_0"):
                layer.in_mask_0  = torch.ones(layer.weight.shape[1], device=layer.weight.device)+float("Inf")
                layer.n_in = 1
                warnings.warn(f"Layer {layer_name} has no mask, we added one that is just ones but not learnable.")

            # First, we store all the necessary information in each layer.

            # Then we clone the original weights in a separate attribute to preseve them.
            layer.weight_orig = layer.weight.data.detach().clone()
            delattr(layer, "weight")
            if hasattr(layer, "bias") and layer.bias is not None:
                layer.bias_orig = layer.bias.data.detach().clone()
                delattr(layer, "bias")
                # We do the following to keep the bias attribute and its non-None value.
                layer.bias = "Bias"

            # Then, we initialize the mask depending on the required granularity
            # and we add the forward hook that will binarize the mask and apply it
            # to the weights before the forward pass.
                # We already computed the groups and distributed their weights
                # to the layers in the first part of this function.
                # So we simply register the forward hook that masks the model at each forward pass.
            layer.register_forward_pre_hook(mask_from_group)


def binarize_module_from_group(module: nn.Module, index:int=0, out:bool=True):
    """
    Binaries a module's output based on its group logits.

    Args:
        module (torch.nn.Module): The PyTorch module to binarize.
        index (int, optional): The group index to use. Defaults to 0.
        out (bool, optional): Whether to use the 'out' mask or 'in' mask. Defaults to True.

    Returns:
        torch.Tensor: A binary mask tensor.
    """
    if out:
        mask_logits = getattr(module, f"out_mask_{index}")
    else:
        mask_logits = getattr(module, f"in_mask_{index}")
    return ste(torch.ge(mask_logits, 0.5).float(), mask_logits)


def binarize_module_list(module:nn.Module, out:bool=True):
    """
    Applies binarization to a list of modules using their group logits.

    Args:
        module (torch.nn.Module): The input PyTorch module.
        out (bool, optional): Whether to use the 'out' mask or 'in' mask. Defaults to True.

    Returns:
        torch.Tensor: A combined binary mask tensor.
    """
    if out:
        n_masks = module.n_out
    else:
        n_masks = module.n_in

    # In the case when there are several masks for the same layer, we either concatenate them in the case
    # of a concatenation layer, or we consider that the final mask is the intersection of all.
    masks = [binarize_module_from_group(module, index=mask_index, out=out) for mask_index in range(n_masks)]
    if len(masks)==1:
        if hasattr(module, "combination") and module.combination == "duplicate":
            return torch.cat([masks[0] for _ in range(module.n_duplications)])
        else:
            return masks[0]
    else:
        if module.combination == "concat":
            return torch.cat([masks[i] for i in np.argsort(module.first_indices)])
        else:
            mult_mask = torch.ones_like(masks[0])
            for mask in masks:
                mult_mask *= mask
            return mult_mask


def groupwise_zero_check(matrix: torch.Tensor, num_groups:int):
    shape1, shape2, _, _ = matrix.shape
    assert shape2 % num_groups == 0, "shape2 must be divisible by num_groups"
    
    denominator = shape2 // num_groups  # Compute group size
    matrix_squeezed = matrix.view(shape1, shape2)
    # Reshape to (shape1, num_groups, denominator)
    matrix_grouped = matrix_squeezed.view(shape1, num_groups, denominator)

    # Check if any zero is present in each group (along last dimension)
    has_zero = (matrix_grouped == 0).any(dim=1)

    # Convert boolean mask to integer (1 - has_zero gives desired output)
    return (~has_zero).int().view(shape1, denominator, 1, 1)


def mask_from_group(module, input):
    """To mask the module from group weight, we use tis attributes in_mask and
    out_mask that are references to the group masks that impact that layer.
    From both these uni-dimensional masks, we build a masking matrix that sets
    to 0 any filter/weight that is mask by at least one of the in_mask or out_mask.

    Then, we build the weight attribute of the layer with zeros where the mask is 0.

    Args:
        module (nn.Module): Layer to be masked
        input (_type_): _description_

    Raises:
        ValueError: _description_
        ValueError: _description_
        ValueError: _description_
    """
    bias_mask = None

    if hasattr(module, "in_mask_0") and hasattr(module, "out_mask_0") :
        out_mask = binarize_module_list(module, out=True)
        in_mask = binarize_module_list(module, out=False)
        matrix_mask = torch.matmul(out_mask.unsqueeze(1), in_mask.unsqueeze(0))
        if hasattr(module, "bias") and module.bias is not None:
            bias_mask = binarize_module_list(module, out=True)

    elif hasattr(module, "in_mask_0"):
        in_mask = binarize_module_list(module, out=False)
        matrix_mask = in_mask.unsqueeze(0)

    elif hasattr(module, "out_mask_0"):
        out_mask = binarize_module_list(module, out=True)
        matrix_mask = out_mask.unsqueeze(1)
        if hasattr(module, "bias") and module.bias is not None:
            bias_mask = binarize_module_list(module, out=True)
    else:
        in_mask = torch.ones(module.weight_orig.data.shape[1], device=module.weight_orig.device)
        matrix_mask = in_mask.unsqueeze(0)
        warnings.warn("No mask in current layer.")



    if torch.sum(matrix_mask)==0:
        warnings.warn(f"The mask has zeroed out an entire layer for {module}", ZeroedLayerWarning)

    if isinstance(module, nn.Conv2d):
        matrix_mask = matrix_mask.unsqueeze(2).unsqueeze(3)
    elif isinstance(module, nn.Linear):
        pass
    elif isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
        matrix_mask = matrix_mask[:, 0]
    else:
        raise ValueError(f"Module of type {type(module)} is not supported yet. Please add it.")
    # If filters are flatten and the mask has to be repeated
    for dim_ind, (dim_mat, dim_base) in enumerate(zip(matrix_mask.size(), module.weight_orig.size()[:2])):
        if dim_mat != 1 and dim_mat != dim_base:
            if dim_mat%dim_base==0:
                if hasattr(module, "groups"):
                    matrix_mask = groupwise_zero_check(matrix_mask, module.groups)
                else:
                    raise ValueError(f"Weight thought it was grouped convolution, but it does not have a groups attribute.")
            else:
                n_repeat = dim_base/dim_mat
                if not n_repeat.is_integer():
                    raise ValueError(f"{dim_base} is not divisible by {dim_mat} therefore the mask cannot be repeated.")
                else:
                    matrix_mask = torch.repeat_interleave(matrix_mask, int(n_repeat), dim=dim_ind, output_size=dim_base)
                    if bias_mask is not None:
                        if dim_ind<1:
                            bias_mask = torch.repeat_interleave(bias_mask, int(n_repeat), dim=dim_ind, output_size=dim_base)

    module.weight = module.weight_orig*matrix_mask

    if hasattr(module, "bias") and module.bias is not None:
        if bias_mask is not None:
            module.bias = module.bias_orig*bias_mask
        else:
            module.bias = module.bias_orig



def ste(outputs: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        """
        Straight through estimator allows the gradient to
        flow through without being impacted by the binarization.
        """
        return (outputs - tensor).detach() + tensor



def get_mask_dict(model, save_path=None):
    """Generates a boolean dictionnary for each layer of model coresponding to the learned mask.

    Args:
        model (nn.Module): Masked model
        save_path (_type_, optional): A path to pickle the dictionnary of needed. Defaults to None.

    Raises:
        ValueError: _description_

    Returns:
        Dict: A dictionnary with layer names as keys and boolea masks as values.
    """
    mask_dict = {}
    forward_hook = mask_from_group
    for layer_name, layer in model.named_modules():
        if (hasattr(layer, "in_mask_0") or hasattr(layer, "out_mask_0") or hasattr(layer, "mask_logits")) and isinstance(layer, model.layers_to_mask):
            forward_hook(layer, None)
            if hasattr(layer, "bias") and layer.bias is not None:
                mask_dict[layer_name] = [layer.weight.bool().detach().cpu(), layer.bias.bool().detach().cpu()]
            elif hasattr(layer, "bias"):
                mask_dict[layer_name] = [layer.weight.bool().detach().cpu(), None]
            else:
                mask_dict[layer_name] = [layer.weight.bool().detach().cpu(), ]
    if save_path is not None:
        with open(save_path, 'wb') as fp:
            pickle.dump(mask_dict, fp, protocol=pickle.HIGHEST_PROTOCOL)
    return mask_dict



def get_magnitude_ranking(group: SimplerGroup,):
    """Computes and returns a ranking of layer magnitudes based on pruning functions.

    This function iterates through the layers in a SimplerGroup, calculating the magnitude
    of each layer's weights (and biases if present) based on the specified pruning
    function.  It then returns a ranking of these magnitudes, which can be used
    for pruning decisions.

    Args:
        group (SimplerGroup): A SimplerGroup object containing the layers, indices, and
            pruning functions to be used.

    Returns:
        np.ndarray: A NumPy array containing the indices that sort the layer magnitudes
            in ascending order. This array can be used to identify the layers to be
            pruned.
    """
    mags = np.zeros(group.n_indices)
    n_val = 0
    for target_layer, idxs, pruning_fn in zip(group.layers, group.idxs, group.pruning_fns):
        if pruning_fn in [tp.prune_conv_in_channels, tp.prune_linear_in_channels]:
            mags += torch.abs(target_layer.weight_orig[:, idxs]).pow(2).sum(dim=tuple(d for d in range(target_layer.weight_orig.ndim) if d != 1)).cpu().numpy()
            n_val += 1
        elif pruning_fn in [tp.prune_conv_out_channels, tp.prune_linear_out_channels]:
            layer_magnitudes = torch.abs(target_layer.weight_orig[idxs]).pow(2).sum(dim=tuple(d for d in range(target_layer.weight_orig.ndim) if d != 0)).cpu().numpy()
            if layer_magnitudes.shape[0] == 2304:  # Used to allow the magnitude computation of ViT's layers (2304 to 768)
                layer_magnitudes = (layer_magnitudes[:768] + layer_magnitudes[768:1536] + layer_magnitudes[1536:]) / 3
            mags += layer_magnitudes
            n_val += 1
            if target_layer.bias is not None:
                bias_magnitude = torch.abs(target_layer.bias_orig[idxs]).pow(2).cpu().numpy()
                if bias_magnitude.shape[0] == 2304:  # Used to allow the magnitude computation of ViT's layers (2304 to 768)
                    bias_magnitude = (bias_magnitude[:768] + bias_magnitude[768:1536] + bias_magnitude[1536:]) / 3
                mags += bias_magnitude
        elif pruning_fn in [tp.prune_batchnorm_out_channels]:
            mags += torch.abs(target_layer.weight_orig[idxs]).pow(2).cpu().numpy()
            n_val += 1
            if target_layer.bias is not None:
                mags += torch.abs(target_layer.bias_orig[idxs]).pow(2).cpu().numpy()
    return np.argsort(mags)