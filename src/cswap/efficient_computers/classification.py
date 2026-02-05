"""

Copyright © 2025 Thales. All rights reserved.

 

Licensed under the Thales Non Production License Agreement; you may not

use this file except in compliance with the License. See LICENSE File provided with this software.

"""
from typing import List
import torch
from torch import nn
from torch.nn import functional as F

from torchvision.models import ResNet, MobileNetV2
from timm.models import VisionTransformer
from cswap.efficient_computers.base_computer import BaseEfficientComputer

class ResNetEC(BaseEfficientComputer):

    @staticmethod
    def get_prev_outputs(model: ResNet, layer_names: List[str], input: torch.Tensor):
        """
        Gets the output of a sub-network of resnet (before the anayzed layer).
        """
        x = model.conv1(input)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        for resnet_layer in [model.layer1, model.layer2, model.layer3, model.layer4]:
            resnet_layer: nn.Sequential
            break_here = False
            for module_name, _ in resnet_layer.named_modules():
                if module_name in layer_names:
                    break_here = True
                    break
            if break_here:
                break
            x = resnet_layer(x)
        return x

    @staticmethod
    def get_final_output(model: ResNet, layer_names: List[str], x: torch.Tensor):
        
        use = False
        for resnet_layer in [model.layer1, model.layer2, model.layer3, model.layer4]:
            for module_name, _ in resnet_layer.named_modules():
                if module_name in layer_names:
                    use = True
                    break
            if use:
                x = resnet_layer(x)
        x = model.avgpool(x)
        x = torch.flatten(x, 1)
        x = model.fc(x)
        return x
    
class MobileNetEC(BaseEfficientComputer):
    
    @staticmethod
    def get_prev_outputs(model: MobileNetV2, layer_names: List[str], input: torch.Tensor):
        for feature in model.features:
            break_here = False
            for module_name, _ in feature.named_modules():
                if module_name in layer_names:
                    break_here = True
                    break
            if break_here:
                break
            input = feature(input)
        return input
    
    @staticmethod
    def get_final_output(model: MobileNetV2, layer_names: List[str], x: torch.Tensor):
        use = False
        for feature in model.features:
            for module_name, _ in feature.named_modules():
                if module_name in layer_names:
                    use = True
                    break
            if use:
                x = feature(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = model.classifier(x)
        return x
    
class ViTEC(BaseEfficientComputer):
    
    @staticmethod
    def get_block_indices(model: VisionTransformer,  layer_names: List[str],):
        limit_blocks = [None, None]
        block_info = 0
        for block_index, block in enumerate(model.blocks):
            block: nn.Module
            for layer_name, _ in block.named_modules():
                if layer_name in layer_names:
                    block_info = 1
                    break
            limit_blocks[block_info] = block_index
            if block_info == 1:
                break
        return limit_blocks
    
    
    @staticmethod
    def get_prev_outputs(model: VisionTransformer, layer_names: List[str], input: torch.Tensor):
        block_idx_to_stop, _ = ViTEC.get_block_indices(model, layer_names)
        x = model.patch_embed(input)
        x = model._pos_embed(x)
        x = model.patch_drop(x)
        x = model.norm_pre(x)
        if block_idx_to_stop is None:
            return x
        else:
            sub_set = nn.Sequential(*list(model.blocks.children())[0 : block_idx_to_stop + 1])
            return sub_set(x)

    @staticmethod
    def get_final_output(model: VisionTransformer, layer_names: List[str], x: torch.Tensor):
        _, block_index_to_start = ViTEC.get_block_indices(model, layer_names)
        if block_index_to_start is None:
            pass
        else:
            sub_set = nn.Sequential(*list(model.blocks.children())[block_index_to_start:None])
            x = sub_set(x)
        x = model.norm(x)
        return model.forward_head(x)