"""

Copyright © 2025 Thales. All rights reserved.

 

Licensed under the Thales Non Production License Agreement; you may not

use this file except in compliance with the License. See LICENSE File provided with this software.

"""
from typing import List
import torch
from torch import nn


class BaseEfficientComputer:

    @staticmethod
    def get_prev_outputs(model: nn.Module, layer_names: List[str], input: torch.Tensor):
        """
        Retrieves the output of the EfficientComputer's layers before the specified layers.

        Args:
            model (nn.Module): The model.
            layer_names (List[str]): A list of layer names to stop before.
            input (torch.Tensor): The input tensor to the EfficientComputer.

        Returns:
            torch.Tensor: The output tensor after passing through the EfficientComputer's layers.
        """
        return input

    @staticmethod
    def get_final_output(model:nn.Module, layer_names:List[str], x:torch.Tensor):
        """
        Retrieves the final output of the EfficientComputer, passing through all its remaining layers.

        Args:
            model (nn.module): The model.
            layer_names (List[str]): A list of layer names from which to start the evaluation.
            x (torch.Tensor): The input tensor to from the previous layers.

        Returns:
            torch.Tensor: The final output tensor.
        """
        return model(x)
