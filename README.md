# C-SWAP: Explainability-Aware Structured Pruning for Efficient Neural Network Compression

This project implements C-SWAP, a method for compressing neural networks relying on causal analysis. It’s based on our work [published at BMVC25](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_850/paper.pdf)].

## Overview

C-SWAP leverages a causal analysis of neurons to identify and remove irrelevant sub-structures.  The process involves masking individual neurons and assessing their impact on performance using a specified metric and statistical testing.  Neurons deemed ‘Neutral’ or ‘Detrimental’ are automatically pruned, and the analysis continues until no significant effect is detected or a deleterious effect is identified. 

This project utilizes the `torch_pruning` (DepGraph) library to streamline the structural pruning process. We focus on image classification applications, with segmentation available upon request.

## Dependancies

* **Python 3.10**
* numpy 1.26.4,
* torch  2.3.0,
* scipy  1.15.3,
* torchvision  0.18.0,
* torch_pruning  1.5.2", 
* tqdm  4.65.0", 
* timm,

> Note: Cuda contains proprietary modules and is itslef a dependancy of torch

## Project Structure

*   `src/pruner.py`: Contains the core pruning logic.
*   `src/scorers/`: Houses the metric used to quantify neuron impact.
*   `src/efficient_computers/`: Defines classes for accelerated analysis through pre-computation.
*   `src/data/`:  Contains data filtering classes.

## Getting Started


1.  Clone this repository:

    ```bash
    git clone https://github.com/ThalesGroup/C-SWAP
    cd c-swap
    ```


2.  Install Dependencies:

    ```bash
    pip install -e .
    ```

3.  Run the CIFAR-10 Demo:

    ```bash
    python examples/demo_cifar10.py
    ```

## Running on ImageNet-10

We provide a `demo_mobilenet.py` script demonstrating how to load the ImageNet dataset and run experiments with the models we tested on ImageNet for our paper, for licensing reasons we cannot provide the pre-trained networks and the imagenet dataset in the repository.


## License

This project is licensed under the Non Production License – see the [LICENSE](LICENSE) file for details.