---
title: 'QuietZero: A Python Framework for Neural Architecture Search using Swarm Intelligence'
tags:
  - Python
  - PyTorch
  - neural architecture search
  - swarm intelligence
  - deep learning
  - optimization
authors:
  - name: Tashin Ahmed
    orcid: 0000-0001-9836-9313
    affiliation: 1
affiliations:
 - name: Independent Researcher
   index: 1
date: 5 March 2026
bibliography: paper.bib
---
# Summary

Neural Architecture Search (NAS) has become an essential mechanism for automating the design of machine learning models. `QuietZero` is a comprehensive Python library designed to automatically discover optimal neural network architectures by leveraging swarm intelligence algorithms. Utilizing a seamless PyTorch backend [@pytorch2019], the framework abstracts the complexities of distributed architecture evaluation and provides researchers with a unified API to access nine distinct nature-inspired optimization algorithms: Ant Colony Optimization (ACO) [@dorigo2004], Particle Swarm Optimization (PSO) [@kennedy1995], Artificial Bee Colony (ABC) [@karaboga2005], Grey Wolf Optimizer (GWO) [@mirjalili2014], Whale Optimization Algorithm (WOA) [@mirjalili2016], Cuckoo Search (CS) [@yang2009], Firefly Algorithm (FA) [@yang2008], Bat Algorithm (BA) [@yang2010], and Moth Flame Optimizer (MFO) [@mirjalili2015]. `QuietZero` enables researchers to efficiently navigate discrete, high-dimensional search spaces to generate performant neural network topologies.

# Statement of Need and Research Impact

Designing effective neural networks is notoriously resource-intensive, often relying on extensive human trial-and-error and domain expertise. While gradient-based NAS methods such as those by @zoph2018 and @real2019 are popular, heuristic-based swarm intelligence offers significant advantages for exploring non-differentiable search spaces and escaping local optima. Researchers in computational intelligence and evolutionary algorithms require robust, parallelized tools that integrate naturally with modern deep learning ecosystems to study these behaviors.

`QuietZero` addresses this need by providing a scalable, multi-GPU capable environment tailored for experimentation. While it builds upon the foundational concepts of DeepSwarm [@deepswarm2019], `QuietZero` substantially expands the methodological scope from a single algorithm to a comprehensive suite of nine optimizers. The software enables credible near-term significance by allowing researchers to conduct reproducible comparative benchmarks of different swarm behaviors on identical search spaces. Built-in TensorBoard integration allows for real-time tracking of architectural evolution, making it highly suitable for empirical research and educational demonstrations.

# Design Thinking and Architecture

The primary abstraction is the `BaseOptimizer` class, which establishes a uniform interface (`generate_topology()`, `update()`, and `is_finished()`) for all nine swarm algorithms. This architectural trade-off ensures that domain researchers can implement novel swarm algorithms or tweak existing heuristics without needing to interact with the underlying deep learning engine.

Furthermore, because NAS experiments are computationally expensive and long-running, the framework's state management was designed with explicit serialization in mind. The `get_state()` and `set_state()` abstractions ensure that the entire swarm's progress can be reliably checkpointed and resumed across distributed worker nodes.

# Empirical Evaluation

To demonstrate the effectiveness of the implemented swarm intelligence algorithms, we conducted benchmark experiments across three standard datasets: MNIST, Fashion-MNIST, and CIFAR-10. Figure 1 shows the accuracy comparison of different swarm algorithms on each dataset.

![Algorithm comparison across datasets](experiments/figures/mnist_comparison.png)
*Figure 1a: MNIST - Algorithm accuracy comparison*

![Algorithm comparison across datasets](experiments/figures/fashion_mnist_comparison.png)
*Figure 1b: Fashion-MNIST - Algorithm accuracy comparison*

![Algorithm comparison across datasets](experiments/figures/cifar10_comparison.png)
*Figure 1c: CIFAR-10 - Algorithm accuracy comparison*

The results demonstrate that all nine swarm algorithms are capable of discovering competitive neural network architectures, validating the framework's utility for comparative algorithm research in the NAS domain.

# Open-Source Practices

`QuietZero` was developed with a strong commitment to sustainable open-source software practices. The project provides a well-documented user-facing API and is distributed via PyPI with clearly versioned releases. To maintain a clean ecosystem, dependencies are thoughtfully managed through targeted installation groups (e.g., `quietzero[tensorboard]` and `quietzero[dev]`). The codebase is released under the permissive MIT license, incorporates comprehensive examples for standard datasets (MNIST, CIFAR-10), and maintains a transparent issue-tracking pathway on GitHub to foster ongoing community contributions and algorithmic extensions.

# AI Usage Disclosure

During the preparation of this submission, private generative AI was utilized to assist in structuring the initial draft and formatting the Markdown text in accordance with JOSS guidelines. The author comprehensively reviewed, edited, and validated all AI-assisted outputs. The author maintains full responsibility for the core software architecture, the problem framing, all technical claims, and the accuracy of this manuscript.

# Acknowledgements

`QuietZero` is an upgraded and expanded iteration inspired by the original DeepSwarm project created by Pattio.

# References
