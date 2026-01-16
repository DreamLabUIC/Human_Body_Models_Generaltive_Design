This repository contains the official implementation of a hybrid generative framework for anthropometrically plausible 3D human body modeling using a Variational Autoencoder (VAE), bidirectional anthropometric linkers, and a latent diffusion model.

The method is designed for small datasets of registered human body meshes and supports accurate mesh reconstruction, measurement-driven generation, and and diverse latent-space sampling with preserved topology.

Dataset Assumptions:
All meshes are registered and share identical topology.
Each mesh is stored as a .npz file containing vertices of shape (N, 3).
Anthropometric parameters are stored in a CSV file with one row per mesh.

Requirements:
Python ≥ 3.9
PyTorch ≥ 2.0
NumPy
SciPy
CUDA optional (CPU works due to small dataset size)