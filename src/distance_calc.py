"""
GPU-accelerated distance calculation module.

This module provides functions to calculate the minimum distance between
two 3D point clouds using PyTorch with CUDA acceleration and chunked
processing to avoid OOM errors.
"""

import torch
import logging

logger = logging.getLogger(__name__)


def calculate_minimum_distance(
    coords1: torch.Tensor,
    coords2: torch.Tensor,
    device: str = "cuda",
    chunk_size: int = 10000,
) -> float:
    """
    Calculate the minimum distance between two point clouds using chunked processing.

    Args:
        coords1: First point cloud, shape (N, 3) in physical coordinates (mm)
        coords2: Second point cloud, shape (M, 3) in physical coordinates (mm)
        device: Device to use for computation ('cuda' or 'cpu')
        chunk_size: Number of points to process in each chunk to avoid OOM

    Returns:
        Minimum distance in millimeters

    Raises:
        ValueError: If inputs are invalid
        RuntimeError: If CUDA is requested but not available
    """
    # Validate inputs
    if coords1.shape[0] == 0 or coords2.shape[0] == 0:
        raise ValueError(
            "Cannot calculate distance: one or both point clouds are empty"
        )

    if coords1.shape[1] != 3 or coords2.shape[1] != 3:
        raise ValueError(
            f"Expected 3D coordinates, got shapes {coords1.shape} and {coords2.shape}"
        )

    # Check device availability
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available, falling back to CPU")
        device = "cpu"

    logger.info(
        f"Calculating distance between {coords1.shape[0]} and {coords2.shape[0]} points on {device}"
    )

    # Move data to device
    coords1 = coords1.to(device)
    coords2 = coords2.to(device)

    # Chunked distance calculation to prevent OOM
    min_distance = float("inf")

    chunks = coords1.split(chunk_size)
    total_chunks = len(chunks)

    # Use no_grad to prevent gradient tracking and reduce memory usage
    with torch.no_grad():
        for i, chunk in enumerate(chunks, 1):
            if i % 10 == 0 or i == total_chunks:
                logger.debug(f"Processing chunk {i}/{total_chunks}")

            # Calculate pairwise distances for this chunk
            distances = torch.cdist(chunk, coords2)

            # Update minimum
            chunk_min = distances.min().item()
            min_distance = min(min_distance, chunk_min)

            # Memory cleanup happens automatically on scope exit

    logger.info(f"Minimum distance found: {min_distance:.4f} mm")

    return min_distance


def get_device(prefer_cuda: bool = True) -> str:
    """
    Get the appropriate device for computation.

    Args:
        prefer_cuda: Whether to prefer CUDA if available

    Returns:
        Device string ('cuda' or 'cpu')
    """
    if prefer_cuda and torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"Using CUDA device: {gpu_name}")
    else:
        device = "cpu"
        if prefer_cuda:
            logger.warning("CUDA not available, using CPU")
        else:
            logger.info("Using CPU")

    return device
