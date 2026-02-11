"""NIfTI I/O module for loading medical imaging data."""

import logging
import nibabel as nib
import torch
import numpy as np
from pathlib import Path
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


def load_nifti(
    file_path: Path, label: Optional[int] = None, device: str = "cuda"
) -> torch.Tensor:
    """
    Load NIfTI file and extract physical coordinates.

    Args:
        file_path: Path to NIfTI file
        label: Label value to extract (None = all non-zero)
        device: Device to put tensor on

    Returns:
        Physical coordinates in mm, shape (N, 3)
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.debug(f"Loading {file_path.name}...")

    # Load NIfTI
    img = nib.load(str(file_path))
    data = img.get_fdata()
    spacing = np.array(img.header.get_zooms()[:3], dtype=np.float32)

    logger.debug(f"Data shape: {data.shape}, spacing: {spacing}")

    # Basic validation
    if data.size == 0:
        raise ValueError(f"Empty data in {file_path.name}")

    if np.any(np.isnan(data)):
        raise ValueError(f"Data contains NaN values in {file_path.name}")

    if np.any(np.isinf(data)):
        raise ValueError(f"Data contains infinite values in {file_path.name}")

    if np.any(spacing <= 0):
        raise ValueError(f"Invalid spacing (must be positive): {spacing}")

    # Handle 4D data
    if data.ndim == 4:
        data = data[..., 0]

    # Extract mask
    if label is not None:
        mask = data == label
    else:
        mask = data != 0

    # Get voxel coordinates
    coords = np.argwhere(mask).astype(np.float32)

    if len(coords) == 0:
        raise ValueError(f"Empty mask: no voxels found in {file_path.name}")

    # Transform to physical space
    physical_coords = coords * spacing

    logger.debug(f"Extracted {len(coords):,} voxels from {file_path.name}")

    return torch.from_numpy(physical_coords).to(device)


def load_mask_pair(
    laa_path: Path,
    pa_path: Path,
    laa_label: Optional[int] = None,
    pa_label: Optional[int] = None,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Load LAA and PA masks and extract physical coordinates.

    Args:
        laa_path: Path to LAA mask
        pa_path: Path to PA mask
        laa_label: LAA label value (None = all non-zero)
        pa_label: PA label value (None = all non-zero)
        device: Device to put tensors on

    Returns:
        Tuple of (laa_coords, pa_coords) in mm
    """
    laa_coords = load_nifti(laa_path, laa_label, device)
    pa_coords = load_nifti(pa_path, pa_label, device)

    return laa_coords, pa_coords
