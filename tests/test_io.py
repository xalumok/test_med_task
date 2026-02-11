"""
Integration tests for NIfTI I/O operations.
"""

import pytest
import nibabel as nib
import torch
import numpy as np
from pathlib import Path


class TestNIfTILoading:
    """Test NIfTI file loading operations."""

    @pytest.fixture
    def data_dir(self):
        """Get the path to test data directory."""
        return Path(__file__).parent.parent / "ts_data"

    def test_load_nifti_file_exists(self, data_dir):
        """Test that NIfTI files can be loaded."""
        laa_path = data_dir / "atrial_appendage_left.nii"
        assert laa_path.exists(), f"Test data file not found: {laa_path}"

        # Load the file
        img = nib.load(str(laa_path))
        assert img is not None

    def test_nifti_header_extraction(self, data_dir):
        """Test extracting header information from NIfTI."""
        laa_path = data_dir / "atrial_appendage_left.nii"
        img = nib.load(str(laa_path))

        # Get spacing (zooms)
        spacing = img.header.get_zooms()
        assert len(spacing) >= 3
        assert all(s > 0 for s in spacing[:3])

    def test_nifti_data_extraction(self, data_dir):
        """Test extracting data array from NIfTI."""
        laa_path = data_dir / "atrial_appendage_left.nii"
        img = nib.load(str(laa_path))

        # Get data as numpy array
        data = img.get_fdata()
        assert isinstance(data, np.ndarray)
        assert data.ndim == 3 or data.ndim == 4

    def test_affine_matrix_available(self, data_dir):
        """Test that affine transformation matrix is available."""
        laa_path = data_dir / "atrial_appendage_left.nii"
        img = nib.load(str(laa_path))

        affine = img.affine
        assert affine is not None
        assert affine.shape == (4, 4)

    def test_load_multiple_files(self, data_dir):
        """Test loading both LAA and PA files."""
        laa_path = data_dir / "atrial_appendage_left.nii"
        pa_path = data_dir / "pulmonary_artery.nii"

        laa_img = nib.load(str(laa_path))
        pa_img = nib.load(str(pa_path))

        assert laa_img is not None
        assert pa_img is not None


class TestMaskExtraction:
    """Test mask extraction and coordinate extraction."""

    @pytest.fixture
    def data_dir(self):
        """Get the path to test data directory."""
        return Path(__file__).parent.parent / "ts_data"

    def test_extract_nonzero_voxels(self, data_dir):
        """Test extracting non-zero voxel coordinates."""
        laa_path = data_dir / "atrial_appendage_left.nii"
        img = nib.load(str(laa_path))
        data = img.get_fdata()

        # Convert to tensor and get non-zero coordinates
        tensor_data = torch.from_numpy(data).float()
        nonzero_coords = tensor_data.nonzero()

        # Should have some non-zero voxels
        assert nonzero_coords.shape[0] > 0
        # Should have 3 columns (x, y, z)
        assert nonzero_coords.shape[1] == 3 or nonzero_coords.shape[1] == 4

    def test_mask_specific_label(self):
        """Test extracting voxels with a specific label value."""
        # Create synthetic mask with different labels
        mask = np.zeros((10, 10, 10), dtype=np.float32)
        mask[2:5, 2:5, 2:5] = 1.0  # Label 1
        mask[7:9, 7:9, 7:9] = 2.0  # Label 2

        # Extract only label 1
        tensor_mask = torch.from_numpy(mask)
        label_1_coords = (tensor_mask == 1.0).nonzero()

        # Should have 3^3 = 27 voxels with label 1
        assert label_1_coords.shape[0] == 27

    def test_coordinate_scaling(self, data_dir):
        """Test that coordinates are properly scaled by spacing."""
        laa_path = data_dir / "atrial_appendage_left.nii"
        img = nib.load(str(laa_path))
        data = img.get_fdata()
        spacing = torch.tensor(img.header.get_zooms()[:3], dtype=torch.float32)

        # Get voxel coordinates
        tensor_data = torch.from_numpy(data).float()
        voxel_coords = tensor_data.nonzero().float()

        # Scale to physical coordinates
        if voxel_coords.shape[1] == 4:  # 4D data
            voxel_coords = voxel_coords[:, :3]

        physical_coords = voxel_coords * spacing

        # Physical coordinates should be scaled versions of voxel coordinates
        assert physical_coords.shape == voxel_coords.shape
        # All values should be larger (assuming spacing > 1)
        if torch.all(spacing > 1.0):
            assert torch.all(physical_coords >= voxel_coords)

    def test_empty_mask_handling(self):
        """Test handling of empty masks (no non-zero voxels)."""
        # Create empty mask
        mask = np.zeros((10, 10, 10), dtype=np.float32)
        tensor_mask = torch.from_numpy(mask)

        nonzero_coords = tensor_mask.nonzero()

        # Should return empty tensor
        assert nonzero_coords.shape[0] == 0
