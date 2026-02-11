"""Tests for basic validation."""

import pytest
import numpy as np
import nibabel as nib
from pathlib import Path
import tempfile

from src.nifti_io import load_nifti


class TestBasicValidation:
    """Test basic validation checks."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def create_test_nifti(self, data: np.ndarray, spacing: tuple, filepath: Path):
        """Helper to create test NIfTI file."""
        affine = np.diag([*spacing, 1.0])
        img = nib.Nifti1Image(data, affine)
        nib.save(img, str(filepath))

    def test_valid_nifti_loads(self):
        """Test that valid NIfTI files load successfully."""
        data_dir = Path(__file__).parent.parent / "ts_data"
        laa_path = data_dir / "atrial_appendage_left.nii"

        # Should not raise
        coords = load_nifti(laa_path, device="cpu")
        assert coords.shape[0] > 0

    def test_empty_data_rejected(self, temp_dir):
        """Test that empty data is rejected."""
        data = np.zeros((10, 10, 10))
        filepath = temp_dir / "empty.nii"
        self.create_test_nifti(data, (1.0, 1.0, 1.0), filepath)

        with pytest.raises(ValueError, match="Empty mask"):
            load_nifti(filepath, device="cpu")

    def test_nan_values_rejected(self, temp_dir):
        """Test that NaN values are rejected."""
        data = np.ones((10, 10, 10))
        data[5, 5, 5] = np.nan
        filepath = temp_dir / "nan.nii"
        self.create_test_nifti(data, (1.0, 1.0, 1.0), filepath)

        with pytest.raises(ValueError, match="NaN"):
            load_nifti(filepath, device="cpu")

    def test_inf_values_rejected(self, temp_dir):
        """Test that infinite values are rejected."""
        data = np.ones((10, 10, 10))
        data[5, 5, 5] = np.inf
        filepath = temp_dir / "inf.nii"
        self.create_test_nifti(data, (1.0, 1.0, 1.0), filepath)

        with pytest.raises(ValueError, match="infinite"):
            load_nifti(filepath, device="cpu")

    def test_file_not_found(self):
        """Test that missing files raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_nifti(Path("nonexistent.nii"), device="cpu")

    def test_label_filtering(self):
        """Test that label filtering works."""
        data_dir = Path(__file__).parent.parent / "ts_data"
        laa_path = data_dir / "atrial_appendage_left.nii"

        # Load with non-existent label should give empty result
        with pytest.raises(ValueError, match="Empty mask"):
            load_nifti(laa_path, label=9999, device="cpu")


class TestConfigValidation:
    """Test configuration validation."""

    def test_config_checks_laa_file_exists(self):
        """Test that Config validates LAA file exists."""
        from src.config import Config

        config = Config(laa_filename="missing.nii")
        with pytest.raises(FileNotFoundError, match="LAA"):
            _ = config.laa_path

    def test_config_checks_pa_file_exists(self):
        """Test that Config validates PA file exists."""
        from src.config import Config

        config = Config(pa_filename="missing.nii")
        with pytest.raises(FileNotFoundError, match="PA"):
            _ = config.pa_path

    def test_config_with_valid_files(self):
        """Test that Config works with valid files."""
        from src.config import Config

        config = Config()
        assert config.laa_path.exists()
        assert config.pa_path.exists()
        assert config.device in ["cuda", "cpu"]
