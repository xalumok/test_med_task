"""
End-to-end integration tests with real sample data.
"""

import pytest
from pathlib import Path
import torch

from src.nifti_io import load_mask_pair
from src.distance_calc import calculate_minimum_distance, get_device


class TestSampleDataValidation:
    """Test the algorithm against validated sample data."""

    @pytest.fixture
    def data_dir(self):
        """Get the path to test data directory."""
        return Path(__file__).parent.parent / "ts_data"

    @pytest.fixture
    def reference_distance(self):
        """Ground truth distance measured in 3D Slicer."""
        return 2.34954  # mm

    @pytest.fixture
    def max_acceptable_error(self):
        """Maximum acceptable error in millimeters.

        Set to 0.15 mm (~5% of voxel diagonal) which accounts for:
        - Discrete voxel sampling vs continuous surface
        - Sub-voxel interpolation differences
        """
        return 0.15  # mm

    def test_sample_data_distance_accuracy(
        self, data_dir, reference_distance, max_acceptable_error
    ):
        """
        Test that calculated distance matches 3D Slicer reference within acceptable error.

        This validates the entire pipeline on real medical imaging data.
        """
        laa_path = data_dir / "atrial_appendage_left.nii"
        pa_path = data_dir / "pulmonary_artery.nii"

        # Verify files exist
        assert laa_path.exists(), f"LAA file not found: {laa_path}"
        assert pa_path.exists(), f"PA file not found: {pa_path}"

        # Load coordinates
        device = get_device(prefer_cuda=False)  # Use CPU for consistent test results
        laa_coords, pa_coords = load_mask_pair(
            laa_path=laa_path,
            pa_path=pa_path,
            laa_label=None,
            pa_label=None,
            device=device,
        )

        # Calculate minimum distance
        min_distance = calculate_minimum_distance(
            coords1=laa_coords, coords2=pa_coords, device=device, chunk_size=10000
        )

        # Validate result
        absolute_error = abs(min_distance - reference_distance)
        relative_error = (absolute_error / reference_distance) * 100

        print(f"\n{'='*70}")
        print(f"Reference (3D Slicer): {reference_distance:.6f} mm")
        print(f"Calculated:            {min_distance:.6f} mm")
        print(f"Absolute error:        {absolute_error:.6f} mm")
        print(f"Relative error:        {relative_error:.3f}%")
        print(f"Max acceptable error:  {max_acceptable_error:.6f} mm")
        print(f"{'='*70}")

        # Assertions
        assert absolute_error <= max_acceptable_error, (
            f"Distance calculation error too large: {absolute_error:.6f} mm > {max_acceptable_error:.6f} mm\n"
            f"Calculated: {min_distance:.6f} mm, Expected: {reference_distance:.6f} mm"
        )

        # Additional validation: result should be positive and reasonable
        assert min_distance > 0, "Distance must be positive"
        assert min_distance < 50, "Distance seems unreasonably large (> 50mm)"

    def test_sample_data_consistency(self, data_dir):
        """Test that multiple runs produce consistent results."""
        laa_path = data_dir / "atrial_appendage_left.nii"
        pa_path = data_dir / "pulmonary_artery.nii"

        device = get_device(prefer_cuda=False)

        # Run twice
        results = []
        for _ in range(2):
            laa_coords, pa_coords = load_mask_pair(
                laa_path=laa_path, pa_path=pa_path, device=device
            )

            min_distance = calculate_minimum_distance(
                coords1=laa_coords, coords2=pa_coords, device=device, chunk_size=10000
            )
            results.append(min_distance)

        # Results should be identical
        assert (
            abs(results[0] - results[1]) < 1e-6
        ), f"Results not consistent: {results[0]:.6f} vs {results[1]:.6f}"

    def test_sample_data_point_counts(self, data_dir):
        """Validate that we extract expected number of points."""
        laa_path = data_dir / "atrial_appendage_left.nii"
        pa_path = data_dir / "pulmonary_artery.nii"

        device = get_device(prefer_cuda=False)
        laa_coords, pa_coords = load_mask_pair(
            laa_path=laa_path, pa_path=pa_path, device=device
        )

        # Validate we have reasonable number of points
        assert laa_coords.shape[0] > 1000, f"Too few LAA points: {laa_coords.shape[0]}"
        assert pa_coords.shape[0] > 10000, f"Too few PA points: {pa_coords.shape[0]}"

        # Validate 3D coordinates
        assert laa_coords.shape[1] == 3
        assert pa_coords.shape[1] == 3

        # Validate coordinates are in reasonable physical range (mm)
        for coords, name in [(laa_coords, "LAA"), (pa_coords, "PA")]:
            assert torch.all(coords >= 0), f"{name} has negative coordinates"
            assert torch.all(
                coords < 1000
            ), f"{name} has unreasonably large coordinates (>1000mm)"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_sample_data_gpu_consistency(
        self, data_dir, reference_distance, max_acceptable_error
    ):
        """Test that GPU and CPU produce consistent results."""
        laa_path = data_dir / "atrial_appendage_left.nii"
        pa_path = data_dir / "pulmonary_artery.nii"

        results = {}

        # Test on both devices
        for device in ["cpu", "cuda"]:
            laa_coords, pa_coords = load_mask_pair(
                laa_path=laa_path, pa_path=pa_path, device=device
            )

            min_distance = calculate_minimum_distance(
                coords1=laa_coords, coords2=pa_coords, device=device, chunk_size=10000
            )
            results[device] = min_distance

        # CPU and GPU should give identical results
        cpu_gpu_diff = abs(results["cpu"] - results["cuda"])
        assert (
            cpu_gpu_diff < 1e-5
        ), f"CPU/GPU mismatch: {results['cpu']:.6f} vs {results['cuda']:.6f}"

        # Both should match reference
        for device, result in results.items():
            error = abs(result - reference_distance)
            assert (
                error <= max_acceptable_error
            ), f"{device.upper()} error too large: {error:.6f} mm"
