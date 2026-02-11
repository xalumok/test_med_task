"""
Unit tests for geometry operations (voxel transformation and distance calculation).
"""

import pytest
import torch
import numpy as np


class TestVoxelTransformation:
    """Test voxel-to-physical coordinate transformations."""

    def test_voxel_to_physical_simple(self):
        """Verify that voxel indices are correctly transformed to physical coordinates."""
        # Given: voxel index [10, 20, 30] and spacing [1.5, 1.5, 2.0]
        voxel_coords = torch.tensor([[10, 20, 30]], dtype=torch.float32)
        spacing = torch.tensor([1.5, 1.5, 2.0], dtype=torch.float32)

        # When: transforming to physical coordinates
        physical_coords = voxel_coords * spacing

        # Then: should get [15.0, 30.0, 60.0] mm
        expected = torch.tensor([[15.0, 30.0, 60.0]], dtype=torch.float32)
        torch.testing.assert_close(physical_coords, expected)

    def test_voxel_to_physical_multiple_points(self):
        """Test transformation of multiple voxel coordinates."""
        voxel_coords = torch.tensor(
            [[0, 0, 0], [10, 20, 30], [5, 10, 15]], dtype=torch.float32
        )
        spacing = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float32)

        physical_coords = voxel_coords * spacing

        expected = torch.tensor(
            [[0.0, 0.0, 0.0], [20.0, 40.0, 60.0], [10.0, 20.0, 30.0]],
            dtype=torch.float32,
        )
        torch.testing.assert_close(physical_coords, expected)

    def test_anisotropic_spacing(self):
        """Test with anisotropic voxel spacing (different in each dimension)."""
        voxel_coords = torch.tensor([[1, 2, 3]], dtype=torch.float32)
        spacing = torch.tensor([0.5, 1.0, 2.5], dtype=torch.float32)

        physical_coords = voxel_coords * spacing

        expected = torch.tensor([[0.5, 2.0, 7.5]], dtype=torch.float32)
        torch.testing.assert_close(physical_coords, expected)


class TestMinimumDistance:
    """Test minimum distance calculation logic."""

    def test_two_cubes_fixed_distance(self):
        """Test minimum distance between two synthetic point clouds."""
        # Create two cubes: one at origin, one at [5, 0, 0]
        cube1 = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )

        cube2 = torch.tensor(
            [[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0], [5.0, 0.0, 1.0]],
            dtype=torch.float32,
        )

        # Calculate pairwise distances
        distances = torch.cdist(cube1, cube2)
        min_distance = distances.min().item()

        # The closest points are [1, 0, 0] and [5, 0, 0], distance = 4.0
        assert abs(min_distance - 4.0) < 1e-5

    def test_minimum_distance_exact(self):
        """Test with known exact distance."""
        points1 = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
        points2 = torch.tensor([[3.0, 4.0, 0.0]], dtype=torch.float32)

        distances = torch.cdist(points1, points2)
        min_distance = distances.min().item()

        # Euclidean distance = sqrt(3^2 + 4^2) = 5.0
        assert abs(min_distance - 5.0) < 1e-5

    def test_overlapping_points(self):
        """Test distance when structures touch (distance = 0)."""
        points1 = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32)
        points2 = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32)

        distances = torch.cdist(points1, points2)
        min_distance = distances.min().item()

        assert abs(min_distance - 0.0) < 1e-5

    def test_chunked_distance_calculation(self):
        """Test that chunked calculation gives same result as full calculation."""
        # Create two larger point clouds
        torch.manual_seed(42)
        points1 = torch.rand(100, 3, dtype=torch.float32) * 10
        points2 = torch.rand(100, 3, dtype=torch.float32) * 10 + 20  # Offset by 20

        # Full calculation
        full_distances = torch.cdist(points1, points2)
        full_min = full_distances.min().item()

        # Chunked calculation
        chunk_size = 25
        chunked_min = float("inf")
        for chunk in points1.split(chunk_size):
            chunk_distances = torch.cdist(chunk, points2)
            chunked_min = min(chunked_min, chunk_distances.min().item())

        # Should be identical
        assert abs(full_min - chunked_min) < 1e-5


class TestGPUAvailability:
    """Test GPU availability and tensor operations on CUDA."""

    def test_cuda_available(self):
        """Check if CUDA is available."""
        # This test will pass if CUDA is available, skip otherwise
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        assert torch.cuda.is_available()

    def test_tensor_to_cuda(self):
        """Test that tensors can be moved to CUDA device."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        cuda_tensor = tensor.to("cuda")

        assert cuda_tensor.is_cuda
        assert cuda_tensor.device.type == "cuda"

    def test_distance_calculation_on_gpu(self):
        """Test that distance calculation works on GPU."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        points1 = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32).to("cuda")
        points2 = torch.tensor([[3.0, 4.0, 0.0]], dtype=torch.float32).to("cuda")

        distances = torch.cdist(points1, points2)
        min_distance = distances.min().item()

        assert abs(min_distance - 5.0) < 1e-5
        assert distances.is_cuda
