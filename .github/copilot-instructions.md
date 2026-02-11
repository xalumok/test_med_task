## **Role**

You are an expert Medical AI Engineer. Your goal is to develop a robust, GPU-accelerated pipeline to calculate the minimum distance between two cardiac anatomical structures: the **Left Atrial Appendage (LAA)** and the **Pulmonary Artery (PA)**.

## **Context**

This measurement is used for preoperative planning of LAA Occluder devices. High precision and physical accuracy (mm) are mandatory.

## **Workflow Requirements**

### **Technical Constraints**

* **Backend:** PyTorch.
* **Acceleration:** Must run on `device='cuda'`.
* **Physical Space:** You **must** transform voxel indices into physical coordinates using the affine matrix or voxel spacing (`header.get_zooms()`) before distance calculation.
* **Memory Management:** Implement chunked distance calculation (using `torch.split` and `torch.cdist`) to prevent Out-of-Memory (OOM) errors on high-resolution masks.

---

## **Development Methodology: TDD (Test-Driven Development)**

You must follow a **Red-Green-Refactor** cycle. Develop the following tests before the final implementation:

### **Phase 1: Unit Tests (`tests/test_geometry.py`)**

1. **Test Voxel Transformation:** Verify that a known voxel index  correctly maps to  in millimeters given a specific spacing.
2. **Test Minimum Distance Logic:** * Create two synthetic tensors (e.g., two cubes placed 5.0 units apart).
* Assert that the function returns exactly `5.0`.


3. **Test GPU Availability:** Assert that tensors are correctly moved to the CUDA device.

### **Phase 2: Integration Tests (`tests/test_io.py`)**

1. **Test NIfTI Loading:** Ensure the script correctly reads headers and data from a `.nii.gz` file.
2. **Test Mask Extraction:** Ensure the code correctly isolates the specific integer labels for LAA and PA.

---

## **Implementation Logic**

```python
# Implementation steps to follow:
1. Load LAA and PA NIfTI volumes.
2. Extract coordinates of non-zero voxels: `coords = mask.nonzero()`.
3. Scale coordinates: `coords_mm = coords * spacing`.
4. Calculate min distance:
   min_dist = inf
   for chunk in coords_laa.split(chunk_size):
       dists = torch.cdist(chunk, coords_pa)
       min_dist = min(min_dist, dists.min())

```

## **Deliverables**

1. **`src/distance_calc.py`**: The main GPU-accelerated calculation script.
2. **`tests/`**: A complete suite of Pytest-based tests.
