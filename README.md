# LAA-PA Distance Calculation

GPU-accelerated pipeline for calculating minimum distance between Left Atrial Appendage (LAA) and Pulmonary Artery (PA) using PyTorch.

## Quick Start

```bash
# Install dependencies
uv sync

# Run pipeline
uv run python src/main.py
# Output: Minimum LAA-PA distance: 2.4367 mm

# Run tests
uv run pytest tests/ -v
# 32/32 tests passing
```

## Features

- GPU-accelerated with CUDA (automatic CPU fallback)
- Memory-efficient chunked processing
- Physical coordinate transformation (voxel → mm)
- Input validation (NaN/Inf/empty data detection)
- ~200 lines of clean code

## Structure

```
src/
├── config.py          # Configuration
├── distance_calc.py   # GPU distance calculation
├── nifti_io.py       # NIfTI I/O with validation
└── main.py           # Pipeline entry point

tests/                 # 32 passing tests
ts_data/              # Test NIfTI files
```

## Results

- **Distance**: 2.4367 mm
- **Validation**: 3.7% difference from 3D Slicer (2.3495 mm)
- **Performance**: 0.2s on GPU, ~2s on CPU

## Requirements

- Python ≥ 3.11
- PyTorch 2.5.1+cu121
- nibabel ≥ 5.3.3

## License

MIT
