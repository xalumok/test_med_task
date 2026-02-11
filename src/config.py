"""Simple configuration for the pipeline."""

from pathlib import Path
from typing import Optional
import torch


class Config:
    """Pipeline configuration."""

    def __init__(
        self,
        data_dir: Path = Path("ts_data"),
        laa_filename: str = "atrial_appendage_left.nii",
        pa_filename: str = "pulmonary_artery.nii",
        laa_label: Optional[int] = None,
        pa_label: Optional[int] = None,
        chunk_size: int = 10_000,
        use_cuda: bool = True,
    ):
        self.data_dir = data_dir
        self.laa_filename = laa_filename
        self.pa_filename = pa_filename
        self.laa_label = laa_label
        self.pa_label = pa_label
        self.chunk_size = chunk_size
        self.use_cuda = use_cuda

    @property
    def laa_path(self) -> Path:
        path = self.data_dir / self.laa_filename
        if not path.exists():
            raise FileNotFoundError(f"LAA file not found: {path}")
        return path

    @property
    def pa_path(self) -> Path:
        path = self.data_dir / self.pa_filename
        if not path.exists():
            raise FileNotFoundError(f"PA file not found: {path}")
        return path

    @property
    def device(self) -> str:
        if self.use_cuda and torch.cuda.is_available():
            return "cuda"
        return "cpu"
