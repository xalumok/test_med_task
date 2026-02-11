"""Main pipeline for calculating LAA-PA minimum distance."""

import logging
import time
from pathlib import Path
from config import Config
from distance_calc import calculate_minimum_distance
from nifti_io import load_mask_pair


def setup_logging():
    """Configure logging with file and console handlers."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    # Clear any existing handlers
    root = logging.getLogger()
    if root.handlers:
        for handler in root.handlers:
            root.removeHandler(handler)

    # Create formatters
    file_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_formatter = logging.Formatter("%(levelname)s: %(message)s")

    # File handler - detailed logging
    file_handler = logging.FileHandler(
        log_dir / "pipeline.log", mode="a", encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_formatter)

    # Console handler - user-friendly output
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)
    # Set UTF-8 encoding for Windows console
    try:
        console_handler.stream.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass  # Fallback for older Python or environments without reconfigure

    # Configure root logger
    root.setLevel(logging.DEBUG)
    root.addHandler(file_handler)
    root.addHandler(console_handler)


logger = logging.getLogger(__name__)


def run_pipeline(config: Config) -> float:
    """
    Calculate minimum distance between LAA and PA.

    Args:
        config: Pipeline configuration

    Returns:
        Minimum distance in mm
    """
    logger.info("=" * 50)
    logger.info("Starting LAA-PA distance calculation pipeline")
    logger.info(f"Device: {config.device}")
    logger.info(f"LAA file: {config.laa_path.name}")
    logger.info(f"PA file: {config.pa_path.name}")
    logger.info(f"Chunk size: {config.chunk_size:,}")
    logger.info("=" * 50)

    # Load masks
    logger.info("Loading NIfTI files...")
    t0 = time.perf_counter()
    laa_coords, pa_coords = load_mask_pair(
        laa_path=config.laa_path,
        pa_path=config.pa_path,
        laa_label=config.laa_label,
        pa_label=config.pa_label,
        device=config.device,
    )
    t_load = time.perf_counter() - t0
    logger.info(
        f"Loaded {laa_coords.shape[0]:,} LAA points and {pa_coords.shape[0]:,} PA points"
    )
    logger.info(f"Loading completed in {t_load:.3f}s")

    # Calculate distance
    logger.info("Calculating minimum distance...")
    t0 = time.perf_counter()
    distance = calculate_minimum_distance(
        coords1=laa_coords,
        coords2=pa_coords,
        device=config.device,
        chunk_size=config.chunk_size,
    )
    t_calc = time.perf_counter() - t0
    logger.info(f"Distance calculation completed in {t_calc:.3f}s")

    return distance


def main():
    """Main entry point."""
    setup_logging()
    start_time = time.perf_counter()

    try:
        logger.info("Initializing configuration...")
        config = Config()

        distance = run_pipeline(config)

        total_time = time.perf_counter() - start_time
        logger.info("=" * 50)
        logger.info("[SUCCESS] Pipeline completed successfully")
        logger.info(f"Result: Minimum LAA-PA distance = {distance:.4f} mm")
        logger.info(f"Total execution time: {total_time:.3f}s")
        logger.info("=" * 50)
        return 0

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        logger.debug("Stack trace:", exc_info=True)
        return 1

    except ValueError as e:
        logger.error(f"Validation error: {e}")
        logger.debug("Stack trace:", exc_info=True)
        return 2

    except RuntimeError as e:
        logger.error(f"CUDA runtime error: {e}")
        logger.debug("Stack trace:", exc_info=True)
        return 3

    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        logger.error("Stack trace:", exc_info=True)
        return 4


if __name__ == "__main__":
    main()
