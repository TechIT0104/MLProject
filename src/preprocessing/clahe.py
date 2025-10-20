"""
CLAHE (Contrast Limited Adaptive Histogram Equalization) implementation.

Enhances local contrast in images, particularly useful for:
- Low-light conditions (night driving)
- Shadowed regions
- Varying illumination conditions
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    apply_to_rgb: bool = False
) -> np.ndarray:
    """
    Apply CLAHE to enhance local contrast.
    
    Args:
        image: Input image (BGR or grayscale)
        clip_limit: Threshold for contrast limiting (higher = more contrast)
        tile_grid_size: Size of grid for histogram equalization
        apply_to_rgb: If True, apply to RGB channels; else convert to LAB
        
    Returns:
        Enhanced image in original color space
    """
    if image is None or image.size == 0:
        raise ValueError("Invalid input image")
    
    # Create CLAHE object
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    
    # Handle different image types
    if len(image.shape) == 2:
        # Grayscale image
        return clahe.apply(image)
    
    elif len(image.shape) == 3:
        if apply_to_rgb:
            # Apply to each RGB channel independently
            channels = cv2.split(image)
            channels = [clahe.apply(ch) for ch in channels]
            return cv2.merge(channels)
        else:
            # Convert to LAB color space (better for CLAHE)
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel only
            l = clahe.apply(l)
            
            # Merge and convert back
            lab = cv2.merge([l, a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")


class CLAHEProcessor:
    """
    CLAHE processor with caching and batch processing support.
    """
    
    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8),
        apply_to_rgb: bool = False,
        adaptive_clip_limit: bool = False
    ):
        """
        Initialize CLAHE processor.
        
        Args:
            clip_limit: Threshold for contrast limiting
            tile_grid_size: Size of grid for histogram equalization
            apply_to_rgb: If True, apply to RGB channels
            adaptive_clip_limit: Automatically adjust clip limit based on image stats
        """
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.apply_to_rgb = apply_to_rgb
        self.adaptive_clip_limit = adaptive_clip_limit
        
        self.clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=tile_grid_size
        )
        
        logger.info(
            f"Initialized CLAHEProcessor with clip_limit={clip_limit}, "
            f"tile_grid_size={tile_grid_size}"
        )
    
    def _estimate_clip_limit(self, image: np.ndarray) -> float:
        """
        Estimate optimal clip limit based on image statistics.
        
        Args:
            image: Input image
            
        Returns:
            Estimated clip limit
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate histogram statistics
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()
        
        # Estimate clip limit based on histogram uniformity
        uniformity = np.std(hist)
        
        # Low uniformity (uniform histogram) -> lower clip limit
        # High uniformity (concentrated histogram) -> higher clip limit
        clip_limit = 1.0 + uniformity * 10.0
        clip_limit = np.clip(clip_limit, 1.0, 4.0)
        
        return clip_limit
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """
        Process a single image.
        
        Args:
            image: Input image
            
        Returns:
            Enhanced image
        """
        if self.adaptive_clip_limit:
            clip_limit = self._estimate_clip_limit(image)
            self.clahe.setClipLimit(clip_limit)
        
        return apply_clahe(
            image,
            clip_limit=self.clip_limit,
            tile_grid_size=self.tile_grid_size,
            apply_to_rgb=self.apply_to_rgb
        )
    
    def process_batch(self, images: list) -> list:
        """
        Process a batch of images.
        
        Args:
            images: List of input images
            
        Returns:
            List of enhanced images
        """
        return [self.process(img) for img in images]
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Allow using processor as a callable."""
        return self.process(image)


def compare_clahe_settings(
    image: np.ndarray,
    clip_limits: list = [1.0, 2.0, 3.0, 4.0],
    tile_sizes: list = [(4, 4), (8, 8), (16, 16)]
) -> dict:
    """
    Compare different CLAHE settings for visualization.
    
    Args:
        image: Input image
        clip_limits: List of clip limits to try
        tile_sizes: List of tile grid sizes to try
        
    Returns:
        Dictionary of setting -> processed image
    """
    results = {"original": image.copy()}
    
    for clip in clip_limits:
        for tile_size in tile_sizes:
            key = f"clip_{clip}_tile_{tile_size[0]}x{tile_size[1]}"
            results[key] = apply_clahe(
                image,
                clip_limit=clip,
                tile_grid_size=tile_size
            )
    
    return results


# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python clahe.py <image_path>")
        sys.exit(1)
    
    # Load image
    img = cv2.imread(sys.argv[1])
    if img is None:
        print(f"Failed to load image: {sys.argv[1]}")
        sys.exit(1)
    
    # Apply CLAHE
    processor = CLAHEProcessor(clip_limit=2.0, tile_grid_size=(8, 8))
    enhanced = processor(img)
    
    # Display results
    cv2.imshow("Original", img)
    cv2.imshow("CLAHE Enhanced", enhanced)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save result
    output_path = sys.argv[1].replace(".", "_clahe.")
    cv2.imwrite(output_path, enhanced)
    print(f"Saved enhanced image to: {output_path}")
