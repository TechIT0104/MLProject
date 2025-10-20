"""
Deblurring implementations for motion blur and defocus blur.

Provides multiple deblurring algorithms:
- Wiener filtering (fast, moderate quality)
- Lucy-Richardson deconvolution (slower, better quality)
- Blind deconvolution (experimental)
"""

import cv2
import numpy as np
from scipy.signal import convolve2d
from scipy.ndimage import gaussian_filter
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def estimate_motion_blur_kernel(
    angle: float,
    length: int
) -> np.ndarray:
    """
    Create a motion blur kernel.
    
    Args:
        angle: Angle of motion in degrees
        length: Length of motion blur
        
    Returns:
        Motion blur kernel
    """
    kernel = np.zeros((length, length))
    center = length // 2
    
    # Calculate end point based on angle
    angle_rad = np.deg2rad(angle)
    x_offset = int(center * np.cos(angle_rad))
    y_offset = int(center * np.sin(angle_rad))
    
    # Draw line in kernel
    cv2.line(
        kernel,
        (center - x_offset, center - y_offset),
        (center + x_offset, center + y_offset),
        1.0,
        1
    )
    
    # Normalize
    kernel /= kernel.sum()
    
    return kernel


def wiener_deblur(
    image: np.ndarray,
    kernel: Optional[np.ndarray] = None,
    kernel_size: int = 15,
    angle: float = 0,
    noise_variance: float = 0.01
) -> np.ndarray:
    """
    Apply Wiener filtering for deblurring.
    
    Args:
        image: Blurred input image
        kernel: Blur kernel (if None, motion blur kernel is estimated)
        kernel_size: Size of blur kernel to estimate
        angle: Angle of motion blur (if estimating kernel)
        noise_variance: Estimated noise variance
        
    Returns:
        Deblurred image
    """
    if image is None or image.size == 0:
        raise ValueError("Invalid input image")
    
    # Handle color images
    if len(image.shape) == 3:
        channels = cv2.split(image)
        channels = [
            wiener_deblur(ch, kernel, kernel_size, angle, noise_variance)
            for ch in channels
        ]
        return cv2.merge(channels)
    
    # Estimate kernel if not provided
    if kernel is None:
        kernel = estimate_motion_blur_kernel(angle, kernel_size)
    
    # Normalize image to [0, 1]
    img_float = image.astype(np.float32) / 255.0
    
    # FFT of image and kernel
    img_fft = np.fft.fft2(img_float)
    kernel_padded = np.zeros_like(img_float)
    kh, kw = kernel.shape
    kernel_padded[:kh, :kw] = kernel
    kernel_fft = np.fft.fft2(kernel_padded)
    
    # Wiener filter
    kernel_conj = np.conj(kernel_fft)
    kernel_abs_sq = np.abs(kernel_fft) ** 2
    
    # Wiener deconvolution
    wiener_filter = kernel_conj / (kernel_abs_sq + noise_variance)
    result_fft = img_fft * wiener_filter
    
    # Inverse FFT
    result = np.fft.ifft2(result_fft).real
    
    # Clip and convert back to uint8
    result = np.clip(result * 255, 0, 255).astype(np.uint8)
    
    return result


def lucy_richardson_deblur(
    image: np.ndarray,
    kernel: Optional[np.ndarray] = None,
    kernel_size: int = 15,
    angle: float = 0,
    iterations: int = 10
) -> np.ndarray:
    """
    Apply Lucy-Richardson deconvolution for deblurring.
    
    Args:
        image: Blurred input image
        kernel: Blur kernel (if None, motion blur kernel is estimated)
        kernel_size: Size of blur kernel to estimate
        angle: Angle of motion blur (if estimating kernel)
        iterations: Number of iterations
        
    Returns:
        Deblurred image
    """
    if image is None or image.size == 0:
        raise ValueError("Invalid input image")
    
    # Handle color images
    if len(image.shape) == 3:
        channels = cv2.split(image)
        channels = [
            lucy_richardson_deblur(ch, kernel, kernel_size, angle, iterations)
            for ch in channels
        ]
        return cv2.merge(channels)
    
    # Estimate kernel if not provided
    if kernel is None:
        kernel = estimate_motion_blur_kernel(angle, kernel_size)
    
    # Normalize image to [0, 1]
    img_float = image.astype(np.float32) / 255.0 + 1e-6
    
    # Initialize estimate
    estimate = img_float.copy()
    
    # Flip kernel for correlation
    kernel_flipped = np.flip(kernel)
    
    # Iterative Richardson-Lucy
    for i in range(iterations):
        # Convolve estimate with kernel
        conv = convolve2d(estimate, kernel, mode='same', boundary='symm')
        
        # Avoid division by zero
        conv = np.maximum(conv, 1e-6)
        
        # Calculate ratio
        ratio = img_float / conv
        
        # Correlate ratio with flipped kernel
        corr = convolve2d(ratio, kernel_flipped, mode='same', boundary='symm')
        
        # Update estimate
        estimate = estimate * corr
    
    # Clip and convert back to uint8
    result = np.clip(estimate * 255, 0, 255).astype(np.uint8)
    
    return result


def estimate_blur_params(image: np.ndarray) -> Tuple[float, int]:
    """
    Estimate blur parameters (angle and length) from image.
    
    Args:
        image: Blurred image
        
    Returns:
        Tuple of (angle, length)
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Apply FFT
    fft = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)
    
    # Apply log transform
    magnitude = np.log(magnitude + 1)
    
    # Find dominant direction in frequency domain
    # This is a simplified approach
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    
    # Sample points around center
    angles = []
    for r in range(10, min(h, w) // 4, 5):
        for theta in np.linspace(0, 2 * np.pi, 36):
            y = int(cy + r * np.sin(theta))
            x = int(cx + r * np.cos(theta))
            if 0 <= y < h and 0 <= x < w:
                angles.append((magnitude[y, x], theta))
    
    # Find angle with maximum magnitude
    if angles:
        max_angle = max(angles, key=lambda x: x[0])[1]
        angle = np.rad2deg(max_angle) % 180
    else:
        angle = 0
    
    # Estimate blur length (simplified)
    length = 15  # Default value
    
    return angle, length


class DeblurProcessor:
    """
    Deblurring processor with multiple algorithms.
    """
    
    def __init__(
        self,
        method: str = "wiener",
        kernel_size: int = 15,
        auto_estimate_params: bool = False,
        **kwargs
    ):
        """
        Initialize deblur processor.
        
        Args:
            method: Deblurring method ("wiener" or "lucy_richardson")
            kernel_size: Size of blur kernel
            auto_estimate_params: Automatically estimate blur parameters
            **kwargs: Additional parameters for deblurring methods
        """
        self.method = method.lower()
        self.kernel_size = kernel_size
        self.auto_estimate_params = auto_estimate_params
        self.kwargs = kwargs
        
        if self.method not in ["wiener", "lucy_richardson"]:
            raise ValueError(f"Unknown deblur method: {method}")
        
        logger.info(f"Initialized DeblurProcessor with method={method}")
    
    def process(
        self,
        image: np.ndarray,
        kernel: Optional[np.ndarray] = None,
        angle: Optional[float] = None
    ) -> np.ndarray:
        """
        Process a single image.
        
        Args:
            image: Input blurred image
            kernel: Blur kernel (optional)
            angle: Motion blur angle (optional)
            
        Returns:
            Deblurred image
        """
        # Estimate parameters if requested
        if self.auto_estimate_params and kernel is None:
            est_angle, est_length = estimate_blur_params(image)
            angle = angle if angle is not None else est_angle
            kernel_size = est_length
        else:
            angle = angle if angle is not None else 0
            kernel_size = self.kernel_size
        
        # Apply deblurring
        if self.method == "wiener":
            return wiener_deblur(
                image,
                kernel=kernel,
                kernel_size=kernel_size,
                angle=angle,
                **self.kwargs
            )
        elif self.method == "lucy_richardson":
            return lucy_richardson_deblur(
                image,
                kernel=kernel,
                kernel_size=kernel_size,
                angle=angle,
                **self.kwargs
            )
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Allow using processor as a callable."""
        return self.process(image)


# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python deblur.py <image_path> [method]")
        print("Methods: wiener, lucy_richardson")
        sys.exit(1)
    
    method = sys.argv[2] if len(sys.argv) > 2 else "wiener"
    
    # Load image
    img = cv2.imread(sys.argv[1])
    if img is None:
        print(f"Failed to load image: {sys.argv[1]}")
        sys.exit(1)
    
    # Apply deblurring
    processor = DeblurProcessor(method=method, auto_estimate_params=True)
    deblurred = processor(img)
    
    # Display results
    cv2.imshow("Original", img)
    cv2.imshow(f"Deblurred ({method})", deblurred)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save result
    output_path = sys.argv[1].replace(".", f"_deblur_{method}.")
    cv2.imwrite(output_path, deblurred)
    print(f"Saved deblurred image to: {output_path}")
