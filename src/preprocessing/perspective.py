"""
Perspective correction for text regions.

Handles:
- Quadrilateral to rectangle transformation
- Perspective distortion correction
- Affine transformations for skewed text
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Union
import logging

logger = logging.getLogger(__name__)


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order points in clockwise order starting from top-left.
    
    Args:
        pts: Array of 4 points [(x, y), ...]
        
    Returns:
        Ordered points [top-left, top-right, bottom-right, bottom-left]
    """
    # Initialize ordered points
    rect = np.zeros((4, 2), dtype=np.float32)
    
    # Sum and difference to find corners
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    
    # Top-left has smallest sum, bottom-right has largest sum
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    
    # Top-right has smallest difference, bottom-left has largest difference
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    
    return rect


def perspective_transform(
    image: np.ndarray,
    src_points: np.ndarray,
    dst_width: Optional[int] = None,
    dst_height: Optional[int] = None,
    interpolation: int = cv2.INTER_LINEAR
) -> np.ndarray:
    """
    Apply perspective transformation to correct quadrilateral region.
    
    Args:
        image: Input image
        src_points: Source quadrilateral points (4 points)
        dst_width: Destination width (if None, auto-calculated)
        dst_height: Destination height (if None, auto-calculated)
        interpolation: Interpolation method
        
    Returns:
        Perspective-corrected image
    """
    if len(src_points) != 4:
        raise ValueError("Exactly 4 source points required")
    
    # Order points
    src = order_points(src_points)
    
    # Calculate destination dimensions if not provided
    if dst_width is None or dst_height is None:
        # Calculate width
        widthA = np.linalg.norm(src[2] - src[3])
        widthB = np.linalg.norm(src[1] - src[0])
        maxWidth = max(int(widthA), int(widthB))
        
        # Calculate height
        heightA = np.linalg.norm(src[1] - src[2])
        heightB = np.linalg.norm(src[0] - src[3])
        maxHeight = max(int(heightA), int(heightB))
        
        dst_width = dst_width or maxWidth
        dst_height = dst_height or maxHeight
    
    # Destination points (rectangle)
    dst = np.array([
        [0, 0],
        [dst_width - 1, 0],
        [dst_width - 1, dst_height - 1],
        [0, dst_height - 1]
    ], dtype=np.float32)
    
    # Calculate perspective transform matrix
    M = cv2.getPerspectiveTransform(src, dst)
    
    # Apply transformation
    warped = cv2.warpPerspective(
        image,
        M,
        (dst_width, dst_height),
        flags=interpolation
    )
    
    return warped


def correct_perspective(
    image: np.ndarray,
    points: Optional[np.ndarray] = None,
    auto_detect: bool = True,
    target_aspect_ratio: Optional[float] = None
) -> np.ndarray:
    """
    Correct perspective distortion in image.
    
    Args:
        image: Input image
        points: Quadrilateral points (if None and auto_detect=True, detect automatically)
        auto_detect: Automatically detect quadrilateral
        target_aspect_ratio: Target aspect ratio for output (width/height)
        
    Returns:
        Perspective-corrected image
    """
    if points is None and auto_detect:
        points = detect_text_region(image)
        if points is None:
            logger.warning("Failed to auto-detect text region")
            return image
    
    if points is None:
        return image
    
    # Calculate destination dimensions
    if target_aspect_ratio is not None:
        # Use target aspect ratio
        src = order_points(points)
        widthA = np.linalg.norm(src[2] - src[3])
        widthB = np.linalg.norm(src[1] - src[0])
        maxWidth = max(int(widthA), int(widthB))
        
        dst_width = maxWidth
        dst_height = int(dst_width / target_aspect_ratio)
    else:
        dst_width = None
        dst_height = None
    
    return perspective_transform(
        image,
        points,
        dst_width=dst_width,
        dst_height=dst_height
    )


def detect_text_region(
    image: np.ndarray,
    min_area: int = 100
) -> Optional[np.ndarray]:
    """
    Detect text region quadrilateral in image.
    
    Args:
        image: Input image
        min_area: Minimum contour area
        
    Returns:
        Quadrilateral points or None if not found
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Edge detection
    edges = cv2.Canny(gray, 50, 150)
    
    # Find contours
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    if not contours:
        return None
    
    # Find largest contour
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    for contour in contours:
        # Approximate to polygon
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        
        # Check if quadrilateral
        if len(approx) == 4 and cv2.contourArea(approx) > min_area:
            return approx.reshape(4, 2).astype(np.float32)
    
    return None


def affine_deskew(
    image: np.ndarray,
    angle: Optional[float] = None
) -> np.ndarray:
    """
    Deskew image using affine transformation.
    
    Args:
        image: Input image
        angle: Skew angle in degrees (if None, auto-detect)
        
    Returns:
        Deskewed image
    """
    if angle is None:
        angle = estimate_skew_angle(image)
    
    if abs(angle) < 0.5:
        # No significant skew
        return image
    
    # Get image dimensions
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    
    # Calculate rotation matrix
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Calculate new dimensions
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    
    # Adjust rotation matrix
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    
    # Apply transformation
    deskewed = cv2.warpAffine(
        image,
        M,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )
    
    return deskewed


def estimate_skew_angle(
    image: np.ndarray,
    angle_range: Tuple[float, float] = (-10, 10)
) -> float:
    """
    Estimate skew angle using projection profile method.
    
    Args:
        image: Input image
        angle_range: Range of angles to search
        
    Returns:
        Estimated skew angle in degrees
    """
    # Convert to grayscale and binarize
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Try different angles
    angles = np.linspace(angle_range[0], angle_range[1], 50)
    scores = []
    
    h, w = binary.shape
    center = (w // 2, h // 2)
    
    for angle in angles:
        # Rotate image
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(binary, M, (w, h))
        
        # Calculate horizontal projection
        projection = np.sum(rotated, axis=1)
        
        # Score is variance of projection (peaks for aligned text)
        score = np.var(projection)
        scores.append(score)
    
    # Find angle with maximum score
    best_angle = angles[np.argmax(scores)]
    
    return best_angle


class PerspectiveCorrector:
    """
    Perspective correction processor.
    """
    
    def __init__(
        self,
        auto_detect: bool = True,
        target_aspect_ratio: Optional[float] = None,
        deskew: bool = True,
        min_area: int = 100
    ):
        """
        Initialize perspective corrector.
        
        Args:
            auto_detect: Automatically detect text regions
            target_aspect_ratio: Target aspect ratio for output
            deskew: Also apply deskewing
            min_area: Minimum area for text region detection
        """
        self.auto_detect = auto_detect
        self.target_aspect_ratio = target_aspect_ratio
        self.deskew = deskew
        self.min_area = min_area
        
        logger.info("Initialized PerspectiveCorrector")
    
    def process(
        self,
        image: np.ndarray,
        points: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Process a single image.
        
        Args:
            image: Input image
            points: Quadrilateral points (optional)
            
        Returns:
            Perspective-corrected image
        """
        result = image
        
        # Apply perspective correction
        result = correct_perspective(
            result,
            points=points,
            auto_detect=self.auto_detect,
            target_aspect_ratio=self.target_aspect_ratio
        )
        
        # Apply deskewing if enabled
        if self.deskew:
            result = affine_deskew(result)
        
        return result
    
    def __call__(
        self,
        image: np.ndarray,
        points: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Allow using processor as a callable."""
        return self.process(image, points)


# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python perspective.py <image_path>")
        sys.exit(1)
    
    # Load image
    img = cv2.imread(sys.argv[1])
    if img is None:
        print(f"Failed to load image: {sys.argv[1]}")
        sys.exit(1)
    
    # Apply perspective correction
    processor = PerspectiveCorrector(auto_detect=True, deskew=True)
    corrected = processor(img)
    
    # Display results
    cv2.imshow("Original", img)
    cv2.imshow("Perspective Corrected", corrected)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save result
    output_path = sys.argv[1].replace(".", "_perspective.")
    cv2.imwrite(output_path, corrected)
    print(f"Saved corrected image to: {output_path}")
