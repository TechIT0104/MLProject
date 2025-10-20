"""
Demo video inference script.

Processes video frames and outputs annotated video with detected text.
"""

import cv2
import argparse
import numpy as np
from pathlib import Path
import json
import sys
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing import CLAHEProcessor
from utils.logger import setup_logger

logger = setup_logger('video_demo')


def parse_args():
    parser = argparse.ArgumentParser(description='Process video for street sign OCR')
    parser.add_argument('--video', type=str, required=True, help='Input video path')
    parser.add_argument('--detection_ckpt', type=str, help='Detection model checkpoint')
    parser.add_argument('--recognition_ckpt', type=str, help='Recognition model checkpoint')
    parser.add_argument('--output_video', type=str, default='output_annotated.mp4',
                        help='Output video path')
    parser.add_argument('--output_json', type=str, default='output_results.json',
                        help='Output JSON results path')
    parser.add_argument('--skip_frames', type=int, default=5,
                        help='Process every N frames')
    parser.add_argument('--max_frames', type=int, default=None,
                        help='Maximum frames to process')
    parser.add_argument('--conf_threshold', type=float, default=0.5,
                        help='Confidence threshold for detection')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    
    return parser.parse_args()


def draw_detections(frame, detections):
    """
    Draw bounding boxes and text on frame.
    
    Args:
        frame: Input frame
        detections: List of detection dictionaries
        
    Returns:
        Annotated frame
    """
    annotated = frame.copy()
    
    for det in detections:
        bbox = det['bbox']
        text = det.get('text', '')
        score = det.get('score', 0.0)
        
        # Draw bounding box
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw text label
        label = f"{text} ({score:.2f})"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # Background for text
        cv2.rectangle(
            annotated,
            (x1, y1 - label_size[1] - 10),
            (x1 + label_size[0], y1),
            (0, 255, 0),
            -1
        )
        
        # Text
        cv2.putText(
            annotated,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1
        )
    
    return annotated


def process_video(args):
    """
    Main video processing function.
    
    Args:
        args: Command-line arguments
    """
    # Open video
    cap = cv2.VideoCapture(args.video)
    
    if not cap.isOpened():
        logger.error(f"Failed to open video: {args.video}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    logger.info(f"Video: {width}x{height} @ {fps} FPS, {total_frames} frames")
    
    # Setup output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_video, fourcc, fps, (width, height))
    
    # Initialize preprocessor
    clahe_processor = CLAHEProcessor()
    
    # Load models (placeholder)
    # detection_model = load_detection_model(args.detection_ckpt)
    # recognition_model = load_recognition_model(args.recognition_ckpt)
    
    # Process frames
    all_results = []
    frame_idx = 0
    processed = 0
    max_frames = args.max_frames or total_frames
    
    pbar = tqdm(total=min(total_frames, max_frames), desc="Processing video")
    
    while cap.isOpened() and processed < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        annotated_frame = frame.copy()
        
        # Process every N frames
        if frame_idx % args.skip_frames == 0:
            # Preprocess
            processed_frame = clahe_processor(frame)
            
            # Detection (placeholder)
            # detections = detection_model(processed_frame)
            detections = [
                {
                    'bbox': [100, 100, 300, 200],
                    'score': 0.95,
                    'text': 'SAMPLE'
                }
            ]
            
            # Filter by confidence
            detections = [d for d in detections if d['score'] >= args.conf_threshold]
            
            # Draw detections
            annotated_frame = draw_detections(frame, detections)
            
            # Save results
            all_results.append({
                'frame': frame_idx,
                'timestamp': frame_idx / fps,
                'detections': detections
            })
            
            processed += 1
        
        # Write frame
        out.write(annotated_frame)
        
        frame_idx += 1
        pbar.update(1)
    
    pbar.close()
    
    # Release resources
    cap.release()
    out.release()
    
    # Save JSON results
    with open(args.output_json, 'w') as f:
        json.dump({
            'video': args.video,
            'total_frames': frame_idx,
            'processed_frames': processed,
            'results': all_results
        }, f, indent=2)
    
    logger.info(f"Processed {processed} frames")
    logger.info(f"Output video saved to: {args.output_video}")
    logger.info(f"Results saved to: {args.output_json}")


def main():
    args = parse_args()
    
    # Check input video exists
    if not Path(args.video).exists():
        logger.error(f"Video not found: {args.video}")
        return
    
    # Process video
    process_video(args)


if __name__ == '__main__':
    main()
