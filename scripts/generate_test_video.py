#!/usr/bin/env python3
"""
Generate Test Deepfake Video
============================

This script creates a synthetic deepfake video for testing the detection system.
It uses simple face detection and manipulation to create a basic face swap effect.
"""

import cv2
import numpy as np
import os
from pathlib import Path
import argparse

def create_synthetic_deepfake_video(output_path="test_deepfake.mp4", duration=5, fps=30):
    """
    Create a synthetic deepfake video for testing.
    
    Args:
        output_path (str): Path to save the output video
        duration (int): Duration of video in seconds
        fps (int): Frames per second
    """
    
    # Video dimensions
    width, height = 640, 480
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Face detection cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    print(f"🎬 Creating synthetic deepfake video: {output_path}")
    print(f"📏 Dimensions: {width}x{height}")
    print(f"⏱️  Duration: {duration} seconds at {fps} FPS")
    
    # Generate frames
    total_frames = duration * fps
    
    for frame_num in range(total_frames):
        # Create base frame with gradient background
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Add gradient background
        for y in range(height):
            for x in range(width):
                frame[y, x] = [
                    int(255 * (1 - y/height)),  # Blue gradient
                    int(128 * (1 - x/width)),   # Green gradient
                    int(255 * (x/width))        # Red gradient
                ]
        
        # Add some geometric shapes to make it more interesting
        cv2.rectangle(frame, (50, 50), (150, 150), (255, 255, 255), 2)
        cv2.circle(frame, (500, 100), 50, (0, 255, 255), 2)
        
        # Create synthetic face-like regions
        time_factor = frame_num / total_frames
        
        # Face 1 - Left side
        face1_x = int(100 + 50 * np.sin(time_factor * 4 * np.pi))
        face1_y = 200
        face1_size = 80
        
        # Draw face 1 (original)
        cv2.ellipse(frame, (face1_x, face1_y), (face1_size, int(face1_size * 1.2)), 
                    0, 0, 360, (0, 255, 0), 2)
        
        # Eyes
        cv2.circle(frame, (face1_x - 25, face1_y - 20), 8, (255, 255, 255), -1)
        cv2.circle(frame, (face1_x + 25, face1_y - 20), 8, (255, 255, 255), -1)
        cv2.circle(frame, (face1_x - 25, face1_y - 20), 4, (0, 0, 0), -1)
        cv2.circle(frame, (face1_x + 25, face1_y - 20), 4, (0, 0, 0), -1)
        
        # Mouth
        cv2.ellipse(frame, (face1_x, face1_y + 30), (20, 10), 0, 0, 180, (255, 255, 255), 2)
        
        # Face 2 - Right side (swapped)
        face2_x = int(500 + 50 * np.sin(time_factor * 4 * np.pi + np.pi))
        face2_y = 200
        face2_size = 80
        
        # Draw face 2 (swapped - with artifacts)
        cv2.ellipse(frame, (face2_x, face2_y), (face2_size, int(face2_size * 1.2)), 
                    0, 0, 360, (0, 0, 255), 2)
        
        # Eyes with slight misalignment (deepfake artifact)
        eye_offset = int(5 * np.sin(time_factor * 8 * np.pi))
        cv2.circle(frame, (face2_x - 25 + eye_offset, face2_y - 20), 8, (255, 255, 255), -1)
        cv2.circle(frame, (face2_x + 25 - eye_offset, face2_y - 20), 8, (255, 255, 255), -1)
        cv2.circle(frame, (face2_x - 25 + eye_offset, face2_y - 20), 4, (0, 0, 0), -1)
        cv2.circle(frame, (face2_x + 25 - eye_offset, face2_y - 20), 4, (0, 0, 0), -1)
        
        # Mouth with slight distortion
        mouth_offset = int(3 * np.sin(time_factor * 6 * np.pi))
        cv2.ellipse(frame, (face2_x + mouth_offset, face2_y + 30), (20, 10), 0, 0, 180, (255, 255, 255), 2)
        
        # Add deepfake artifacts
        # Blending artifacts around face 2
        for i in range(10):
            artifact_x = face2_x + int(30 * np.sin(time_factor * 3 * np.pi + i))
            artifact_y = face2_y + int(20 * np.cos(time_factor * 3 * np.pi + i))
            cv2.circle(frame, (artifact_x, artifact_y), 2, (255, 0, 255), -1)
        
        # Add text labels
        cv2.putText(frame, "ORIGINAL", (face1_x - 40, face1_y - 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, "DEEPFAKE", (face2_x - 40, face2_y - 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Add frame counter
        cv2.putText(frame, f"Frame: {frame_num + 1}/{total_frames}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add timestamp
        timestamp = frame_num / fps
        cv2.putText(frame, f"Time: {timestamp:.1f}s", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add deepfake indicator
        if frame_num > total_frames // 2:
            cv2.putText(frame, "DEEPFAKE DETECTED", (width//2 - 100, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Write frame
        out.write(frame)
        
        # Progress indicator
        if frame_num % fps == 0:
            progress = (frame_num / total_frames) * 100
            print(f"📹 Progress: {progress:.1f}% ({frame_num + 1}/{total_frames} frames)")
    
    # Release video writer
    out.release()
    
    print(f"✅ Synthetic deepfake video created successfully!")
    print(f"📁 Saved to: {output_path}")
    print(f"📊 File size: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
    
    return output_path

def create_simple_deepfake_image(output_path="test_deepfake.jpg"):
    """
    Create a simple synthetic deepfake image for testing.
    """
    
    # Create image
    width, height = 640, 480
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Add background
    for y in range(height):
        for x in range(width):
            image[y, x] = [
                int(200 * (1 - y/height)),
                int(100 * (1 - x/width)),
                int(200 * (x/width))
            ]
    
    # Add face-like structure
    # Main face
    cv2.ellipse(image, (320, 240), (120, 150), 0, 0, 360, (255, 255, 255), 2)
    
    # Eyes with slight misalignment (deepfake artifact)
    cv2.circle(image, (280, 200), 20, (255, 255, 255), -1)
    cv2.circle(image, (360, 200), 20, (255, 255, 255), -1)
    cv2.circle(image, (280, 200), 10, (0, 0, 0), -1)
    cv2.circle(image, (360, 200), 10, (0, 0, 0), -1)
    
    # Slightly misaligned pupils (deepfake artifact)
    cv2.circle(image, (275, 195), 5, (255, 255, 255), -1)
    cv2.circle(image, (365, 205), 5, (255, 255, 255), -1)
    
    # Mouth
    cv2.ellipse(image, (320, 300), (40, 20), 0, 0, 180, (255, 255, 255), 2)
    
    # Add artifacts around the face
    for i in range(20):
        x = 320 + int(100 * np.cos(i * 0.3))
        y = 240 + int(80 * np.sin(i * 0.3))
        cv2.circle(image, (x, y), 3, (255, 0, 255), -1)
    
    # Add text
    cv2.putText(image, "SYNTHETIC DEEPFAKE", (150, 100), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    cv2.putText(image, "Test Image", (250, 400), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Save image
    cv2.imwrite(output_path, image)
    
    print(f"✅ Synthetic deepfake image created: {output_path}")
    return output_path

def main():
    """Main function to generate test media."""
    parser = argparse.ArgumentParser(description="Generate synthetic deepfake test media")
    parser.add_argument("--type", choices=["video", "image", "both"], default="both",
                       help="Type of media to generate")
    parser.add_argument("--output-dir", default="test_media",
                       help="Output directory for test media")
    parser.add_argument("--duration", type=int, default=5,
                       help="Duration of video in seconds")
    parser.add_argument("--fps", type=int, default=30,
                       help="Frames per second for video")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print("🎭 Synthetic Deepfake Test Media Generator")
    print("=" * 50)
    
    if args.type in ["video", "both"]:
        video_path = output_dir / "test_deepfake.mp4"
        create_synthetic_deepfake_video(str(video_path), args.duration, args.fps)
    
    if args.type in ["image", "both"]:
        image_path = output_dir / "test_deepfake.jpg"
        create_simple_deepfake_image(str(image_path))
    
    print("\n🎉 Test media generation complete!")
    print(f"📁 Check the '{output_dir}' folder for your test files")
    print("\n💡 Use these files to test your deepfake detection system!")

if __name__ == "__main__":
    main()
