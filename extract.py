import cv2
import os
import numpy as np
from datetime import datetime

class FaceExtractor:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.output_dir = "extracted_faces"
        self.stats = {
            'total_frames': 0,
            'faces_extracted': 0,
            'frames_with_faces': 0,
            'frames_without_faces': 0,
            'rejected_frames': 0,
            'total_faces_detected': 0
        }
        
        # Create output directory
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
    
    def extract_faces_from_video(self, video_path, output_size=(150, 150), min_confidence=30):
        """
        Extract faces from video and save as grayscale images
        
        Args:
            video_path: Path to input video file
            output_size: Size of output face images (width, height)
            min_confidence: Minimum confidence score for face detection (0-100)
        """
        
        # Open video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return False
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        
        print(f"Video Info:")
        print(f"  FPS: {fps}")
        print(f"  Total Frames: {total_frames}")
        print(f"  Duration: {duration:.2f} seconds")
        print(f"  Processing video...")
        
        frame_count = 0
        face_id = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            self.stats['total_frames'] += 1
            
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            if len(faces) > 0:
                self.stats['frames_with_faces'] += 1
                self.stats['total_faces_detected'] += len(faces)
                
                # Process each detected face
                for i, (x, y, w, h) in enumerate(faces):
                    # Extract face region
                    face_roi = gray[y:y+h, x:x+w]
                    
                    # Calculate confidence score (simple heuristic based on size and aspect ratio)
                    confidence = self.calculate_confidence(w, h, frame.shape)
                    
                    if confidence >= min_confidence:
                        # Resize to standard size
                        face_resized = cv2.resize(face_roi, output_size)
                        
                        # Save the face image
                        filename = f"face_{face_id:06d}.png"
                        output_path = os.path.join(self.output_dir, filename)
                        cv2.imwrite(output_path, face_resized)
                        
                        face_id += 1
                        self.stats['faces_extracted'] += 1
                        
                        # Print progress
                        if face_id % 10 == 0:
                            print(f"Extracted {face_id} faces so far...")
                    else:
                        self.stats['rejected_frames'] += 1
            else:
                self.stats['frames_without_faces'] += 1
            
            # Print progress every 100 frames
            if frame_count % 100 == 0:
                print(f"Processed {frame_count}/{total_frames} frames ({frame_count/total_frames*100:.1f}%)")
        
        cap.release()
        return True
    
    def calculate_confidence(self, width, height, frame_shape):
        """
        Calculate confidence score for face detection
        Higher score for better quality faces
        """
        confidence = 0
        
        # Size-based confidence (larger faces are better)
        max_dim = max(frame_shape[0], frame_shape[1])
        size_ratio = (width * height) / (max_dim * max_dim)
        confidence += min(size_ratio * 200, 50)  # Max 50 points for size
        
        # Aspect ratio confidence (closer to 1:1 is better)
        aspect_ratio = width / height
        aspect_score = 1 - min(abs(aspect_ratio - 1), 0.5) * 2
        confidence += aspect_score * 30  # Max 30 points for aspect ratio
        
        # Position confidence (center faces are better)
        # This is a simplified version
        confidence += 20  # Base confidence
        
        return min(confidence, 100)
    
    def print_statistics(self):
        """Print detailed extraction statistics"""
        print("\n" + "="*50)
        print("FACE EXTRACTION STATISTICS")
        print("="*50)
        print(f"Total Frames Processed: {self.stats['total_frames']}")
        print(f"Frames with Faces: {self.stats['frames_with_faces']}")
        print(f"Frames without Faces: {self.stats['frames_without_faces']}")
        print(f"Total Faces Detected: {self.stats['total_faces_detected']}")
        print(f"Faces Successfully Extracted: {self.stats['faces_extracted']}")
        print(f"Faces Rejected (low quality): {self.stats['rejected_frames']}")
        print(f"Extraction Rate: {self.stats['faces_extracted']/max(1, self.stats['total_faces_detected'])*100:.1f}%")
        print(f"Output Directory: {os.path.abspath(self.output_dir)}")
        
        # Calculate and display expected output for 5-minute video
        if self.stats['total_frames'] > 0:
            frames_per_second = self.stats['total_frames'] / (5 * 60)  # Assuming 5 min video
            print(f"\nEstimated for 5-minute video:")
            print(f"  Expected total frames: ~{int(5 * 60 * frames_per_second)}")
            print(f"  Expected faces extracted: ~{int(self.stats['faces_extracted'] / self.stats['total_frames'] * 5 * 60 * frames_per_second)}")

def main():
    # Initialize face extractor
    extractor = FaceExtractor()
    
    # Specify your video file path here
    video_path = r"C:\Users\Hp\Downloads\face_clustering_pipeline\SVSC.mp4"  # Change this to your video file path
    
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found!")
        print("Please make sure the video file exists in the same directory.")
        return
    
    # Extract faces from video
    success = extractor.extract_faces_from_video(
        video_path,
        output_size=(150, 150),  # Size of output face images
        min_confidence=30        # Minimum confidence for face extraction
    )
    
    if success:
        # Print detailed statistics
        extractor.print_statistics()
        
        # Show sample of extracted faces (first 5)
        sample_files = sorted(os.listdir(extractor.output_dir))[:5]
        if sample_files:
            print(f"\nSample extracted files: {sample_files}")
    else:
        print("Face extraction failed!")

if __name__ == "__main__":
    main()