"""
Object Detection Module using YOLOv8

This module provides functionality for detecting objects in images and video streams
using the Ultralytics YOLOv8 model. It supports both webcam capture and image upload modes.
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Any
from ultralytics import YOLO
import torch
try:
    from .battery_detector import BatteryDetector
except ImportError:
    from battery_detector import BatteryDetector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ObjectDetector:
    """
    Object detection class using YOLOv8 for real-time waste detection.
    
    This class handles model loading, object detection, and result processing
    for both static images and video streams.
    """
    
    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Initialize the object detector.
        
        Args:
            model_path (str): Path to YOLOv8 model file (default: yolov8n.pt)
            confidence_threshold (float): Minimum confidence threshold for detections
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.device = self._get_device()
        self._load_model()
        
        # Initialize battery detector for enhanced battery detection
        self.battery_detector = BatteryDetector()
        
        logger.info(f"ObjectDetector initialized with model: {model_path}")
        logger.info(f"Using device: {self.device}")
        logger.info(f"Confidence threshold: {confidence_threshold}")
    
    def _get_device(self) -> str:
        """
        Determine the best available device for inference.
        
        Returns:
            str: Device string ('cuda', 'mps', or 'cpu')
        """
        if torch.cuda.is_available():
            return 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
    
    def _load_model(self) -> None:
        """Load the YOLOv8 model with error handling."""
        try:
            # Try to load the model
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            logger.info(f"Successfully loaded YOLOv8 model from {self.model_path}")
            
            # Test the model with a dummy input
            dummy_input = np.zeros((640, 640, 3), dtype=np.uint8)
            _ = self.model(dummy_input, verbose=False)
            logger.info("Model validation successful")
            
        except FileNotFoundError:
            logger.error(f"Model file not found: {self.model_path}")
            logger.info("Attempting to download YOLOv8n model...")
            try:
                self.model = YOLO('yolov8n.pt')  # This will download if not present
                self.model.to(self.device)
                logger.info("Successfully downloaded and loaded YOLOv8n model")
            except Exception as e:
                logger.error(f"Failed to download model: {e}")
                raise
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def detect_objects(self, image: np.ndarray, return_crops: bool = False) -> List[Dict[str, Any]]:
        """
        Detect objects in an image.
        
        Args:
            image (np.ndarray): Input image in BGR format
            return_crops (bool): Whether to return cropped object images
            
        Returns:
            List[Dict[str, Any]]: List of detection dictionaries containing:
                - bbox: [x1, y1, x2, y2] bounding box coordinates
                - confidence: Detection confidence score
                - class_name: Detected object class name
                - class_id: Class ID
                - crop: Cropped image (if return_crops=True)
        """
        if self.model is None:
            logger.error("Model not loaded. Cannot perform detection.")
            return []
        
        try:
            # Run inference
            results = self.model(image, conf=self.confidence_threshold, verbose=False)
            detections = []
            
            # Process results
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        
                        # Extract confidence and class information
                        confidence = float(box.conf[0].cpu().numpy())
                        class_id = int(box.cls[0].cpu().numpy())
                        class_name = self.model.names[class_id]
                        
                        detection = {
                            'bbox': [x1, y1, x2, y2],
                            'confidence': confidence,
                            'class_name': class_name,
                            'class_id': class_id
                        }
                        
                        # Add cropped image if requested
                        if return_crops:
                            crop = image[y1:y2, x1:x2]
                            detection['crop'] = crop
                        
                        detections.append(detection)
            
            # Enhanced battery detection
            enhanced_detections = self.battery_detector.analyze_for_batteries(detections, image)
            
            logger.debug(f"Detected {len(detections)} objects in image")
            return enhanced_detections
            
        except Exception as e:
            logger.error(f"Error during object detection: {e}")
            return []
    
    def draw_detections(
        self, 
        image: np.ndarray, 
        detections: List[Dict[str, Any]], 
        waste_categories: Optional[Dict[str, str]] = None
    ) -> np.ndarray:
        """
        Draw detection results on an image.
        
        Args:
            image (np.ndarray): Input image
            detections (List[Dict[str, Any]]): List of detection dictionaries
            waste_categories (Optional[Dict[str, str]]): Object to waste category mapping
            
        Returns:
            np.ndarray: Image with drawn detections
        """
        result_image = image.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']
            
            # Determine color based on waste category if provided
            if waste_categories and class_name in waste_categories:
                category = waste_categories[class_name]
                # Use different colors for different waste categories
                color_map = {
                    'Plastic': (255, 0, 0),      # Blue
                    'Metal': (0, 255, 0),       # Green
                    'Organic': (0, 165, 255),   # Orange
                    'Electronic': (255, 255, 0), # Cyan
                    'Hazardous': (0, 0, 255),   # Red
                    'Paper': (255, 0, 255),     # Magenta
                    'Unknown': (128, 128, 128)  # Gray
                }
                color = color_map.get(category, (0, 255, 0))
            else:
                color = (0, 255, 0)  # Default green
            
            # Draw bounding box
            cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label text
            label = f"{class_name}: {confidence:.2f}"
            if waste_categories and class_name in waste_categories:
                category = waste_categories[class_name]
                label += f" ({category})"
            
            # Calculate label size and position
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            label_y = max(y1 - 10, label_size[1] + 10)
            
            # Draw label background
            cv2.rectangle(
                result_image,
                (x1, label_y - label_size[1] - 10),
                (x1 + label_size[0], label_y),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                result_image,
                label,
                (x1, label_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )
        
        return result_image
    
    def detect_from_webcam(self, camera_id: int = 0, window_name: str = "Waste Detection") -> None:
        """
        Perform real-time detection from webcam feed.
        
        Args:
            camera_id (int): Camera device ID (default: 0)
            window_name (str): OpenCV window name
        """
        try:
            # Initialize camera
            cap = cv2.VideoCapture(camera_id)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open camera with ID {camera_id}")
            
            # Set camera properties for better performance
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            
            logger.info(f"Started webcam detection on camera {camera_id}")
            logger.info("Press 'q' to quit, 's' to save frame")
            
            frame_count = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.error("Failed to read frame from camera")
                    break
                
                # Detect objects in frame
                detections = self.detect_objects(frame)
                
                # Draw detections on frame
                result_frame = self.draw_detections(frame, detections)
                
                # Add frame counter and FPS info
                frame_count += 1
                cv2.putText(
                    result_frame,
                    f"Frame: {frame_count} | Objects: {len(detections)}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                
                # Display frame
                cv2.imshow(window_name, result_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save current frame
                    filename = f"detection_frame_{frame_count}.jpg"
                    cv2.imwrite(filename, result_frame)
                    logger.info(f"Saved frame as {filename}")
            
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Webcam detection stopped")
            
        except Exception as e:
            logger.error(f"Error in webcam detection: {e}")
            raise
    
    def detect_from_image(self, image_path: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Perform detection on a static image.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            Tuple[np.ndarray, List[Dict[str, Any]]]: Processed image and detections
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
            
            # Detect objects
            detections = self.detect_objects(image)
            
            # Draw detections
            result_image = self.draw_detections(image, detections)
            
            logger.info(f"Processed image {image_path} - found {len(detections)} objects")
            return result_image, detections
            
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dict[str, Any]: Model information
        """
        if self.model is None:
            return {"status": "Model not loaded"}
        
        return {
            "model_path": self.model_path,
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "class_names": list(self.model.names.values()),
            "num_classes": len(self.model.names)
        }


def main():
    """Demonstration of the ObjectDetector functionality."""
    try:
        # Initialize detector
        detector = ObjectDetector(confidence_threshold=0.3)
        
        # Print model info
        model_info = detector.get_model_info()
        print("Model Information:")
        print(f"- Model path: {model_info['model_path']}")
        print(f"- Device: {model_info['device']}")
        print(f"- Confidence threshold: {model_info['confidence_threshold']}")
        print(f"- Number of classes: {model_info['num_classes']}")
        
        # Test with webcam (uncomment to test)
        # print("\nStarting webcam detection...")
        # detector.detect_from_webcam()
        
        print("\nObjectDetector demo completed successfully!")
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")


if __name__ == "__main__":
    main()