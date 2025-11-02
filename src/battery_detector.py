"""
Enhanced Battery Detection System

Since YOLOv8 doesn't have 'battery' as a class, this module provides
intelligent battery detection based on shape analysis and context clues.
"""

import cv2
import numpy as np
import logging
from typing import List, Dict, Any, Tuple, Optional

logger = logging.getLogger(__name__)

class BatteryDetector:
    """
    Specialized battery detection system that analyzes object properties
    to identify potential batteries that YOLOv8 might miss or misclassify.
    """
    
    def __init__(self):
        """Initialize the battery detector."""
        # Common battery aspect ratios (width/height)
        self.battery_aspect_ratios = {
            'AA': (0.25, 0.35),      # Long cylindrical
            'AAA': (0.20, 0.30),     # Thinner cylindrical  
            'C': (0.35, 0.45),       # Thicker cylindrical
            'D': (0.40, 0.50),       # Large cylindrical
            '9V': (0.45, 0.65),      # Rectangular
            'phone': (0.15, 0.25),   # Very thin rectangular
            'laptop': (0.60, 0.90),  # Wide rectangular
        }
        
        # Objects that YOLOv8 might detect instead of batteries
        self.battery_misclassifications = {
            'remote': 'Often contains AA/AAA batteries',
            'cell phone': 'Contains lithium battery',
            'mouse': 'Often contains AA/AAA batteries', 
            'clock': 'Often contains AA batteries',
            'book': 'Could be battery pack if rectangular and thick',
            'toothbrush': 'Electric toothbrush with battery',
            'scissors': 'If metallic and small, could be battery',
            'knife': 'If small and cylindrical, could be battery',
            'spoon': 'If metallic and small, could be battery'
        }
        
        logger.info("Battery detector initialized")
    
    def analyze_for_batteries(self, detections: List[Dict[str, Any]], image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Analyze detections to identify potential batteries.
        
        Args:
            detections: List of YOLOv8 detections
            image: Original image
            
        Returns:
            List of detections with enhanced battery classification
        """
        enhanced_detections = []
        
        for detection in detections:
            enhanced_detection = detection.copy()
            
            # Analyze if this could be a battery
            battery_analysis = self._analyze_detection_for_battery(detection, image)
            
            if battery_analysis['is_likely_battery']:
                enhanced_detection['battery_analysis'] = battery_analysis
                enhanced_detection['suggested_category'] = 'Hazardous'  # Batteries are hazardous
                enhanced_detection['confidence_boost'] = battery_analysis['confidence']
                
                logger.info("Potential battery detected: %s -> %s", 
                          detection['class_name'], battery_analysis['battery_type'])
            
            enhanced_detections.append(enhanced_detection)
        
        return enhanced_detections
    
    def _analyze_detection_for_battery(self, detection: Dict[str, Any], image: np.ndarray) -> Dict[str, Any]:
        """
        Analyze a single detection to determine if it might be a battery.
        
        Args:
            detection: Single YOLOv8 detection
            image: Original image
            
        Returns:
            Dictionary with battery analysis results
        """
        class_name = detection['class_name']
        bbox = detection['bbox']
        x1, y1, x2, y2 = bbox
        
        # Calculate dimensions and aspect ratio
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = width / height if height > 0 else 0
        area = width * height
        
        analysis = {
            'is_likely_battery': False,
            'battery_type': 'Unknown',
            'confidence': 0.0,
            'reasons': [],
            'dimensions': {'width': width, 'height': height, 'aspect_ratio': aspect_ratio}
        }
        
        # Check if class name suggests battery-containing device
        if class_name in self.battery_misclassifications:
            analysis['reasons'].append(f"Object type '{class_name}' often contains batteries")
            analysis['confidence'] += 0.3
        
        # Check aspect ratio against known battery types
        best_match_confidence = 0
        best_match_type = 'Unknown'
        
        for battery_type, (min_ratio, max_ratio) in self.battery_aspect_ratios.items():
            if min_ratio <= aspect_ratio <= max_ratio:
                confidence = 1.0 - abs(aspect_ratio - (min_ratio + max_ratio) / 2) / ((max_ratio - min_ratio) / 2)
                if confidence > best_match_confidence:
                    best_match_confidence = confidence
                    best_match_type = battery_type
        
        if best_match_confidence > 0.5:
            analysis['reasons'].append(f"Aspect ratio matches {best_match_type} battery")
            analysis['battery_type'] = best_match_type
            analysis['confidence'] += best_match_confidence * 0.4
        
        # Size-based analysis
        if self._is_battery_sized(width, height, image.shape):
            analysis['reasons'].append("Object size consistent with battery dimensions")
            analysis['confidence'] += 0.2
        
        # Shape analysis (if we have the cropped region)
        if analysis['confidence'] > 0.3:
            shape_analysis = self._analyze_shape(image, bbox)
            analysis['confidence'] += shape_analysis * 0.1
            if shape_analysis > 0.5:
                analysis['reasons'].append("Shape analysis suggests cylindrical/rectangular battery")
        
        # Final determination
        analysis['is_likely_battery'] = analysis['confidence'] > 0.4
        
        return analysis
    
    def _is_battery_sized(self, width: int, height: int, image_shape: Tuple[int, int, int]) -> bool:
        """
        Check if the detected object size is consistent with battery dimensions.
        
        Args:
            width: Detection width in pixels
            height: Detection height in pixels  
            image_shape: (height, width, channels) of full image
            
        Returns:
            True if size is battery-like
        """
        img_height, img_width = image_shape[:2]
        
        # Calculate relative size
        rel_width = width / img_width
        rel_height = height / img_height
        
        # Batteries typically take up a small to medium portion of image
        # AA battery: roughly 1-10% of image width, 2-15% of image height
        return (0.01 <= rel_width <= 0.15) and (0.02 <= rel_height <= 0.20)
    
    def _analyze_shape(self, image: np.ndarray, bbox: List[int]) -> float:
        """
        Analyze the shape of the detected object for battery-like characteristics.
        
        Args:
            image: Full image
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Confidence score (0-1) that shape is battery-like
        """
        try:
            x1, y1, x2, y2 = bbox
            crop = image[y1:y2, x1:x2]
            
            if crop.size == 0:
                return 0.0
            
            # Convert to grayscale
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
            
            # Edge detection
            edges = cv2.Canny(gray, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return 0.0
            
            # Get largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Analyze contour properties
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            
            if perimeter == 0:
                return 0.0
            
            # Circularity (4π*area/perimeter²)
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            # Rectangularity
            rect_area = cv2.boundingRect(largest_contour)
            rectangularity = area / (rect_area[2] * rect_area[3]) if rect_area[2] * rect_area[3] > 0 else 0
            
            # Batteries tend to be either circular (cylindrical) or rectangular
            battery_score = 0.0
            
            # Cylindrical batteries (high circularity)
            if circularity > 0.6:
                battery_score = min(circularity, 1.0)
            
            # Rectangular batteries (high rectangularity)
            elif rectangularity > 0.7:
                battery_score = min(rectangularity, 1.0)
            
            return battery_score
            
        except Exception as e:
            logger.debug(f"Shape analysis failed: {e}")
            return 0.0
    
    def get_battery_suggestions(self, detections: List[Dict[str, Any]]) -> List[str]:
        """
        Get human-readable suggestions about potential batteries in the image.
        
        Args:
            detections: Enhanced detections from analyze_for_batteries
            
        Returns:
            List of suggestion strings
        """
        suggestions = []
        
        for detection in detections:
            if detection.get('battery_analysis', {}).get('is_likely_battery', False):
                class_name = detection['class_name']
                analysis = detection['battery_analysis']
                confidence = analysis['confidence']
                battery_type = analysis['battery_type']
                
                suggestion = f"⚡ '{class_name}' might be a {battery_type} battery (confidence: {confidence:.1%})"
                suggestions.append(suggestion)
        
        return suggestions


def main():
    """Test the battery detector."""
    print("🔋 Battery Detection System Test")
    print("=" * 40)
    
    detector = BatteryDetector()
    
    # Test with sample detection data
    sample_detections = [
        {
            'class_name': 'remote',
            'bbox': [100, 100, 120, 160],  # Tall thin object
            'confidence': 0.8
        },
        {
            'class_name': 'book',
            'bbox': [200, 200, 220, 240],  # Small rectangular object
            'confidence': 0.6
        },
        {
            'class_name': 'cell phone',
            'bbox': [300, 300, 320, 380],  # Phone-like dimensions
            'confidence': 0.9
        }
    ]
    
    # Create dummy image
    dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Analyze detections
    enhanced = detector.analyze_for_batteries(sample_detections, dummy_image)
    
    print("Analysis Results:")
    for detection in enhanced:
        print(f"- {detection['class_name']}: ", end="")
        if 'battery_analysis' in detection:
            analysis = detection['battery_analysis']
            if analysis['is_likely_battery']:
                print(f"LIKELY BATTERY ({analysis['battery_type']}, {analysis['confidence']:.1%})")
                print(f"  Reasons: {', '.join(analysis['reasons'])}")
            else:
                print(f"Not a battery ({analysis['confidence']:.1%})")
        else:
            print("No battery analysis")
    
    # Get suggestions
    suggestions = detector.get_battery_suggestions(enhanced)
    if suggestions:
        print(f"\n🔋 Battery Suggestions:")
        for suggestion in suggestions:
            print(f"  {suggestion}")
    else:
        print("\n❌ No potential batteries detected")


if __name__ == "__main__":
    main()