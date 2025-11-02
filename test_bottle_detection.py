"""
Diagnostic script to test plastic bottle detection
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

from detection import ObjectDetector
from waste_classifier import WasteClassifier
import cv2
import numpy as np

def test_detection_system():
    print("🔍 Testing Bottle Detection System")
    print("=" * 50)
    
    # Initialize components
    print("1. Loading YOLOv8 model...")
    detector = ObjectDetector(confidence_threshold=0.25)  # Lower threshold for testing
    
    print("2. Loading waste classifier...")
    classifier = WasteClassifier()
    
    print("3. Model information:")
    model_info = detector.get_model_info()
    print(f"   - Device: {model_info['device']}")
    print(f"   - Confidence threshold: {model_info['confidence_threshold']}")
    print(f"   - Total classes: {model_info['num_classes']}")
    
    # Check if 'bottle' class exists
    class_names = model_info['class_names']
    if 'bottle' in class_names:
        bottle_class_id = class_names.index('bottle')
        print(f"   - Bottle class found at ID: {bottle_class_id}")
    else:
        print("   - ⚠️  Bottle class NOT found!")
    
    print("\n4. Testing waste classification mappings:")
    test_objects = ['bottle', 'plastic bottle', 'water bottle', 'soda bottle']
    for obj in test_objects:
        category = classifier.classify_object(obj)
        recyclable = classifier.is_recyclable(category)
        color = classifier.get_category_color(category)
        print(f"   - '{obj}' → Category: {category}, Recyclable: {recyclable}, Color: {color}")
    
    print("\n5. Testing webcam detection with lower confidence...")
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("   - ⚠️  Cannot open webcam")
            return
        
        print("   - Webcam opened successfully")
        print("   - Taking 5 test frames...")
        
        for i in range(5):
            ret, frame = cap.read()
            if ret:
                detections = detector.detect_objects(frame)
                print(f"   - Frame {i+1}: Found {len(detections)} objects")
                for detection in detections:
                    obj_name = detection['class_name']
                    confidence = detection['confidence']
                    category = classifier.classify_object(obj_name)
                    print(f"     * {obj_name} (conf: {confidence:.3f}) → {category}")
            else:
                print(f"   - Frame {i+1}: Failed to capture")
        
        cap.release()
        
    except Exception as e:
        print(f"   - Webcam test failed: {e}")
    
    print("\n6. Detection tips:")
    print("   - Make sure bottle is well-lit and clearly visible")
    print("   - Hold bottle at different angles")
    print("   - Try different distances from camera")
    print("   - Ensure bottle takes up reasonable portion of frame")
    print("   - Clean bottles work better than dirty/crumpled ones")
    
    print("\n✅ Diagnostic complete!")

if __name__ == "__main__":
    test_detection_system()