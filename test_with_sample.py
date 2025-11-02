"""
Test bottle detection with sample images or webcam with instructions
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

from detection import ObjectDetector
from waste_classifier import WasteClassifier
import cv2
import numpy as np

def create_test_instructions():
    print("🧪 BOTTLE DETECTION TEST")
    print("=" * 50)
    print("\n📋 TO TEST PLASTIC BOTTLE DETECTION:")
    print("\n1. 📷 Using Webcam:")
    print("   • Get a plastic water bottle, soda bottle, or any clear plastic bottle")
    print("   • Hold it in front of your camera at arm's length")
    print("   • Make sure it's well-lit (near a window or under good lighting)")
    print("   • Hold it vertically or at slight angle")
    print("   • The bottle should take up about 10-30% of the screen")
    print("   • Try different positions: center, left, right of frame")
    
    print("\n2. 🖼️ Using Image Upload (in Streamlit app):")
    print("   • Take a photo of a plastic bottle with your phone")
    print("   • Make sure the bottle is clearly visible and well-lit")
    print("   • Upload the image in the Streamlit interface")
    
    print("\n3. ⚙️ Adjust Detection Settings:")
    print("   • In Streamlit app, look for confidence threshold slider")
    print("   • Lower it to 0.25 or 0.3 for more sensitive detection")
    
    print("\n4. 🎯 What Should Happen:")
    print("   • YOLOv8 detects bottle → classifies as 'bottle'")
    print("   • Waste classifier maps 'bottle' → 'Plastic' category")
    print("   • Shows blue bounding box with 'bottle: X.XX (Plastic)' label")
    print("   • Marks as 'Recyclable: Yes'")
    
def run_webcam_test():
    print("\n🎥 LIVE WEBCAM TEST")
    print("=" * 30)
    
    detector = ObjectDetector(confidence_threshold=0.2)  # Very low threshold
    classifier = WasteClassifier()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access webcam")
        return
    
    print("✅ Webcam opened - HOLD A PLASTIC BOTTLE IN VIEW!")
    print("Press 'q' to quit, 'SPACE' to analyze current frame")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Detect objects
        detections = detector.detect_objects(frame)
        
        # Find bottles specifically
        bottles_found = [d for d in detections if 'bottle' in d['class_name'].lower()]
        
        # Draw all detections
        result_frame = detector.draw_detections(frame, detections)
        
        # Add status text
        status = f"Objects: {len(detections)} | Bottles: {len(bottles_found)}"
        cv2.putText(result_frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if bottles_found:
            cv2.putText(result_frame, "BOTTLE DETECTED!", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
        else:
            cv2.putText(result_frame, "No bottles detected", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Bottle Detection Test", result_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            print(f"\n📊 Frame Analysis:")
            for detection in detections:
                obj_name = detection['class_name']
                confidence = detection['confidence']
                category = classifier.classify_object(obj_name)
                recyclable = classifier.is_recyclable(category)
                print(f"  • {obj_name} ({confidence:.3f}) → {category} (Recyclable: {recyclable})")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    create_test_instructions()
    
    response = input("\n🤔 Want to run live webcam test? (y/n): ").lower()
    if response.startswith('y'):
        run_webcam_test()
    else:
        print("\n✨ Go to http://localhost:8501 and test with image upload!")
        print("   Or restart the Streamlit app to use the improved settings.")