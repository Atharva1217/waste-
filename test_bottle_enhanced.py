"""
Enhanced bottle detection test with misclassification handling
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

from detection import ObjectDetector
from waste_classifier import WasteClassifier
import cv2
import numpy as np

def test_enhanced_classification():
    print("🔧 ENHANCED BOTTLE DETECTION TEST")
    print("=" * 50)
    
    classifier = WasteClassifier()
    
    print("\n1. Testing misclassification handling:")
    
    # Test objects that are commonly misclassified
    test_cases = [
        ("bottle", "Direct bottle detection"),
        ("vase", "Vase (often water bottle)"),
        ("cup", "Cup (might be bottle)"),
        ("wine glass", "Wine glass"),
        ("plastic bottle", "Explicit plastic bottle"),
        ("water bottle", "Water bottle"),
    ]
    
    for obj_name, description in test_cases:
        category = classifier.classify_object(obj_name)
        recyclable = classifier.is_recyclable(category)
        color = classifier.get_category_color(category)
        
        status = "✅" if category == "Plastic" else "❌" if category == "Unknown" else "⚠️"
        print(f"   {status} {description}: '{obj_name}' → {category} (Recyclable: {recyclable})")

def live_detection_with_feedback():
    print("\n🎥 LIVE DETECTION WITH ENHANCED FEEDBACK")
    print("=" * 45)
    
    detector = ObjectDetector(confidence_threshold=0.2)
    classifier = WasteClassifier()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access webcam")
        return
    
    print("✅ Webcam active - Show objects to camera!")
    print("📝 Focus: We'll specifically look for bottles, vases, and containers")
    print("🔍 Press SPACE to get detailed analysis, Q to quit")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        detections = detector.detect_objects(frame)
        
        # Categorize detections
        bottle_like = []
        other_objects = []
        
        for detection in detections:
            obj_name = detection['class_name']
            confidence = detection['confidence']
            
            # Check if it's bottle-related
            if any(keyword in obj_name.lower() for keyword in ['bottle', 'vase', 'cup', 'glass', 'container']):
                bottle_like.append((obj_name, confidence, detection))
            else:
                other_objects.append((obj_name, confidence, detection))
        
        # Draw detections with enhanced info
        result_frame = detector.draw_detections(frame, detections)
        
        # Add status overlay
        y_pos = 30
        cv2.putText(result_frame, f"Frame: {frame_count} | Total: {len(detections)}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_pos += 25
        
        if bottle_like:
            cv2.putText(result_frame, f"CONTAINER-LIKE: {len(bottle_like)} found!", 
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_pos += 25
            
            for obj_name, conf, _ in bottle_like[:3]:  # Show top 3
                category = classifier.classify_object(obj_name)
                status = "✓ BOTTLE" if category == "Plastic" else f"? {category}"
                cv2.putText(result_frame, f"{obj_name} ({conf:.2f}) -> {status}", 
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                y_pos += 20
        else:
            cv2.putText(result_frame, "No containers detected", 
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.imshow("Enhanced Bottle Detection", result_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            print(f"\n📊 DETAILED FRAME {frame_count} ANALYSIS:")
            print("-" * 40)
            
            if bottle_like:
                print("🍼 CONTAINER-LIKE OBJECTS:")
                for obj_name, conf, detection in bottle_like:
                    category = classifier.classify_object(obj_name)
                    recyclable = classifier.is_recyclable(category)
                    bbox = detection['bbox']
                    
                    print(f"  • {obj_name}")
                    print(f"    Confidence: {conf:.3f}")
                    print(f"    Category: {category}")
                    print(f"    Recyclable: {recyclable}")
                    print(f"    Position: {bbox}")
                    print()
            
            if other_objects:
                print("🔍 OTHER OBJECTS:")
                for obj_name, conf, _ in other_objects[:5]:
                    category = classifier.classify_object(obj_name)
                    print(f"  • {obj_name} ({conf:.3f}) → {category}")
                print()
    
    cap.release()
    cv2.destroyAllWindows()

def main():
    print("🚀 BOTTLE DETECTION TROUBLESHOOTING TOOL")
    print("=" * 50)
    
    test_enhanced_classification()
    
    choice = input("\n🤔 Run live detection test? (y/n): ").lower()
    if choice.startswith('y'):
        live_detection_with_feedback()
    
    print("\n💡 TIPS FOR BETTER BOTTLE DETECTION:")
    print("=" * 40)
    print("1. 🔆 Ensure good lighting - natural light works best")
    print("2. 📏 Hold bottle at arm's length from camera")
    print("3. 🔄 Try different angles - vertical, tilted, horizontal")
    print("4. 🎯 Center the bottle in the frame")
    print("5. 📱 If webcam fails, use image upload in Streamlit")
    print("6. ⚙️ Lower confidence threshold to 0.2-0.3 in settings")
    print("7. 🧹 Use clean, clear bottles for best results")
    print("\n✨ The system now handles 'vase' detections as potential bottles!")

if __name__ == "__main__":
    main()