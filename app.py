"""
Smart Waste Management System - Enhanced Streamlit Web Interface

This is the enhanced web interface for the Smart Waste Management System using Streamlit.
It provides webcam detection, image upload, sample images, and dashboard functionality.
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import logging
import tempfile
import os
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import time

# Add the src directory to the path for imports
import sys
sys.path.append(str(Path(__file__).parent / "src"))

from detection import ObjectDetector
from waste_classifier import WasteClassifier
from database import WasteDetectionDB

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Smart Waste Classification System",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'detector' not in st.session_state:
    st.session_state.detector = None
if 'classifier' not in st.session_state:
    st.session_state.classifier = None
if 'database' not in st.session_state:
    st.session_state.database = None
if 'webcam_active' not in st.session_state:
    st.session_state.webcam_active = False


@st.cache_resource
def load_detector():
    """Load and cache the object detector."""
    try:
        # Use lower confidence threshold for better bottle detection
        detector = ObjectDetector(confidence_threshold=0.25)
        return detector
    except Exception as e:
        st.error(f"Failed to load detector: {e}")
        return None


@st.cache_resource
def load_classifier():
    """Load and cache the waste classifier."""
    try:
        classifier = WasteClassifier()
        return classifier
    except Exception as e:
        st.error(f"Failed to load classifier: {e}")
        return None


@st.cache_resource
def load_database():
    """Load and cache the database connection."""
    try:
        db = WasteDetectionDB()
        return db
    except Exception as e:
        st.error(f"Failed to load database: {e}")
        return None


def display_detection_results(image, detections, classifier):
    """Display detection results with bounding boxes and classifications."""
    if not detections:
        st.warning("No objects detected in the image.")
        return
    
    # Create waste category mapping
    waste_categories = {}
    detection_data = []
    
    for detection in detections:
        object_name = detection['class_name']
        confidence = detection['confidence']
        waste_category = classifier.classify_object(object_name)
        
        waste_categories[object_name] = waste_category
        detection_data.append({
            'Object': object_name,
            'Category': waste_category,
            'Confidence': f"{confidence:.2%}",
            'Recyclable': "Yes" if classifier.is_recyclable(waste_category) else "No"
        })
    
    # Draw detections on image
    from detection import ObjectDetector
    detector_instance = ObjectDetector()
    result_image = detector_instance.draw_detections(image, detections, waste_categories)
    
    # Display the image with detections
    st.image(result_image, caption="Detection Results", use_column_width=True)
    
    # Display detection table
    if detection_data:
        df = pd.DataFrame(detection_data)
        st.subheader("🎯 Detected Objects")
        st.dataframe(df, use_container_width=True)
        
        # Display category summary
        category_counts = df['Category'].value_counts()
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Category Distribution")
            fig = px.pie(values=category_counts.values, names=category_counts.index)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("♻️ Recyclability")
            recyclable_count = len(df[df['Recyclable'] == 'Yes'])
            non_recyclable_count = len(df[df['Recyclable'] == 'No'])
            
            fig = go.Figure(data=[
                go.Bar(name='Recyclable', x=['Items'], y=[recyclable_count]),
                go.Bar(name='Non-Recyclable', x=['Items'], y=[non_recyclable_count])
            ])
            fig.update_layout(barmode='stack')
            st.plotly_chart(fig, use_container_width=True)


def process_image(image, detector, classifier, database, source_type="upload"):
    """Process an image for waste detection and save results to database."""
    # Convert PIL image to OpenCV format
    if isinstance(image, Image.Image):
        opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    else:
        opencv_image = image
    
    # Detect objects
    detections = detector.detect_objects(opencv_image)
    
    # Classify waste and save to database
    detection_records = []
    for detection in detections:
        object_name = detection['class_name']
        confidence = detection['confidence']
        bbox = detection['bbox']
        
        waste_category = classifier.classify_object(object_name)
        
        # Save to database
        record_data = {
            'object_name': object_name,
            'waste_category': waste_category,
            'confidence': confidence,
            'bbox': bbox,
            'source_type': source_type
        }
        detection_records.append(record_data)
    
    # Save all detections to database
    if detection_records and database:
        try:
            database.add_detection_batch(detection_records)
        except Exception as e:
            st.error(f"Failed to save detections to database: {e}")
    
    return opencv_image, detections


def main():
    """Main application interface."""
    # Header
    st.title("♻️ Smart Waste Management System")
    st.markdown("---")
    
    # Initialize components
    if st.session_state.detector is None:
        with st.spinner("🤖 Loading AI models..."):
            st.session_state.detector = load_detector()
            st.session_state.classifier = load_classifier()
            st.session_state.database = load_database()
    
    # Check if components loaded successfully
    if st.session_state.detector is None:
        st.error("❌ Failed to initialize the system. Please check the logs and try again.")
        return
    
    # Sidebar navigation
    st.sidebar.title("🧭 Navigation")
    mode = st.sidebar.selectbox(
        "Select Mode",
        ["🎯 Image Upload Detection", "📹 Webcam Detection", "📊 Dashboard", "⚙️ Settings"]
    )
    
    # Mode-specific interfaces
    if mode == "🎯 Image Upload Detection":
        image_upload_mode()
    elif mode == "📹 Webcam Detection":
        webcam_mode()
    elif mode == "📊 Dashboard":
        dashboard_mode()
    elif mode == "⚙️ Settings":
        settings_mode()


def image_upload_mode():
    """Image upload and detection interface with sample images."""
    st.header("🎯 Image Upload Detection")
    st.write("Upload an image or try our sample images to detect and classify waste objects.")
    
    # Sample images section
    st.subheader("🖼️ Try Sample Images")
    
    sample_col1, sample_col2, sample_col3 = st.columns(3)
    
    with sample_col1:
        if st.button("🍾 Mixed Waste Sample", help="Try detecting multiple waste types"):
            load_sample_image("mixed_waste")
    
    with sample_col2:
        if st.button("🥤 Plastic Bottles", help="Test plastic bottle detection"):
            load_sample_image("plastic_bottles")
    
    with sample_col3:
        if st.button("🥫 Aluminum Cans", help="Test metal can detection"):
            load_sample_image("metal_cans")
    
    # Add separator
    st.divider()
    st.subheader("📁 Upload Your Own Image")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload an image containing waste objects for detection and classification."
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📸 Original Image")
            st.image(image, caption="Uploaded Image", use_column_width=True)
        
        with col2:
            if st.button("🔍 Analyze Image", type="primary"):
                with st.spinner("🔍 Analyzing image..."):
                    # Process the image
                    opencv_image, detections = process_image(
                        image, 
                        st.session_state.detector,
                        st.session_state.classifier,
                        st.session_state.database,
                        source_type="upload"
                    )
                    
                    # Display results
                    display_detection_results(
                        opencv_image, 
                        detections, 
                        st.session_state.classifier
                    )
                    
                    if detections:
                        st.success(f"✅ Analysis complete! Detected {len(detections)} objects.")
                    else:
                        st.info("ℹ️ No waste objects detected in this image.")


def webcam_mode():
    """Enhanced webcam detection interface with live preview."""
    st.header("📹 Live Webcam Detection")
    st.write("Use your webcam to detect waste objects in real-time with live preview!")
    
    # Initialize session state for webcam
    if 'webcam_running' not in st.session_state:
        st.session_state.webcam_running = False
    if 'captured_frame' not in st.session_state:
        st.session_state.captured_frame = None
    
    # Control buttons
    col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
    
    with col1:
        if st.button("📹 Start Camera", type="primary" if not st.session_state.webcam_running else "secondary"):
            st.session_state.webcam_running = True
            st.rerun()
    
    with col2:
        if st.button("⏹️ Stop Camera"):
            st.session_state.webcam_running = False
            st.session_state.captured_frame = None
            st.rerun()
    
    with col3:
        if st.button("📷 Capture & Analyze", disabled=not st.session_state.webcam_running):
            capture_and_analyze_webcam()
    
    with col4:
        confidence_threshold = st.slider(
            "🎚️ Confidence", 
            min_value=0.1, 
            max_value=1.0, 
            value=0.5, 
            step=0.1,
            help="Detection confidence threshold"
        )
    
    # Update detector confidence threshold
    if st.session_state.detector:
        st.session_state.detector.confidence_threshold = confidence_threshold
    
    # Live camera feed
    if st.session_state.webcam_running:
        show_live_webcam_feed()
    else:
        st.info("👆 Click 'Start Camera' to begin live preview")
    
    # Display captured and analyzed frame
    if st.session_state.captured_frame is not None:
        st.subheader("📊 Latest Analysis Results")
        st.image(st.session_state.captured_frame['result_image'], 
                caption=f"Detected {len(st.session_state.captured_frame['detections'])} objects", 
                width=600)
        
        if st.session_state.captured_frame['detections']:
            display_detection_results(
                st.session_state.captured_frame['original_image'],
                st.session_state.captured_frame['detections'],
                st.session_state.classifier
            )
    
    # Instructions
    with st.expander("📝 How to Use", expanded=False):
        st.markdown("""
        ### 🚀 Steps:
        1. **📹 Start Camera** - Click to begin live preview
        2. **🎯 Position Objects** - Show waste items to the camera
        3. **🎚️ Adjust Confidence** - Use slider to filter detections
        4. **📷 Capture & Analyze** - Take photo and get instant results
        5. **⏹️ Stop Camera** - End the session when done
        
        ### 💡 Tips:
        - 🔆 Ensure good lighting for better detection
        - 📏 Keep objects at reasonable distance from camera
        - 🔄 Try different angles for optimal results
        - 🎯 Focus on one object type at a time for best accuracy
        """)


def show_live_webcam_feed():
    """Display live webcam feed using Streamlit's camera input."""
    st.subheader("🔴 Live Camera Feed")
    
    # Create a placeholder for the camera feed
    camera_placeholder = st.empty()
    
    # Streamlit camera input for live preview
    try:
        # Use Streamlit's built-in camera component
        picture = st.camera_input(
            "📸 Live Camera Preview - Position your waste objects here!",
            key="live_webcam_feed",
            help="Position waste objects in front of the camera, then click 'Capture & Analyze' button above"
        )
        
        if picture is not None:
            # Display the current frame
            st.image(picture, caption="Current Camera View", width=400)
            
            # Show real-time info
            col1, col2 = st.columns(2)
            with col1:
                st.info("📍 Camera Active")
            with col2:
                st.info("🎯 Ready to Capture")
    
    except Exception as e:
        st.error(f"📹 Camera error: {e}")
        st.info("💡 Make sure your camera is connected and not being used by another application")


def capture_and_analyze_webcam():
    """Capture current webcam frame and analyze it."""
    try:
        # Initialize camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Could not access webcam. Please check your camera permissions.")
            return
        
        # Set camera properties for better quality
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Capture frame
        ret, frame = cap.read()
        if not ret:
            st.error("❌ Failed to capture image from webcam.")
            cap.release()
            return
        
        cap.release()
        
        # Process the captured frame
        with st.spinner("🔍 Analyzing captured image..."):
            opencv_image, detections = process_image(
                frame,
                st.session_state.detector,
                st.session_state.classifier,
                st.session_state.database,
                source_type="webcam"
            )
            
            # Create result image with detections
            result_image = st.session_state.detector.draw_detections(
                opencv_image, 
                detections,
                {d['class_name']: st.session_state.classifier.classify_object(d['class_name']) 
                 for d in detections}
            ) if detections else opencv_image
            
            # Store results in session state
            st.session_state.captured_frame = {
                'original_image': opencv_image,
                'result_image': cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB),
                'detections': detections
            }
            
            if detections:
                st.success(f"✅ Analysis complete! Detected {len(detections)} objects.")
                # Play a success sound (if available)
                st.balloons()
            else:
                st.info("ℹ️ No waste objects detected. Try positioning objects closer or adjusting lighting.")
    
    except Exception as e:
        st.error(f"❌ Error capturing photo: {e}")


def load_sample_image(sample_type):
    """Load and analyze a sample image for testing."""
    try:
        # Create sample images if they don't exist
        create_sample_images_if_needed()
        
        sample_images = {
            "mixed_waste": "assets/sample_images/mixed_waste_sample.jpg",
            "plastic_bottles": "assets/sample_images/plastic_bottles_sample.jpg",
            "metal_cans": "assets/sample_images/metal_cans_sample.jpg"
        }
        
        if sample_type not in sample_images:
            st.error(f"Sample type '{sample_type}' not found")
            return
        
        image_path = sample_images[sample_type]
        
        # Check if file exists
        if not Path(image_path).exists():
            st.warning(f"Sample image not found: {image_path}")
            st.info("💡 You can add your own sample images to the assets/sample_images/ folder")
            return
        
        # Load and display the sample image
        image = Image.open(image_path)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📸 Sample Image")
            st.image(image, caption=f"Sample: {sample_type.replace('_', ' ').title()}", width=400)
        
        with col2:
            st.subheader("🔍 Analysis")
            if st.button(f"🚀 Analyze {sample_type.replace('_', ' ').title()}", type="primary"):
                with st.spinner(f"🔍 Analyzing {sample_type} sample..."):
                    # Process the sample image
                    opencv_image, detections = process_image(
                        image, 
                        st.session_state.detector,
                        st.session_state.classifier,
                        st.session_state.database,
                        source_type="sample"
                    )
                    
                    # Display results
                    st.success(f"✅ Found {len(detections)} objects!")
                    display_detection_results(
                        opencv_image, 
                        detections, 
                        st.session_state.classifier
                    )
    
    except Exception as e:
        st.error(f"❌ Error loading sample image: {e}")


def create_sample_images_if_needed():
    """Create sample images with instructions if they don't exist."""
    sample_dir = Path("assets/sample_images")
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    # Create instruction file if samples don't exist
    instruction_file = sample_dir / "README.txt"
    if not instruction_file.exists():
        with open(instruction_file, 'w') as f:
            f.write("""
🖼️ Sample Images for Smart Waste Management System
==============================================

To add sample images for testing:

1. Place your test images in this folder with these names:
   - mixed_waste_sample.jpg (for mixed waste types)
   - plastic_bottles_sample.jpg (for plastic bottles)
   - metal_cans_sample.jpg (for aluminum cans)

2. Supported formats: JPG, JPEG, PNG, BMP

3. Tips for best results:
   - Use clear, well-lit images
   - Show objects clearly without too much clutter
   - Try different angles and lighting conditions

Example images you can find online:
- Search for "plastic bottles recycling"
- Search for "aluminum cans waste"
- Search for "mixed recyclable waste"

Download and rename them according to the naming convention above.
""")
    
    # Create placeholder sample images if none exist
    sample_files = list(sample_dir.glob("*.jpg")) + list(sample_dir.glob("*.png"))
    if not sample_files:
        create_placeholder_sample_images(sample_dir)


def create_placeholder_sample_images(sample_dir):
    """Create placeholder sample images with instructions."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    
    # Create placeholder images
    placeholders = {
        "mixed_waste_sample.jpg": {
            "text": "🍾 Mixed Waste Sample\n\n📸 Add your own image here!\n\n🔄 Replace this file with:\nmixed_waste_sample.jpg",
            "color": (100, 150, 200)
        },
        "plastic_bottles_sample.jpg": {
            "text": "🥤 Plastic Bottles Sample\n\n📸 Add your own image here!\n\n🔄 Replace this file with:\nplastic_bottles_sample.jpg",
            "color": (150, 100, 200)
        },
        "metal_cans_sample.jpg": {
            "text": "🥫 Metal Cans Sample\n\n📸 Add your own image here!\n\n🔄 Replace this file with:\nmetal_cans_sample.jpg",
            "color": (200, 100, 150)
        }
    }
    
    for filename, config in placeholders.items():
        # Create a 400x300 placeholder image
        img = Image.new('RGB', (400, 300), config['color'])
        draw = ImageDraw.Draw(img)
        
        try:
            # Try to use a default font
            font = ImageFont.load_default()
        except:
            font = None
        
        # Add text to the image
        text = config['text']
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        x = (400 - text_width) // 2
        y = (300 - text_height) // 2
        
        draw.text((x, y), text, fill=(255, 255, 255), font=font)
        
        # Save the placeholder
        img.save(sample_dir / filename, 'JPEG')


def capture_photo():
    """Legacy function - kept for compatibility."""
    capture_and_analyze_webcam()


def dashboard_mode():
    """Dashboard with detection history and statistics."""
    st.header("📊 Detection Dashboard")
    
    if st.session_state.database is None:
        st.error("❌ Database not available.")
        return
    
    # Time range selector
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        days = st.selectbox("📅 Time Period", [1, 7, 30], index=1)
    
    with col2:
        if st.button("🔄 Refresh Data"):
            st.rerun()
    
    with col3:
        if st.button("📥 Export CSV"):
            export_to_csv(days)
    
    # Get statistics
    try:
        stats = st.session_state.database.get_detection_statistics(days=days)
        
        if stats['total_detections'] == 0:
            st.warning(f"⚠️ No detections found in the last {days} days.")
            return
        
        # Overview metrics
        st.subheader("📈 Overview")
        metric_cols = st.columns(4)
        
        with metric_cols[0]:
            st.metric("🎯 Total Detections", stats['total_detections'])
        
        with metric_cols[1]:
            st.metric("♻️ Recyclable Items", stats['recyclable_count'])
        
        with metric_cols[2]:
            st.metric("🗑️ Non-Recyclable Items", stats['non_recyclable_count'])
        
        with metric_cols[3]:
            st.metric("📊 Recyclability Rate", f"{stats['recyclable_percentage']:.1f}%")
        
        # Category breakdown
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🗂️ Category Distribution")
            category_data = stats['category_breakdown']
            if category_data:
                categories = list(category_data.keys())
                counts = [category_data[cat]['count'] for cat in categories]
                
                fig = px.pie(
                    values=counts, 
                    names=categories,
                    title="Waste Categories"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("📊 Average Confidence by Category")
            if category_data:
                categories = list(category_data.keys())
                confidences = [category_data[cat]['avg_confidence'] for cat in categories]
                
                fig = px.bar(
                    x=categories,
                    y=confidences,
                    title="Detection Confidence",
                    labels={'x': 'Category', 'y': 'Average Confidence'}
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Recent detections table
        st.subheader("🕒 Recent Detections")
        recent_detections = st.session_state.database.get_recent_detections(limit=20)
        
        if recent_detections:
            df_data = []
            for record in recent_detections:
                df_data.append({
                    'Timestamp': record['timestamp'],
                    'Object': record['object_name'],
                    'Category': record['waste_category'],
                    'Confidence': f"{record['confidence']:.2%}",
                    'Source': record['source_type'].title()
                })
            
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True)
        else:
            st.info("ℹ️ No recent detections found.")
    
    except Exception as e:
        st.error(f"❌ Error loading dashboard data: {e}")


def export_to_csv(days):
    """Export detection data to CSV."""
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"waste_detections_{timestamp}.csv"
        filepath = f"data/{filename}"
        
        success = st.session_state.database.export_to_csv(filepath, days=days)
        
        if success:
            st.success(f"✅ Data exported successfully to {filename}")
            # Provide download link
            with open(filepath, "rb") as file:
                st.download_button(
                    label="📥 Download CSV",
                    data=file.read(),
                    file_name=filename,
                    mime="text/csv"
                )
        else:
            st.error("❌ Failed to export data.")
    
    except Exception as e:
        st.error(f"❌ Error exporting data: {e}")


def settings_mode():
    """Settings and configuration interface."""
    st.header("⚙️ Settings")
    
    # Model information
    st.subheader("🤖 Model Information")
    if st.session_state.detector:
        model_info = st.session_state.detector.get_model_info()
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**📦 Model**: {model_info.get('model_path', 'Unknown')}")
            st.info(f"**🖥️ Device**: {model_info.get('device', 'Unknown')}")
        
        with col2:
            st.info(f"**🏷️ Classes**: {model_info.get('num_classes', 'Unknown')}")
            st.info(f"**🎚️ Confidence**: {model_info.get('confidence_threshold', 'Unknown')}")
    
    # Database information
    st.subheader("🗄️ Database Information")
    if st.session_state.database:
        db_info = st.session_state.database.get_database_info()
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**📊 Total Records**: {db_info.get('total_records', 0)}")
            st.info(f"**💾 Database Size**: {db_info.get('database_size_mb', 0)} MB")
        
        with col2:
            st.info(f"**📅 Oldest Record**: {db_info.get('oldest_record', 'None')}")
            st.info(f"**📅 Newest Record**: {db_info.get('newest_record', 'None')}")
    
    # Waste categories
    st.subheader("🗂️ Waste Categories")
    if st.session_state.classifier:
        stats = st.session_state.classifier.get_statistics()
        
        categories_df = pd.DataFrame([
            {
                'Category': category,
                'Mapped Objects': count,
                'Recyclable': st.session_state.classifier.is_recyclable(category)
            }
            for category, count in stats.items()
        ])
        
        st.dataframe(categories_df, use_container_width=True)
    
    # System actions
    st.subheader("🔧 System Actions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🗑️ Clear Old Records"):
            if st.session_state.database:
                deleted = st.session_state.database.clear_old_records(days=30)
                st.success(f"✅ Deleted {deleted} old records (>30 days)")
    
    with col2:
        if st.button("🔄 Reload Models"):
            # Clear cache and reload
            st.cache_resource.clear()
            st.session_state.detector = None
            st.session_state.classifier = None
            st.rerun()
    
    with col3:
        if st.button("📊 Generate Report"):
            generate_system_report()


def generate_system_report():
    """Generate a system status report."""
    st.subheader("📋 System Report")
    
    report_data = {
        "📅 Report Generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "🔧 System Status": "✅ Operational" if all([
            st.session_state.detector,
            st.session_state.classifier,
            st.session_state.database
        ]) else "⚠️ Issues Detected"
    }
    
    # Add model status
    if st.session_state.detector:
        model_info = st.session_state.detector.get_model_info()
        report_data.update({
            "🤖 Model Status": "✅ Loaded",
            "🖥️ Model Device": model_info.get('device', 'Unknown'),
            "🏷️ Model Classes": model_info.get('num_classes', 'Unknown')
        })
    
    # Add database status
    if st.session_state.database:
        db_info = st.session_state.database.get_database_info()
        report_data.update({
            "🗄️ Database Status": "✅ Connected",
            "📊 Total Records": db_info.get('total_records', 0),
            "💾 Database Size": f"{db_info.get('database_size_mb', 0)} MB"
        })
    
    # Display report
    for key, value in report_data.items():
        st.write(f"**{key}**: {value}")


if __name__ == "__main__":
    main()