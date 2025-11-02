"""
Enhanced Smart Waste Management System with Real-Time Webcam Detection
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
import threading
import queue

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
    page_title="Smart Waste Management System - Real Time",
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
if 'captured_frame' not in st.session_state:
    st.session_state.captured_frame = None
if 'live_detections' not in st.session_state:
    st.session_state.live_detections = []

@st.cache_resource
def load_detector():
    """Load and cache the object detector."""
    try:
        # Use lower confidence threshold for better detection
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

def process_frame_for_display(frame, detector, classifier):
    """Process a frame and return annotated frame with detections."""
    # Detect objects
    detections = detector.detect_objects(frame)
    
    # Create waste category mapping
    waste_categories = {}
    for detection in detections:
        object_name = detection['class_name']
        # Pass detection data for enhanced battery analysis
        waste_category = classifier.classify_object(object_name, detection)
        waste_categories[object_name] = waste_category
    
    # Draw detections on frame
    result_frame = detector.draw_detections(frame, detections, waste_categories)
    
    # Add detection count overlay
    cv2.putText(result_frame, f"Objects Detected: {len(detections)}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Add specific waste type counts
    waste_counts = {}
    for detection in detections:
        waste_cat = classifier.classify_object(detection['class_name'], detection)
        waste_counts[waste_cat] = waste_counts.get(waste_cat, 0) + 1
    
    y_pos = 60
    for waste_type, count in waste_counts.items():
        if waste_type != "Unknown":
            color = (0, 255, 0) if waste_type in ["Plastic", "Metal", "Paper"] else (0, 165, 255)
            cv2.putText(result_frame, f"{waste_type}: {count}", 
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            y_pos += 25
    
    return result_frame, detections

def real_time_detection_page():
    """Real-time webcam detection page with live preview."""
    st.title("📹 Real-Time Waste Detection")
    st.markdown("---")
    
    # Initialize components
    detector = st.session_state.detector
    classifier = st.session_state.classifier
    database = st.session_state.database
    
    if not all([detector, classifier, database]):
        st.error("System components not loaded properly. Please restart the application.")
        return
    
    # Control buttons
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        start_camera = st.button("🎥 Start Camera", type="primary")
    
    with col2:
        stop_camera = st.button("⏹️ Stop Camera")
    
    with col3:
        capture_frame = st.button("📸 Capture & Analyze")
    
    with col4:
        confidence_threshold = st.slider("Confidence Threshold", 0.1, 0.9, 0.25, 0.05)
    
    # Update detector confidence if changed
    if detector.confidence_threshold != confidence_threshold:
        detector.confidence_threshold = confidence_threshold
    
    # Camera control logic
    if start_camera:
        st.session_state.webcam_active = True
    
    if stop_camera:
        st.session_state.webcam_active = False
        st.session_state.captured_frame = None
    
    # Create layout for live view and results
    col_live, col_results = st.columns([1, 1])
    
    with col_live:
        st.subheader("🎯 Live Camera Feed")
        camera_placeholder = st.empty()
        
        if st.session_state.webcam_active:
            try:
                # Use st.camera_input for live feed (Streamlit's built-in camera)
                camera_input = st.camera_input("Take a picture for analysis")
                
                if camera_input is not None:
                    # Convert to OpenCV format
                    pil_image = Image.open(camera_input)
                    opencv_frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                    
                    # Process frame
                    processed_frame, live_detections = process_frame_for_display(
                        opencv_frame, detector, classifier
                    )
                    
                    # Store detections for display
                    st.session_state.live_detections = live_detections
                    st.session_state.captured_frame = opencv_frame
                    
                    # Display processed frame
                    processed_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    camera_placeholder.image(processed_rgb, caption="Live Detection", use_container_width=True)
                
            except Exception as e:
                st.error(f"Camera error: {e}")
                st.info("💡 Trying alternative camera method...")
                
                # Alternative: Manual webcam capture
                if st.button("📷 Take Snapshot"):
                    try:
                        cap = cv2.VideoCapture(0)
                        if cap.isOpened():
                            ret, frame = cap.read()
                            if ret:
                                st.session_state.captured_frame = frame
                                processed_frame, detections = process_frame_for_display(
                                    frame, detector, classifier
                                )
                                st.session_state.live_detections = detections
                                
                                # Display captured frame
                                processed_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                                camera_placeholder.image(processed_rgb, caption="Captured Frame", use_container_width=True)
                            cap.release()
                        else:
                            st.error("Could not access camera")
                    except Exception as e:
                        st.error(f"Snapshot failed: {e}")
        else:
            camera_placeholder.info("📷 Click 'Start Camera' to begin live detection")
    
    with col_results:
        st.subheader("📊 Detection Results")
        
        if capture_frame and st.session_state.captured_frame is not None:
            # Process and save the captured frame
            frame = st.session_state.captured_frame
            detections = st.session_state.live_detections
            
            if detections:
                # Save to database
                detection_records = []
                for detection in detections:
                    object_name = detection['class_name']
                    confidence = detection['confidence']
                    bbox = detection['bbox']
                    waste_category = classifier.classify_object(object_name, detection)
                    
                    record_data = {
                        'object_name': object_name,
                        'waste_category': waste_category,
                        'confidence': confidence,
                        'bbox': bbox,
                        'source_type': 'realtime_webcam'
                    }
                    detection_records.append(record_data)
                
                try:
                    database.add_detection_batch(detection_records)
                    st.success(f"✅ Saved {len(detection_records)} detections to database!")
                except Exception as e:
                    st.error(f"Failed to save detections: {e}")
            
        # Display current detections
        if st.session_state.live_detections:
            detection_data = []
            for detection in st.session_state.live_detections:
                object_name = detection['class_name']
                confidence = detection['confidence']
                waste_category = classifier.classify_object(object_name, detection)
                recyclable = classifier.is_recyclable(waste_category)
                
                detection_data.append({
                    'Object': object_name,
                    'Category': waste_category,
                    'Confidence': f"{confidence:.2%}",
                    'Recyclable': "Yes" if recyclable else "No"
                })
            
            if detection_data:
                df = pd.DataFrame(detection_data)
                st.dataframe(df, use_container_width=True)
                
                # Category distribution chart
                category_counts = df['Category'].value_counts()
                if len(category_counts) > 0:
                    fig = px.pie(values=category_counts.values, names=category_counts.index,
                               title="Waste Category Distribution")
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No objects detected in current frame")
        else:
            st.info("No live detections available. Start camera and capture a frame.")

def image_upload_page():
    """Enhanced image upload page."""
    st.title("🎯 Image Upload Detection")
    st.markdown("---")
    
    detector = st.session_state.detector
    classifier = st.session_state.classifier
    database = st.session_state.database
    
    if not all([detector, classifier, database]):
        st.error("System components not loaded properly.")
        return
    
    # Confidence threshold control
    confidence = st.slider("Detection Confidence Threshold", 0.1, 0.9, 0.25, 0.05)
    detector.confidence_threshold = confidence
    
    uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png', 'bmp'])
    
    if uploaded_file is not None:
        # Display original image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        if st.button("🔍 Analyze Image", type="primary"):
            with st.spinner("Analyzing image..."):
                # Convert to OpenCV format
                opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                
                # Process image
                processed_image, detections = process_image(
                    opencv_image, detector, classifier, database, "image_upload"
                )
                
                # Display results
                display_detection_results(processed_image, detections, classifier)

def process_image(image, detector, classifier, database, source_type="upload"):
    """Process an image for waste detection and save results to database."""
    # Detect objects
    detections = detector.detect_objects(image)
    
    # Classify waste and save to database
    detection_records = []
    for detection in detections:
        object_name = detection['class_name']
        confidence = detection['confidence']
        bbox = detection['bbox']
        
        waste_category = classifier.classify_object(object_name, detection)
        
        record_data = {
            'object_name': object_name,
            'waste_category': waste_category,
            'confidence': confidence,
            'bbox': bbox,
            'source_type': source_type
        }
        detection_records.append(record_data)
    
    # Save to database
    if detection_records and database:
        try:
            database.add_detection_batch(detection_records)
        except Exception as e:
            st.error(f"Failed to save detections to database: {e}")
    
    return image, detections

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
        waste_category = classifier.classify_object(object_name, detection)
        
        waste_categories[object_name] = waste_category
        detection_data.append({
            'Object': object_name,
            'Category': waste_category,
            'Confidence': f"{confidence:.2%}",
            'Recyclable': "Yes" if classifier.is_recyclable(waste_category) else "No"
        })
    
    # Draw detections on image
    detector_instance = ObjectDetector()
    result_image = detector_instance.draw_detections(image, detections, waste_categories)
    
    # Convert to RGB for display
    result_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
    st.image(result_rgb, caption="Detection Results", use_container_width=True)
    
    # Display detection table
    if detection_data:
        df = pd.DataFrame(detection_data)
        st.subheader("🎯 Detected Objects")
        st.dataframe(df, use_container_width=True)
        
        # Display category summary
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Category Distribution")
            category_counts = df['Category'].value_counts()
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

def dashboard_page():
    """Dashboard with analytics."""
    st.title("📊 Waste Detection Dashboard")
    st.markdown("---")
    
    database = st.session_state.database
    if not database:
        st.error("Database not available")
        return
    
    # Time period selector
    time_period = st.selectbox("Select Time Period (Days)", [1, 7, 30], index=1)
    
    # Get data
    try:
        # Use the correct parameter name for days
        recent_detections = database.get_recent_detections(limit=1000, days=time_period)
        
        if recent_detections:
            # Convert to DataFrame
            df = pd.DataFrame(recent_detections)
            
            # Summary stats
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Detections", len(df))
            
            with col2:
                recyclable = len(df[df['waste_category'].isin(['Plastic', 'Metal', 'Paper', 'Electronic'])])
                st.metric("Recyclable Items", recyclable)
            
            with col3:
                hazardous = len(df[df['waste_category'] == 'Hazardous'])
                st.metric("Hazardous Items", hazardous)
            
            with col4:
                if len(df) > 0:
                    avg_confidence = df['confidence'].mean()
                    st.metric("Avg Confidence", f"{avg_confidence:.1%}")
                else:
                    st.metric("Avg Confidence", "0.0%")
            
            # Category Distribution Chart
            st.subheader("📊 Category Distribution")
            if len(df) > 0:
                category_counts = df['waste_category'].value_counts()
                
                col_chart1, col_chart2 = st.columns(2)
                
                with col_chart1:
                    # Bar chart
                    fig_bar = px.bar(
                        x=category_counts.index, 
                        y=category_counts.values,
                        labels={'x': 'Waste Category', 'y': 'Count'},
                        title="Detection Counts by Category"
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)
                
                with col_chart2:
                    # Pie chart
                    fig_pie = px.pie(
                        values=category_counts.values, 
                        names=category_counts.index,
                        title="Category Distribution"
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
            
            # Recyclability Analysis
            st.subheader("♻️ Recyclability Analysis")
            if len(df) > 0:
                recyclable_categories = {'Plastic', 'Metal', 'Paper', 'Electronic'}
                recyclable_items = df[df['waste_category'].isin(recyclable_categories)]
                non_recyclable_items = df[~df['waste_category'].isin(recyclable_categories)]
                
                col_rec1, col_rec2 = st.columns(2)
                
                with col_rec1:
                    st.metric("Recyclable Items", len(recyclable_items))
                    if len(recyclable_items) > 0:
                        recyclable_breakdown = recyclable_items['waste_category'].value_counts()
                        st.write("**Recyclable Categories:**")
                        for cat, count in recyclable_breakdown.items():
                            st.write(f"• {cat}: {count}")
                
                with col_rec2:
                    st.metric("Non-Recyclable Items", len(non_recyclable_items))
                    if len(non_recyclable_items) > 0:
                        non_recyclable_breakdown = non_recyclable_items['waste_category'].value_counts()
                        st.write("**Non-Recyclable Categories:**")
                        for cat, count in non_recyclable_breakdown.items():
                            st.write(f"• {cat}: {count}")
            
            # Recent detections table
            st.subheader("📋 Recent Detections")
            if len(df) > 0:
                # Display relevant columns
                display_columns = ['timestamp', 'object_name', 'waste_category', 'confidence', 'source_type']
                available_columns = [col for col in display_columns if col in df.columns]
                
                display_df = df[available_columns].copy()
                
                # Format confidence as percentage
                if 'confidence' in display_df.columns:
                    display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.1%}")
                
                # Sort by timestamp descending and show last 20
                display_df = display_df.sort_values('timestamp', ascending=False).head(20)
                
                st.dataframe(display_df, use_container_width=True)
                
                # Export functionality
                if st.button("📥 Export Data to CSV"):
                    try:
                        csv_path = f"data/export_detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                        success = database.export_to_csv(csv_path, days=time_period)
                        if success:
                            st.success(f"✅ Data exported to {csv_path}")
                        else:
                            st.error("❌ Export failed")
                    except Exception as e:
                        st.error(f"Export error: {e}")
            else:
                st.info("No detection records to display")
        else:
            st.info(f"No detections found for the last {time_period} day(s)")
            st.write("Try:")
            st.write("• Uploading some images for detection")
            st.write("• Using the real-time camera detection")
            st.write("• Selecting a longer time period")
            
    except Exception as e:
        st.error(f"Error loading dashboard data: {e}")
        st.write("**Debug info:**")
        st.write(f"Database path: {database.db_path if hasattr(database, 'db_path') else 'Unknown'}")
        st.write(f"Error details: {str(e)}")
        
        # Try to get database info for debugging
        try:
            db_info = database.get_database_info()
            st.write(f"Database info: {db_info}")
        except Exception as db_error:
            st.write(f"Could not get database info: {db_error}")

def main():
    """Main application interface."""
    # Header
    st.title("♻️ Smart Waste Management System - Enhanced")
    st.markdown("*Real-Time Detection & Advanced Classification*")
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
    st.sidebar.title("📋 Navigation")
    page = st.sidebar.radio("Select Page", [
        "📹 Real-Time Detection",
        "🎯 Image Upload",
        "📊 Dashboard"
    ])
    
    # System info in sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ System Info")
    detector_info = st.session_state.detector.get_model_info()
    st.sidebar.info(f"Device: {detector_info.get('device', 'Unknown')}")
    st.sidebar.info(f"Model Classes: {detector_info.get('num_classes', 0)}")
    
    # Page routing
    if page == "📹 Real-Time Detection":
        real_time_detection_page()
    elif page == "🎯 Image Upload":
        image_upload_page()
    elif page == "📊 Dashboard":
        dashboard_page()

if __name__ == "__main__":
    main()