# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

This is an AI-powered Smart Waste Management System that uses YOLOv8 computer vision to detect and classify waste objects in real-time. The system provides both webcam-based real-time detection and image upload analysis through a Streamlit web interface.

## Common Development Commands

### Environment Setup
```powershell
# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Application
```powershell
# Start the main Streamlit web application
streamlit run app.py

# Access at http://localhost:8501
```

### Testing and Development
```powershell
# Run tests (pytest must be installed)
python -m pytest tests/

# Code formatting
black src/ app.py

# Code linting
flake8 src/ app.py

# Run individual module demos
python src/detection.py
python src/waste_classifier.py
python src/database.py
```

### GPU Optimization (Optional)
```powershell
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## High-Level Architecture

### Core Components

**Detection Pipeline**: The system uses a three-stage pipeline:
1. **ObjectDetector** (`src/detection.py`) - YOLOv8-based object detection with automatic device selection (CUDA/MPS/CPU)
2. **WasteClassifier** (`src/waste_classifier.py`) - Maps detected objects to waste categories (Plastic, Metal, Organic, Electronic, Hazardous, Paper)
3. **WasteDetectionDB** (`src/database.py`) - SQLite database for storing detection history and analytics

**Web Interface**: Streamlit-based interface (`app.py`) with four main modes:
- Image Upload Detection
- Webcam Detection  
- Analytics Dashboard with statistics and exports
- Settings and system management

### Data Flow Architecture

1. **Input Sources**: Images (upload) or webcam feed
2. **AI Processing**: YOLOv8 detects objects → WasteClassifier categorizes → results displayed
3. **Data Storage**: All detections saved to SQLite with metadata (confidence, bounding boxes, timestamps)
4. **Analytics**: Dashboard provides category breakdowns, recyclability rates, and trend analysis

### Key Design Patterns

**Caching Strategy**: Uses `@st.cache_resource` for expensive model loading operations in Streamlit
**Device Management**: Automatic detection and optimization for CUDA, MPS (Apple Silicon), and CPU inference
**Modular Architecture**: Each core component is self-contained and can be used independently
**Error Handling**: Comprehensive error handling with user-friendly messages in `src/config.py`

### Configuration System

The system uses a hierarchical configuration approach:
- Default settings in `src/config.py` 
- Runtime optimization based on detected hardware capabilities
- Optional `config.json` for custom settings override
- Streamlit session state for UI persistence

### Database Schema

Core table structure for detection tracking:
```sql
detections (
    id, timestamp, object_name, waste_category, confidence,
    bbox_x1, bbox_y1, bbox_x2, bbox_y2, 
    image_path, source_type, additional_info
)
```

Supporting tables for sessions and aggregated statistics.

### Performance Considerations

- **Model Loading**: YOLOv8n model auto-downloads on first run to `models/` directory
- **Memory Management**: Automatic optimization based on available GPU/system memory
- **Database Management**: Auto-cleanup of records older than 30 days
- **Image Processing**: Dynamic image size optimization based on hardware capabilities

### Waste Classification Logic

The system maps detected objects to 6 waste categories using fuzzy string matching:
- **Recyclable**: Plastic, Metal, Paper, Electronic (tracked for sustainability metrics)
- **Non-Recyclable**: Organic, Hazardous
- **Unknown**: Fallback for unrecognized objects

Each category has associated color coding for visualization and recyclability flags for analytics.

## Development Workflow

### Adding New Waste Categories
1. Edit `src/waste_classifier.py`
2. Add category to `waste_categories` dict with color and recyclability
3. Add object mappings to `waste_mapping` dict
4. Update any category-specific logic in dashboard analytics

### Model Updates
- Place new YOLO models in `models/` directory
- Update `DEFAULT_MODEL` in `src/config.py`
- Models must be compatible with Ultralytics YOLO format

### Database Modifications
- Update schema in `WasteDetectionDB._create_tables()`
- Add migration logic for existing databases
- Update related analytics queries

### Testing Strategy
- Each module has a `main()` function for standalone testing
- Use test data in `data/` directory (auto-created)
- Database operations use transactions for data integrity

## File Structure Context

```
├── app.py                    # Main Streamlit web application
├── src/                      # Core business logic modules
│   ├── detection.py          # YOLOv8 object detection
│   ├── waste_classifier.py   # Object-to-waste category mapping
│   ├── database.py          # SQLite data persistence
│   └── config.py            # System configuration & optimization
├── data/                     # Auto-created for database and exports
├── models/                   # Auto-created for YOLO model storage
└── requirements.txt          # Python dependencies
```

The `src/` modules are designed to be importable and reusable. The main application (`app.py`) orchestrates these components through a Streamlit interface but the core functionality can be used programmatically.