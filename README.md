# ♻️ Smart Waste Management System - Enhanced Edition

A comprehensive AI-powered waste management system that uses YOLOv8 and computer vision to detect, classify, and manage different types of waste in real-time. This enhanced system supports real-time webcam detection, advanced battery detection, and comprehensive analytics dashboard.

## 🚀 **QUICK START FOR VISUAL STUDIO CODE**

### **TL;DR - Get Started in 5 Minutes:**

1. **Open VS Code** → Install Python extension
2. **Open project**: `File` > `Open Folder` > Select `C:\Users\YourUsername\Desktop\final`
3. **Create Python environment**: `Ctrl+Shift+P` > "Python: Create Environment" > "Venv" > Select Python > Check requirements.txt
4. **Run enhanced app**: Open terminal (`Ctrl+``) > Type: `streamlit run app_realtime.py`
5. **Access application**: Browser opens automatically to `http://localhost:8501`

### **🎯 What You Get:**
- ✨ **Real-time camera detection** with live bounding boxes
- 🔋 **Advanced battery detection** (works even when misclassified)
- 🍼 **Enhanced bottle detection** (handles "vase" misclassifications)
- 📊 **Rich analytics dashboard** with charts and export functionality
- 🤖 **115+ object mappings** for comprehensive waste classification

---

## 🌟 Features

### Core Functionality
- **Real-time Object Detection**: Uses YOLOv8 for accurate detection of waste objects
- **Smart Classification**: Categorizes detected items into waste types (Plastic, Metal, Organic, Electronic, Hazardous, Paper)
- **Dual Input Modes**: 
  - 📷 Webcam capture for real-time analysis
  - 📁 Image upload for batch processing
- **Recyclability Analysis**: Identifies whether detected items are recyclable or non-recyclable

### Web Interface
- **Interactive Dashboard**: Comprehensive analytics and statistics
- **Visual Results**: Bounding boxes, confidence scores, and category labels
- **Historical Data**: Track detection patterns over time
- **Export Functionality**: Download detection data as CSV files

### Data Management
- **SQLite Database**: Persistent storage of all detections
- **Comprehensive Records**: Stores timestamps, object names, categories, confidence scores, and metadata
- **Data Analytics**: Generate insights about waste patterns and recyclability rates

### Performance & Optimization
- **Multi-device Support**: Automatic detection and optimization for CPU, CUDA, and Apple Silicon (MPS)
- **Error Handling**: Robust error management for missing models, camera issues, and database problems
- **System Monitoring**: Real-time resource usage monitoring and optimization recommendations

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher (Python 3.13.2 recommended)
- Visual Studio Code
- Webcam (optional, for real-time detection)
- 4GB+ RAM recommended
- GPU support (optional, for better performance)

### Installation

#### Method 1: Using Visual Studio Code (Recommended)

1. **Download and Install Visual Studio Code:**
   - Download from: https://code.visualstudio.com/
   - Install the Python extension from the Extensions marketplace

2. **Open the Project:**
   ```bash
   # Open VS Code in project directory
   cd C:\Users\YourUsername\Desktop\final
   code .
   ```

3. **Set Up Python Environment:**
   - Press `Ctrl+Shift+P` to open Command Palette
   - Type "Python: Create Environment" and select it
   - Choose "Venv" (Virtual Environment)
   - Select your Python interpreter (Python 3.8+)
   - Check the `requirements.txt` file when prompted

4. **Alternative Manual Setup:**
   ```bash
   # Open terminal in VS Code (Ctrl+`)
   python -m venv venv
   
   # Activate virtual environment
   venv\Scripts\activate
   
   # Install dependencies
   pip install -r requirements.txt
   ```

5. **Run the Enhanced Application:**
   ```bash
   # In VS Code terminal
   streamlit run app_realtime.py
   ```
   **OR for basic version:**
   ```bash
   streamlit run app.py
   ```

6. **Access the Application:**
   - Browser will automatically open to `http://localhost:8501`
   - If not, manually navigate to the URL

#### Method 2: Command Line Setup

1. **Clone/Navigate to the repository:**
   ```bash
   cd C:\Users\YourUsername\Desktop\final
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   # Enhanced version with real-time detection
   streamlit run app_realtime.py
   
   # OR basic version
   streamlit run app.py
   ```

5. **Open your browser:**
   Navigate to `http://localhost:8501` to access the web interface.

### 🎯 **Which App to Run?**

- **`app_realtime.py`** ✨ **RECOMMENDED**: Enhanced version with:
  - Real-time camera detection with live preview
  - Advanced battery detection (115+ object mappings)
  - Enhanced dashboard with rich analytics
  - Better error handling and user experience

- **`app.py`**: Basic version with standard features

## 🖥️ Visual Studio Code Setup Guide

### **Step-by-Step VS Code Configuration:**

1. **Install Required Extensions:**
   - Python (Microsoft) - Essential for Python development
   - Python Debugger (Microsoft) - For debugging
   - autoDocstring - For documentation
   - GitLens (optional) - For Git integration

2. **Configure Python Interpreter:**
   - Press `Ctrl+Shift+P`
   - Type "Python: Select Interpreter"
   - Choose the interpreter from your `venv` folder:
     `C:\Users\YourUsername\Desktop\final\venv\Scripts\python.exe`

3. **VS Code Terminal Setup:**
   - Open terminal: `Ctrl+`` ` (backtick)
   - Ensure virtual environment is activated (you should see `(venv)` in terminal)
   - If not activated, run: `venv\Scripts\activate`

4. **Running and Debugging:**
   - **To run**: Press `F5` or use terminal command `streamlit run app_realtime.py`
   - **To debug**: Set breakpoints and use VS Code debugger
   - **To stop**: Press `Ctrl+C` in terminal

### **VS Code Workspace Settings:**

Create `.vscode/settings.json` in project root:
```json
{
    "python.defaultInterpreterPath": "./venv/Scripts/python.exe",
    "python.terminal.activateEnvironment": true,
    "files.exclude": {
        "**/__pycache__": true,
        "**/*.pyc": true
    }
}
```

### **Recommended VS Code Tasks:**

Create `.vscode/tasks.json`:
```json
{
    "version": "2.0.0",
    "tasks": [
        {
            "label": "Run Smart Waste Management - Enhanced",
            "type": "shell",
            "command": "streamlit",
            "args": ["run", "app_realtime.py"],
            "group": "build",
            "presentation": {
                "echo": true,
                "reveal": "always",
                "focus": false,
                "panel": "new"
            }
        }
    ]
}
```

## 📁 Enhanced Project Structure

```
final/  (Smart Waste Management System)
├── app_realtime.py                 # ✨ ENHANCED: Real-time detection app
├── app.py                          # Basic Streamlit web application  
├── requirements.txt                # Python dependencies
├── README.md                      # Project documentation
├── yolov8n.pt                     # YOLOv8 model file
│
├── src/                          # 📦 Enhanced Source Code Modules
│   ├── detection.py              # YOLOv8 object detection
│   ├── waste_classifier.py       # Enhanced waste categorization (115+ objects)
│   ├── battery_detector.py       # ✨ NEW: Advanced battery detection
│   ├── database.py              # SQLite database management
│   └── config.py                # Configuration and error handling
│
├── data/                        # 🗃️ Data Directory
│   ├── waste_detections.db     # SQLite database with detection history
│   └── exported_data/          # CSV export files
│
├── assets/                     # 🖼️ Static Assets
│   └── sample_images/          # Sample test images
│
├── venv/                       # 🐍 Python Virtual Environment
│   └── Scripts/python.exe      # Python interpreter
│
└── test_*.py                  # 🧪 Testing and diagnostic scripts
    ├── test_battery_detection.py   # Battery detection testing
    ├── test_bottle_enhanced.py     # Enhanced bottle detection test
    └── test_with_sample.py        # Sample image testing
```

### 🔍 **Key Files Explained:**

- **✨ `app_realtime.py`**: The enhanced application with real-time detection capabilities
- **🤖 `src/battery_detector.py`**: Advanced AI system for detecting batteries even when misclassified
- **📈 Enhanced Dashboard**: Rich analytics with charts, export functionality, and detailed insights
- **📊 Database**: Persistent storage of all detections with comprehensive analytics

## 🎯 Usage Guide

### 1. Image Upload Detection

1. Navigate to **"🎯 Image Upload Detection"** from the sidebar
2. Upload an image containing waste objects (JPG, PNG, BMP formats supported)
3. Click **"🔍 Analyze Image"** to process the image
4. View the results:
   - Annotated image with bounding boxes and labels
   - Detection table with object names, categories, and confidence scores
   - Category distribution charts
   - Recyclability analysis

### 2. Webcam Detection

1. Navigate to **"📹 Webcam Detection"** from the sidebar
2. Allow camera permissions when prompted
3. Click **"📷 Capture Photo"** to take a snapshot
4. Adjust confidence threshold if needed
5. View real-time analysis results

### 3. Dashboard Analytics

1. Navigate to **"📊 Dashboard"** from the sidebar
2. Select time period (1 day, 7 days, or 30 days)
3. View comprehensive statistics:
   - Total detections and recyclability rates
   - Category distribution pie charts
   - Confidence analysis by category
   - Recent detections table
4. Export data using **"📥 Export CSV"**

### 4. System Settings

1. Navigate to **"⚙️ Settings"** from the sidebar
2. View system information:
   - Model status and device information
   - Database statistics
   - Waste category mappings
3. Perform maintenance tasks:
   - Clear old records
   - Reload models
   - Generate system reports

## 🗂️ Waste Categories

The system classifies detected objects into the following categories:

| Category | Examples | Recyclable | Color Code |
|----------|----------|------------|------------|
| **Plastic** | Bottles, containers, bags, cups | ✅ Yes | Blue |
| **Metal** | Cans, foil, metal containers | ✅ Yes | Green |
| **Paper** | Newspapers, cardboard, books | ✅ Yes | Magenta |
| **Electronic** | Batteries, wires, devices | ✅ Yes | Cyan |
| **Organic** | Food waste, fruits, vegetables | ❌ No | Orange |
| **Hazardous** | Chemicals, paint, batteries | ❌ No | Red |

## ⚙️ Configuration

### Model Settings
- **Default Model**: YOLOv8n (lightweight, fast)
- **Confidence Threshold**: 0.5 (adjustable)
- **Device**: Auto-detected (CUDA > MPS > CPU)

### Database Settings
- **Storage**: SQLite database in `data/` directory
- **Cleanup**: Automatic cleanup of records older than 30 days
- **Export**: CSV export functionality available

### Performance Optimization
- **GPU Acceleration**: Automatic CUDA/MPS detection
- **Memory Management**: Dynamic optimization based on system resources
- **Batch Processing**: Configurable batch sizes for efficiency

## 🔧 Advanced Configuration

Create a `config.json` file to customize settings:

```json
{
  "model_settings": {
    "default_model": "yolov8n.pt",
    "confidence_threshold": 0.5,
    "iou_threshold": 0.45
  },
  "database_settings": {
    "cleanup_days": 30
  },
  "webcam_settings": {
    "camera_id": 0,
    "width": 640,
    "height": 480,
    "fps": 30
  },
  "performance_settings": {
    "device_auto_detect": true,
    "use_half_precision": false,
    "batch_size": 1
  }
}
```

## 🚀 Performance Optimization

### GPU Acceleration
For optimal performance, install CUDA-compatible PyTorch:
```bash
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **RAM** | 4GB | 8GB+ |
| **Storage** | 2GB | 5GB+ |
| **Python** | 3.8+ | 3.9+ |
| **GPU** | None | NVIDIA GTX 1060+ |

### Performance Tips
1. **Use GPU**: Significant speed improvement for real-time processing
2. **Adjust Image Size**: Smaller images = faster processing
3. **Confidence Threshold**: Higher threshold = fewer false positives
4. **Close Applications**: Free up system resources
5. **Regular Cleanup**: Remove old database records

## 🛠️ Development

### Running Tests
```bash
python -m pytest tests/
```

### Code Style
```bash
# Format code
black src/ app.py

# Lint code  
flake8 src/ app.py
```

### Adding New Waste Categories

1. Edit `src/waste_classifier.py`
2. Add new category to `waste_categories` dict
3. Add object mappings to `waste_mapping` dict
4. Update color scheme and recyclability settings

Example:
```python
# In waste_categories
"Glass": {"color": (0, 255, 255), "recyclable": True}

# In waste_mapping  
"glass bottle": "Glass",
"jar": "Glass",
```

## 📊 Data Schema

### Detection Records
```sql
CREATE TABLE detections (
    id INTEGER PRIMARY KEY,
    timestamp TEXT NOT NULL,
    object_name TEXT NOT NULL,
    waste_category TEXT NOT NULL,
    confidence REAL NOT NULL,
    bbox_x1 INTEGER,
    bbox_y1 INTEGER, 
    bbox_x2 INTEGER,
    bbox_y2 INTEGER,
    image_path TEXT,
    source_type TEXT,
    additional_info TEXT
);
```

### Database Operations
- **Insert**: `database.add_detection()`
- **Query**: `database.get_recent_detections()`
- **Statistics**: `database.get_detection_statistics()`
- **Export**: `database.export_to_csv()`

## 🔍 Enhanced Troubleshooting Guide

### 🎯 **Visual Studio Code Issues**

#### Python Interpreter Not Found
```
Error: Python interpreter not found
Solution: 
1. Press Ctrl+Shift+P 
2. Type "Python: Select Interpreter"
3. Choose: C:\Users\YourUsername\Desktop\final\venv\Scripts\python.exe
```

#### Virtual Environment Not Activating
```
Error: (venv) not showing in terminal
Solution:
1. Open VS Code terminal: Ctrl+`
2. Run: venv\Scripts\activate
3. Check: python --version (should show Python 3.8+)
```

#### Extensions Not Working
```
Error: Python extension not functioning
Solution:
1. Install Python extension by Microsoft
2. Reload VS Code: Ctrl+Shift+P > "Developer: Reload Window"
3. Ensure .py files are associated with Python
```

### 🚀 **Application Issues**

#### Streamlit Not Starting
```
Error: 'streamlit' is not recognized
Solution:
1. Ensure virtual environment is activated: (venv)
2. Reinstall: pip install streamlit
3. Use full path: python -m streamlit run app_realtime.py
```

#### Model Loading Errors
```
Error: Model file not found / YOLOv8 download failed
Solution:
1. Check internet connection
2. Run once to auto-download: streamlit run app_realtime.py
3. Manual download: Place yolov8n.pt in project root
```

#### Camera Access Issues
```
Error: Cannot access webcam
Solution:
1. Close other apps using camera (Zoom, Teams, etc.)
2. Check Windows camera permissions:
   Settings > Privacy > Camera > Allow apps to access camera
3. Try different camera ID (change camera_id in code)
```

#### Port Already in Use
```
Error: Port 8501 is already in use
Solution:
1. Kill existing process: Ctrl+C in terminal
2. Use different port: streamlit run app_realtime.py --server.port 8502
3. Or restart VS Code
```

### 📈 **Performance Issues**

#### Slow Detection Speed
```
Issue: Object detection is slow
Solutions:
1. Lower confidence threshold (0.25 instead of 0.5)
2. Resize images before processing
3. Use GPU if available (install CUDA PyTorch)
4. Close other resource-heavy applications
```

#### Database Issues
```
Error: Database is locked / Connection failed
Solution:
1. Close all app instances
2. Delete: data/waste_detections.db (will regenerate)
3. Check disk space
4. Run as administrator if needed
```

### 🤖 **Battery/Bottle Detection Issues**

#### Objects Not Being Detected
```
Issue: Bottles detected as "vase", batteries not found
Solutions:
1. Lower confidence threshold to 0.2-0.3
2. Improve lighting conditions
3. Hold objects closer to camera
4. Use the enhanced app: app_realtime.py
5. Run diagnostic: python test_battery_detection.py
```

### 🚪 **Dashboard Not Loading**
```
Error: Dashboard page shows errors
Solution:
1. Check if database exists: data/waste_detections.db
2. Upload some images first to populate data
3. Try different time periods (1 day, 7 days, 30 days)
4. Clear browser cache and refresh
```

### 🔧 **Quick Diagnostic Commands**

```bash
# Test basic setup
python --version                    # Should show Python 3.8+
pip list | findstr streamlit       # Should show streamlit installation

# Test enhanced detection system
python test_battery_detection.py   # Test battery detection
python test_bottle_enhanced.py     # Test bottle detection

# Test database
python src/database.py             # Test database functionality

# Check system resources
python -c "import psutil; print(f'RAM: {psutil.virtual_memory().percent}%')"
```

### 📞 **Getting Help**

If issues persist:
1. Check the VS Code Problems panel: `Ctrl+Shift+M`
2. View Python output: `Ctrl+Shift+P` > "Python: Show Output"
3. Check terminal output for error messages
4. Review the application logs in VS Code terminal

### 📁 **System Requirements Check**

- ✅ **Python 3.8+**: `python --version`
- ✅ **Virtual Environment**: Look for `(venv)` in terminal
- ✅ **Dependencies**: `pip list` should show all packages
- ✅ **Camera**: Test with Windows Camera app first
- ✅ **Browser**: Chrome/Edge recommended for Streamlit
- ✅ **RAM**: 4GB+ recommended, 8GB+ for optimal performance

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 style guidelines
- Add docstrings to all functions
- Include unit tests for new features
- Update documentation as needed

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Ultralytics**: For the YOLOv8 model and framework
- **Streamlit**: For the excellent web framework
- **OpenCV**: For computer vision capabilities
- **PyTorch**: For deep learning infrastructure

## 📞 Support

For support and questions:
- 📧 Email: support@wastemanagement.example.com
- 🐛 Issues: [GitHub Issues](https://github.com/yourusername/smart-waste-management-system/issues)
- 📚 Documentation: [Wiki](https://github.com/yourusername/smart-waste-management-system/wiki)

## 🔄 Version History

- **v1.0.0** (2024): Initial release
  - YOLOv8 integration
  - Streamlit web interface
  - SQLite database
  - Multi-device support
  - Comprehensive waste classification

---

## 📋 **SIMPLE INSTRUCTIONS SUMMARY**

### **For Visual Studio Code Users:**
1. Install VS Code + Python extension
2. Open folder: `C:\Users\YourUsername\Desktop\final`
3. Create environment: `Ctrl+Shift+P` → "Python: Create Environment" → "Venv"
4. Run: `streamlit run app_realtime.py` in terminal
5. Visit: `http://localhost:8501`

### **Key Files:**
- `app_realtime.py` - Enhanced version with real-time detection
- `app.py` - Basic version
- `src/` - Source code with advanced battery detection
- `data/` - Database and exports

**Made with ❤️ for a sustainable future** 🌱
