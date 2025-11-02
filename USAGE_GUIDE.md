# Smart Waste Management System - Usage Guide

## Welcome to Your Waste Detection System!

Here's how to get the most out of your application:

## 📹 Webcam Detection Mode

### Webcam Detection Features:
1. **Start Camera** - Begin camera preview
2. **Stop Camera** - End camera session  
3. **Capture & Analyze** - Take photo and analyze the captured image
4. **Confidence Slider** - Adjust detection sensitivity

### How to Use:
1. Click **"Webcam Detection"** in the sidebar
2. Click **"Start Camera"** to see camera preview
3. Position waste objects in front of your camera
4. Adjust the confidence slider (0.1-1.0)
5. Click **"Capture & Analyze"** to capture and analyze the image
6. Get instant results with bounding boxes and classifications!

### Webcam Tips:
- Ensure good lighting for better detection
- Keep objects at arm's length from camera
- Try different angles for optimal results
- Focus on one object type at a time initially
- Use plain backgrounds when possible

## 📁 Image Upload Detection

### How to Use:
1. Go to **"Image Upload Detection"** in the sidebar
2. Click **"Choose an image..."** to upload your photo
3. Select an image file (JPG, PNG, BMP formats supported)
4. Click **"Analyze Image"** to process the image
5. View results with bounding boxes and classifications!

### Image Upload Tips:
- Use clear, well-lit photos
- Show objects clearly without too much clutter
- Try different angles and lighting conditions
- Supported formats: JPG, JPEG, PNG, BMP

## 📊 Dashboard

### View Your Detection History:
- **📈 Overview Metrics** - Total detections and recyclability rates
- **🗂️ Category Distribution** - Pie charts showing waste types
- **📊 Confidence Analysis** - Average confidence by category
- **🕒 Recent Detections** - Latest detection results
- **📥 Export CSV** - Download your data for analysis

### Time Periods Available:
- 1 Day - Recent activity
- 7 Days - Weekly overview  
- 30 Days - Monthly trends

## ⚙️ Settings & System Info

### System Information:
- **🤖 Model Status** - AI model information
- **🗄️ Database Stats** - Storage and record counts
- **🗂️ Waste Categories** - Classification mappings

### Maintenance Actions:
- **🗑️ Clear Old Records** - Remove data older than 30 days
- **🔄 Reload Models** - Refresh AI models
- **📊 Generate Report** - System status summary

## 🎯 Object Detection Categories

The system classifies objects into these categories:

| Category | Examples | Recyclable | Color |
|----------|----------|------------|-------|
| **Plastic** | Bottles, containers, bags | ✅ Yes | Blue |
| **Metal** | Cans, foil, containers | ✅ Yes | Green |
| **Paper** | Newspapers, cardboard, books | ✅ Yes | Magenta |
| **Electronic** | Batteries, wires, devices | ✅ Yes | Cyan |
| **Organic** | Food waste, fruits, vegetables | ❌ No | Orange |
| **Hazardous** | Chemicals, paint, batteries | ❌ No | Red |

## 🔧 Troubleshooting

### Camera Issues:
- **Camera not found**: Check if other apps are using the camera
- **Permission denied**: Allow camera access in browser settings
- **Poor quality**: Improve lighting and clean camera lens

### Detection Issues:
- **No objects detected**: Lower confidence threshold or improve lighting  
- **Wrong classifications**: Objects may not be in training data
- **Multiple detections**: Adjust confidence threshold higher

### Performance Tips:
- **Slow detection**: Close other applications to free up resources
- **Better accuracy**: Use well-lit, clear images
- **Faster processing**: Reduce image size or use CPU mode

## 🎉 Fun Features to Try!

### 1. **Confidence Testing**
- Try the same object with different confidence levels
- See how it affects detection sensitivity

### 2. **Multi-Object Detection**  
- Place multiple waste items together
- Watch the system detect and classify each one

### 3. **Real-Time Challenge**
- Use webcam mode to test different objects
- Try various angles and lighting conditions

### 4. **Data Analytics**
- Build up detection history over time
- Export data to see your waste patterns
- Track your recycling rate improvements

### 5. **Sample Image Experiments**
- Replace sample images with your own photos
- Test detection on different waste types
- Share interesting results!

## 🌟 Advanced Usage

### For Developers:
- Check `WARP.md` for technical details
- Individual modules can be run separately
- Database schema is documented in source code
- API can be extended for custom integrations

### For Researchers:
- Export CSV data for analysis
- Confidence scores available for accuracy studies
- Bounding box coordinates included
- Timestamp data for temporal analysis

---

## 🤝 Need Help?

1. **Check the logs** - Terminal shows detailed information
2. **Review WARP.md** - Technical documentation
3. **Check sample images guide** - HOW_TO_ADD_REAL_IMAGES.md
4. **Restart the app** - `Ctrl+C` then `streamlit run app.py`

---

**Enjoy exploring your Smart Waste Management System! 🌱♻️**

*The future of waste management starts with understanding what we throw away!*