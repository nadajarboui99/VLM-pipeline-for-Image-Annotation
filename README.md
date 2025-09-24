# Image Processing and Annotation Pipeline

An automated image processing pipeline that combines YOLO object detection with Gemini Vision-Language Model annotation. The system processes input images, detects and crops persons, enhances image quality, and generates structured annotations through a user-friendly web interface.

## Features

- **Automated Image Processing**: YOLOv8n-based person detection and cropping
- **Image Enhancement**: Quality optimization for better annotation results
- **VLM Annotation**: Google Cloud API integration for intelligent image annotation
- **Interactive Web Interface**: Streamlit-based dashboard for image upload and processing
- **Filtering System**: Filter processed images by gender and other features
- **JSON Export**: Structured annotation output for each processed image
- **Configurable Features**: Customizable annotation parameters

## Project Structure

```
├── Image_preprocessing/
│   ├── input_images/              # Upload your input images here
│   ├── Cropped_images/            # YOLO-cropped person detections
│   ├── enhanced_images/           # Enhanced images after cropping
│   ├── preprocess.py             # Image cropping pipeline
│   ├── enhance_images.py         # Image enhancement utilities
│   └── yolov8n.pt               # YOLOv8n model weights
├── VGG_annotator/
│   └── *.json                    # Individual annotation files for each image
│   └── annotation_pipeline.log   # logs of annotation files 
├── VLM_prediction/
│   ├── annotation_pipeline.py   # Main annotation processing logic
│   ├── feature_manager.py       # Feature extraction management
│   └── features_config.json     # Annotation feature configuration
├── UI_interface/
│   └── streamlit_app.py         # Web interface dashboard
└── requirements.txt             # Python dependencies
```

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd ANNOTATION_PIPELINE
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up Google Gemini credentials**
   
   Place your Google Gemini api on a .env file 

4. **Configure annotation features**
   
   Edit `VLM_prediction/features_config.json` to customize annotation parameters

## Usage

### Web Interface 

1. **Start the Streamlit application**
   ```bash
   cd UI_interface
   streamlit run streamlit_app.py
   ```

2. **Access the dashboard**
   
   Open your browser to `http://localhost:8501`

3. **Process images through the interface**
   - **Upload**: Use the interface to upload images automatically
   - **Process**: Click the "Process" button to start annotation pipeline
   - **View Results**: Processed annotations appear as JSON files in `VGG_annotator/`
   - **Filter**: Filter processed images by gender or other available features
   - **Settings**: Configure processing parameters

## Configuration

### Annotation Features

Edit `VLM_prediction/features_config.json` to customize what features are extracted:

```json
{
  "features": {
    "gender": true,
    "age_estimation": true,
    "clothing": true,
    "pose": false
  },
  "confidence_threshold": 0.7
}
```

### Annotation Format

Each processed image generates a JSON file with structured annotations:

```json
{
  "image_id": "image_001_person_1",
  "annotations": {
    "gender": "female",
    "estimated_age": "25-35",
    "clothing": ["blue shirt", "black pants"],
    "confidence_score": 0.89
  },
  "timestamp": "2024-08-21T10:30:00Z"
}
```

## Web Interface Features

### Dashboard Components

- **Image Upload**: browse to upload images
- **Process Button**: Start the complete annotation pipeline
- **Results Viewer**: View generated JSON annotations
- **Filter System**: Filter images by:
  - Any combination of the configured features

## Technical Details

### Image Processing Pipeline

1. **YOLO Detection**: Uses YOLOv8n model to detect persons in images
2. **Cropping**: Extracts person regions with bounding boxes
3. **Enhancement**: Applies image quality improvements
4. **Annotation**: Sends enhanced images to Google Gemini for feature extraction

## Requirements

- Python 3.8+
- Google Cloud API credentials
- Sufficient storage for processed images
- Internet connection for Google Cloud API calls

## Dependencies

Main libraries used:

- `ultralytics` - YOLOv8 object detection
- `streamlit` - Web interface
- `opencv-python` - Image processing
- `pillow` - Image manipulation
- `pandas` - Data handling
- `numpy` - Numerical operations

## File Organization

- Input images are placed in `Image_preprocessing/input_images/`
- Processed results are automatically saved in respective directories
- JSON annotations are stored in `VGG_annotator/` with descriptive filenames
- All feature configuration is managed through `features_config.json`

## Key Functionality

- **Automated Processing**: Complete pipeline from input to annotated output
- **Web-Based Interface**: No command line knowledge required
- **Configurable Features**: Customize what annotations are generated
- **Filtering & Search**: Find specific images by their annotation properties
- **Export Ready**: JSON format suitable for further analysis or training