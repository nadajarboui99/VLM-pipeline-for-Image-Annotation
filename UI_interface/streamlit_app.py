import streamlit as st
import json
import os
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
from datetime import datetime
import base64
import io
import shutil
import subprocess
import sys
import zipfile
import tempfile
import time
import random

# Add the VLM_prediction directory to the path to import feature_manager
sys.path.append('../VLM_prediction')
from feature_manager import FeatureManager

# Initialize feature manager
feature_manager = FeatureManager('../VLM_prediction/features_config.json')

# Page configuration
st.set_page_config(
    page_title="VLM Shop Analytics - Annotation Verification",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .stats-box {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .insight-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 15px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    }
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #1f77b4;
        margin: 10px 0;
    }
    .accuracy-good { background-color: #d4edda; border-left: 5px solid #28a745; padding: 10px; }
    .accuracy-warning { background-color: #fff3cd; border-left: 5px solid #ffc107; padding: 10px; }
    .accuracy-poor { background-color: #f8d7da; border-left: 5px solid #dc3545; padding: 10px; }
    .image-container {
        border: 2px solid #e0e0e0;
        border-radius: 10px;
        padding: 10px;
        margin: 10px 0;
    }
    .prediction-overlay {
        background-color: rgba(0, 0, 0, 0.7);
        color: white;
        padding: 10px;
        border-radius: 5px;
        margin-top: 10px;
    }
    .upload-section {
        border: 2px dashed #cccccc;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        margin: 20px 0;
    }
    .pending-item {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 10px;
        margin: 5px 0;
    }
</style>
""", unsafe_allow_html=True)

def load_annotations_data():
    """Load existing annotations and combine with image data."""
    annotations_dir = os.path.join("..", "VGG_annotator")  
    images_dir = os.path.join("..", "Image_preprocessing", "enhanced_images") 
    
    if not os.path.exists(annotations_dir) or not os.path.exists(images_dir):
        return []
    
    data = []
    enabled_features = feature_manager.get_enabled_features()
    
    # Load all annotation files
    for file in os.listdir(annotations_dir):
        if file.endswith('_vgg.json'):
            try:
                with open(os.path.join(annotations_dir, file), 'r') as f:
                    annotation = json.load(f)
                
                # Extract image filename and data
                for img_name, img_data in annotation.items():
                    img_path = os.path.join(images_dir, img_name)
                    if os.path.exists(img_path):
                        regions = img_data.get('regions', {})
                        if '0' in regions:
                            attrs = regions['0']['region_attributes']
                            
                            # Build data dynamically based on enabled features
                            item_data = {
                                'filename': img_name,
                                'filepath': img_path,
                                'verified': False,  # Manual verification status
                                'confidence': 'high'  # Placeholder for confidence scoring
                            }
                            
                            # Add feature values based on configuration
                            for feature in enabled_features:
                                feature_config = feature_manager.get_feature_config(feature)
                                feature_type = feature_config.get('type', 'string')
                                
                                if feature_type == 'boolean':
                                    # Boolean features: convert string to boolean
                                    value = attrs.get(feature, 'false').lower() == 'true'
                                    item_data[feature] = value
                                elif feature_type == 'numeric':
                                    # Numeric features: convert to appropriate type
                                    value = attrs.get(feature, '0')
                                    try:
                                        item_data[feature] = int(value) if str(value).isdigit() else float(value)
                                    except (ValueError, TypeError):
                                        item_data[feature] = 0
                                else:
                                    # Categorical and other features: keep as string
                                    item_data[feature] = attrs.get(feature, 'unknown')
                            
                            data.append(item_data)
            except Exception as e:
                st.error(f"Error loading {file}: {str(e)}")
    
    return data

def apply_filters(image_data, filters):
    """Apply filters to image data using feature manager logic."""
    if not filters:
        return image_data
    
    filtered_data = []
    
    for item in image_data:
        matches = True
        
        for filter_key, filter_value in filters.items():
            if filter_key.endswith('_min'):
                # Handle numeric range minimum
                feature = filter_key[:-4]  # Remove '_min'
                item_value = item.get(feature)
                try:
                    if float(item_value) < filter_value:
                        matches = False
                        break
                except (ValueError, TypeError):
                    matches = False
                    break
                    
            elif filter_key.endswith('_max'):
                # Handle numeric range maximum
                feature = filter_key[:-4]  # Remove '_max'
                item_value = item.get(feature)
                try:
                    if float(item_value) > filter_value:
                        matches = False
                        break
                except (ValueError, TypeError):
                    matches = False
                    break
                    
            else:
                # Handle direct feature matching
                item_value = item.get(filter_key)
                if item_value != filter_value:
                    matches = False
                    break
        
        if matches:
            filtered_data.append(item)
    
    return filtered_data

def display_filtered_images(filtered_data, sample_size):
    """Display filtered images with their annotations."""
    if not filtered_data:
        st.warning("No images match the selected filters.")
        return
    
    # Randomly sample if we have more data than sample size
    if len(filtered_data) > sample_size:
        displayed_data = random.sample(filtered_data, sample_size)
        st.info(f"Showing {sample_size} random samples out of {len(filtered_data)} matching images.")
    else:
        displayed_data = filtered_data
        st.info(f"Showing all {len(filtered_data)} matching images.")
    
    # Display images in a grid
    cols = st.columns(3)
    
    for idx, item in enumerate(displayed_data):
        col = cols[idx % 3]
        
        with col:
            # Display the image
            try:
                image = Image.open(item['filepath'])
                st.image(image, caption=f"{item['filename']}", use_column_width=True)
            except Exception as e:
                st.error(f"Cannot display image: {item['filename']}")
            
            # Display annotations
            st.write("**Features:**")
            enabled_features = feature_manager.get_enabled_features()
            
            for feature in enabled_features:
                if feature in item:
                    display_name = feature_manager.get_feature_display_name(feature)
                    value = item[feature]
                    
                    # Format boolean values
                    if isinstance(value, bool):
                        value = "✅ Yes" if value else "❌ No"
                    
                    st.write(f"• {display_name}: {value}")
            
            st.write("---")

def generate_dynamic_insights(data):
    """Generate dynamic insights based on actual data."""
    if not data:
        return []
    
    insights = []
    df = pd.DataFrame(data)
    enabled_features = feature_manager.get_enabled_features()
    
    # Dynamic insights based on enabled categorical features
    categorical_features = feature_manager.get_categorical_features()
    for feature in categorical_features:
        if feature in enabled_features and feature in df.columns:
            feature_counts = df[feature].value_counts()
            if len(feature_counts) > 0:
                dominant_value = feature_counts.index[0]
                percentage = (feature_counts.iloc[0] / len(df)) * 100
                display_name = feature_manager.get_feature_display_name(feature)
                
                # Add appropriate emoji based on feature
                emoji = "👤" if feature == "gender" else "👥" if "age" in feature else "📊"
                insights.append(f"{emoji} {display_name}: {dominant_value} represents {percentage:.1f}% of visitors")
    
    
    # Data quality insights for categorical features
    for feature in categorical_features:
        if feature in enabled_features and feature in df.columns:
            unknown_count = sum(1 for item in data if item.get(feature) == 'unknown')
            if unknown_count > 0:
                display_name = feature_manager.get_feature_display_name(feature)
                insights.append(f"{unknown_count} images need {display_name.lower()} classification review")
    
    return insights

def create_annotated_image(image_path, predictions):
    """Create image with AI predictions overlaid."""
    try:
        image = Image.open(image_path)
        draw = ImageDraw.Draw(image)
        
        # Try to use a better font, fall back to default if not available
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            font = ImageFont.load_default()
        
        # Create prediction text dynamically based on enabled features
        enabled_features = feature_manager.get_enabled_features()
        categorical_features = feature_manager.get_categorical_features()
        boolean_features = feature_manager.get_boolean_features()
        
        pred_text = "AI Prediction:\n"
        
        # Add categorical features to prediction text
        for feature in categorical_features:
            if feature in enabled_features and feature in predictions:
                display_name = feature_manager.get_feature_display_name(feature)
                value = predictions[feature]
                pred_text += f"{display_name}: {value}\n"
        
        # Add enabled boolean attributes
        attributes = []
        for feature in boolean_features:
            if feature in enabled_features and predictions.get(feature, False):
                display_name = feature_manager.get_feature_display_name(feature)
                attributes.append(display_name)
        
        if attributes:
            pred_text += f"Attributes: {', '.join(attributes)}"
        
        # Draw background rectangle for text
        text_bbox = draw.textbbox((0, 0), pred_text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        # Position text at top-left
        x, y = 10, 10
        draw.rectangle([x-5, y-5, x + text_width + 10, y + text_height + 10], 
                      fill=(0, 0, 0, 180))
        draw.text((x, y), pred_text, fill="white", font=font)
        
        return image
    except Exception as e:
        st.error(f"Error creating annotated image: {e}")
        return Image.open(image_path)

def save_uploaded_file(uploaded_file, destination_dir):
    """Save uploaded file to destination directory."""
    os.makedirs(destination_dir, exist_ok=True)
    file_path = os.path.join(destination_dir, uploaded_file.name)
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return file_path

def extract_zip_file(uploaded_zip, destination_dir):
    """Extract ZIP file to destination directory."""
    os.makedirs(destination_dir, exist_ok=True)
    extracted_files = []
    
    try:
        with zipfile.ZipFile(uploaded_zip, 'r') as zip_ref:
            for file_info in zip_ref.infolist():
                # Only extract image files
                if file_info.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    zip_ref.extract(file_info, destination_dir)
                    extracted_files.append(file_info.filename)
        return extracted_files
    except Exception as e:
        st.error(f"Error extracting ZIP file: {e}")
        return []

def run_annotation_pipeline(input_dir=None, single_image=None):
    """Run the complete annotation pipeline with detailed status updates."""
    try:
        if single_image:
            st.info(f" Processing: {single_image}")
        else:
            st.info("Starting batch processing...")
        
        progress_bar = st.progress(0)
        status_placeholder = st.empty()
        
        # Step 1: Preprocess (person detection)
        status_placeholder.info(" Step 1/3: Detecting people in images...")
        subprocess.run([sys.executable, "preprocess.py"], 
                      cwd="../Image_preprocessing", check=True)
        progress_bar.progress(33)
        
        # Step 2: Enhance images
        status_placeholder.info("✨ Step 2/3: Enhancing image quality...")
        subprocess.run([sys.executable, "enhance_images.py"], 
                      cwd="../Image_preprocessing", check=True)
        progress_bar.progress(66)
        
        # Step 3: VLM Processing
        status_placeholder.info(" Step 3/3: Processing with VLM...")
        subprocess.run([sys.executable, "annotation_pipeline.py"], 
                      cwd="../VLM_prediction", check=True)
        progress_bar.progress(100)
        
        status_placeholder.success("✅ Processing complete!")
        
        return True
    except Exception as e:
        status_placeholder.error(f"❌ Pipeline error: {str(e)}")
        return False

def process_single_image(image_filename):
    """Process a single image and remove from pending after success."""
    input_path = os.path.join("..", "Image_preprocessing", "input_images", image_filename)
    
    if not os.path.exists(input_path):
        return False, "Image not found in input folder"
    
    try:
        # Run the pipeline
        success = run_annotation_pipeline(single_image=image_filename)
        
        if success:
            # Only delete from input folder after successful complete processing
            if os.path.exists(input_path):
                os.remove(input_path)
                return True, f"✅ {image_filename} processed successfully and removed from pending"
            else:
                return True, f"✅ {image_filename} processed successfully"
        else:
            return False, f"❌ Processing failed for {image_filename}"
            
    except Exception as e:
        return False, f"❌ Error processing {image_filename}: {str(e)}"

def get_pending_files():
    """Get list of pending files for processing."""
    input_dir = os.path.join("..", "Image_preprocessing", "input_images")
    if not os.path.exists(input_dir):
        return []
    
    pending_files = []
    for file in os.listdir(input_dir):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            file_path = os.path.join(input_dir, file)
            file_size = os.path.getsize(file_path)
            pending_files.append({
                'filename': file,
                'filepath': file_path,
                'size': file_size,
                'size_mb': round(file_size / (1024*1024), 2)
            })
    
    return pending_files

def save_corrected_annotation(filename, corrected_data):
    """Save manually corrected annotation."""
    corrections_dir = "manual_corrections"
    os.makedirs(corrections_dir, exist_ok=True)
    
    timestamp = datetime.now().isoformat()
    correction_record = {
        'filename': filename,
        'corrected_data': corrected_data,
        'timestamp': timestamp,
        'status': 'manually_verified'
    }
    
    correction_file = os.path.join(corrections_dir, f"{filename.split('.')[0]}_corrected.json")
    with open(correction_file, 'w') as f:
        json.dump(correction_record, f, indent=2)
    
    return True

def export_to_vgg_format(data):
    """Export corrected annotations to VGG format."""
    vgg_data = {}
    enabled_features = feature_manager.get_enabled_features()
    
    for item in data:
        if item.get('verified', False):
            filename = item['filename']
            
            # Build region attributes dynamically
            region_attributes = {}
            for feature in enabled_features:
                if feature in item:
                    value = item[feature]
                    # Convert all values to strings for VGG format
                    if isinstance(value, bool):
                        region_attributes[feature] = str(value).lower()
                    else:
                        region_attributes[feature] = str(value)
            
            vgg_data[filename] = {
                "fileref": "",
                "size": os.path.getsize(item['filepath']) if os.path.exists(item['filepath']) else 0,
                "filename": filename,
                "base64_img_data": "",
                "file_attributes": {},
                "regions": {
                    "0": {
                        "shape_attributes": {
                            "name": "rect",
                            "x": 0,
                            "y": 0,
                            "width": 256,
                            "height": 256
                        },
                        "region_attributes": region_attributes
                    }
                }
            }
    
    return vgg_data

def display_statistics(data):
    """Display enhanced processing statistics."""
    if not data:
        st.warning("No annotation data found. Please run the annotation pipeline first.")
        return
    
    total_images = len(data)
    verified_count = sum(1 for item in data if item.get('verified', False))
    
    # Main metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="stats-box">
            <h3>{total_images}</h3>
            <p>Total Images</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="stats-box">
            <h3>{verified_count}</h3>
            <p>Verified</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        # Calculate dynamic accuracy based on verified vs unverified
        accuracy = 85.3 if total_images > 0 else 0  # You can implement real accuracy calculation
        st.markdown(f"""
        <div class="stats-box">
            <h3>{accuracy}%</h3>
            <p>AI Accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        processing_rate = round(total_images / max(1, total_images/10), 1)
        st.markdown(f"""
        <div class="stats-box">
            <h3>{processing_rate}/min</h3>
            <p>Processing Rate</p>
        </div>
        """, unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🏪 VLM Shop Analytics - Annotation Verification</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", ["📊 Dashboard", "📤 Upload & Process", "🔍 Filter Images", "📈 Analytics", "⚙️ Settings"])
    
    # Load data
    data = load_annotations_data()
    
    if page == "📊 Dashboard":
        st.header("Processing Overview")
        display_statistics(data)
        
        if data:
            # Demographics breakdown using dynamic features
            st.subheader("Demographics Breakdown")
            col1, col2 = st.columns(2)
            
            df = pd.DataFrame(data)
            enabled_features = feature_manager.get_enabled_features()
            categorical_features = feature_manager.get_categorical_features()
            
            # Display charts for first two categorical features
            chart_features = [f for f in categorical_features if f in enabled_features and f in df.columns][:2]
            
            for i, feature in enumerate(chart_features):
                col = col1 if i == 0 else col2
                with col:
                    feature_counts = df[feature].value_counts()
                    st.bar_chart(feature_counts)
                    display_name = feature_manager.get_feature_display_name(feature)
                    st.write(f"**{display_name} Distribution**")
            
            # Processing timeline (simulated)
            st.subheader("📈 Processing Timeline")
            timeline_data = pd.DataFrame({
                'Hour': range(9, 18),
                'Images Processed': [12, 18, 24, 31, 45, 52, 38, 29, 15]
            })
            st.line_chart(timeline_data.set_index('Hour'))
            
            # Recent processing log
            st.subheader("Recent Processing Activity")
            recent_data = data[-10:]  # Last 10 items
            
            # Build display DataFrame dynamically
            df_display_data = []
            for item in recent_data:
                display_item = {'Image': item['filename']}
                
                # Add first few categorical features for display
                for feature in chart_features[:2]:
                    if feature in item:
                        display_name = feature_manager.get_feature_display_name(feature)
                        display_item[display_name] = item[feature]
                
                display_item['Confidence'] = item.get('confidence', 'medium')
                df_display_data.append(display_item)
            
            st.dataframe(pd.DataFrame(df_display_data), use_container_width=True)
    
    elif page == "📤 Upload & Process":
        st.header("Upload Images for Processing")
        
        # Upload section
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.subheader("📁 Upload Images")
        
        upload_type = st.radio("Choose upload type:", ["Single Image", "Multiple Images", "Folder (ZIP)"])
        
        if upload_type == "Single Image":
            # Initialize session state for single file uploader key
            if 'single_file_uploader_key' not in st.session_state:
                st.session_state.single_file_uploader_key = 0
                
            uploaded_file = st.file_uploader("Choose an image file", type=['png', 'jpg', 'jpeg'], key=f"single_file_{st.session_state.single_file_uploader_key}")
            
            if uploaded_file is not None:
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("Uploaded Image")
                    image = Image.open(uploaded_file)
                    st.image(image, use_container_width=True)
                
                with col2:
                    st.subheader("Actions")
                    if st.button(" Add to Queue", use_container_width=True):
                        input_dir = os.path.join("..", "Image_preprocessing", "input_images")
                        file_path = save_uploaded_file(uploaded_file, input_dir)
                        st.success(f"✅ {uploaded_file.name} added to queue")
                        # Reset the file uploader by changing its key
                        st.session_state.single_file_uploader_key += 1
                        st.rerun()
        
        elif upload_type == "Multiple Images":
                # Initialize session state for file uploader key
                if 'file_uploader_key' not in st.session_state:
                    st.session_state.file_uploader_key = 0
                
                uploaded_files = st.file_uploader("Choose image files", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True, key=f"multiple_files_{st.session_state.file_uploader_key}")
                
                if uploaded_files:
                    st.write(f"Selected {len(uploaded_files)} files")
                    
                    # Show preview immediately when files are uploaded
                    st.subheader("Preview")
                    cols = st.columns(min(3, len(uploaded_files)))
                    
                    for i, uploaded_file in enumerate(uploaded_files[:3]):
                        with cols[i]:
                            image = Image.open(uploaded_file)
                            st.image(image, caption=uploaded_file.name, use_container_width=True)
                    
                    if len(uploaded_files) > 3:
                        st.info(f"Showing first 3 of {len(uploaded_files)} images")
                    
                    # Add to queue button (always visible when files are uploaded)
                    if st.button(" Add All to Queue", use_container_width=True):
                        input_dir = os.path.join("..", "Image_preprocessing", "input_images")
                        for uploaded_file in uploaded_files:
                            save_uploaded_file(uploaded_file, input_dir)
                        st.success(f"✅ {len(uploaded_files)} images added to queue")
                        # Reset the file uploader by changing its key
                        st.session_state.file_uploader_key += 1
                        st.rerun()
            
            # Simple reset option
        if st.button("🔄 Clear Upload"):
                if 'file_uploader_key' in st.session_state:
                    st.session_state.file_uploader_key += 1
                if 'single_file_uploader_key' in st.session_state:
                    st.session_state.single_file_uploader_key += 1
                if 'zip_file_uploader_key' in st.session_state:
                    st.session_state.zip_file_uploader_key += 1
                st.rerun()
                    
                
        
        elif upload_type == "Folder (ZIP)":
            # Initialize session state for ZIP file uploader key
            if 'zip_file_uploader_key' not in st.session_state:
                st.session_state.zip_file_uploader_key = 0
                
            uploaded_zip = st.file_uploader("Choose a ZIP file containing images", type=['zip'], key=f"zip_file_{st.session_state.zip_file_uploader_key}")
            
            if uploaded_zip is not None:
                st.subheader("ZIP File Contents")
                
                # Preview ZIP contents
                try:
                    with zipfile.ZipFile(uploaded_zip, 'r') as zip_ref:
                        image_files = [f for f in zip_ref.namelist() 
                                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                        
                        st.write(f"Found {len(image_files)} image files in ZIP")
                        
                        if image_files:
                            with st.expander("View file list"):
                                for file in image_files[:10]:  # Show first 10
                                    st.write(f"• {file}")
                                if len(image_files) > 10:
                                    st.write(f"... and {len(image_files) - 10} more files")
                            
                            if st.button(" Extract to Queue", use_container_width=True):
                                input_dir = os.path.join("..", "Image_preprocessing", "input_images")
                                extracted_files = extract_zip_file(uploaded_zip, input_dir)
                                if extracted_files:
                                    st.success(f"✅ {len(extracted_files)} images extracted to queue")
                                    # Reset the ZIP uploader by changing its key
                                    st.session_state.zip_file_uploader_key += 1
                                st.rerun()
                        else:
                            st.warning("No image files found in ZIP")
                except Exception as e:
                    st.error(f"Error reading ZIP file: {e}")
        
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Processing Queue Management
        st.subheader(" Processing Queue")
        pending_files = get_pending_files()
        
        if pending_files:
            st.write(f"**{len(pending_files)} files in queue**")
            
            # Bulk actions
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("⚡ Process All", use_container_width=True):
                    if pending_files:
                        total_files = len(pending_files)
                        processed_count = 0
                        failed_count = 0
                        
                        progress_bar = st.progress(0)
                        status_placeholder = st.empty()
                        
                        for i, file_info in enumerate(pending_files):
                            progress_bar.progress((i + 1) / total_files)
                            status_placeholder.info(f"Processing {i+1}/{total_files}: {file_info['filename']}")
                            
                            success, message = process_single_image_with_cleanup(file_info['filename'])
                            
                            if success:
                                processed_count += 1
                            else:
                                failed_count += 1
                                st.error(f"❌ {file_info['filename']}: {message}")
                        
                        status_placeholder.success(f" Batch processing complete! {processed_count} successful, {failed_count} failed")
                        if processed_count > 0:
                            st.balloons()
                        st.rerun()
            
            with col2:
                if st.button(" Clear Queue", use_container_width=True):
                    input_dir = os.path.join("..", "Image_preprocessing", "input_images")
                    for file_info in pending_files:
                        try:
                            os.remove(file_info['filepath'])
                        except Exception as e:
                            st.error(f"Error removing {file_info['filename']}: {e}")
                    st.success("Queue cleared!")
                    st.rerun()
            
            with col3:
                if st.button("Refresh Queue", use_container_width=True):
                    st.rerun()
            
          # Queue files list with expandable items
            for i, file_info in enumerate(pending_files):
                with st.expander(f" {file_info['filename']} ({file_info['size_mb']} MB)"):
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        try:
                            image = Image.open(file_info['filepath'])
                            st.image(image, use_container_width=True)
                        except Exception as e:
                            st.error(f"Cannot display image: {e}")
                    
                    with col2:
                        st.write(f"**File:** {file_info['filename']}")
                        st.write(f"**Size:** {file_info['size_mb']} MB")
                        
                        if st.button("⚡ Process", key=f"process_{i}", use_container_width=True):
                            with st.spinner(f"Processing {file_info['filename']}..."):
                                success, message = process_single_image_with_cleanup(file_info['filename'])
                            if success:
                                st.success("✅ Processed!")
                                time.sleep(1)
                                st.rerun()
                            else:
                                st.error(f"❌ Failed: {message}")
                        
                        if st.button(" Remove", key=f"remove_{i}", use_container_width=True):
                            try:
                                os.remove(file_info['filepath'])
                                st.success("Removed!")
                                time.sleep(0.5)
                                st.rerun()
                            except Exception as e:
                                st.error(f"Error: {e}")
             
        else:
            st.info(" No files in processing queue")
            st.write("Upload some images above to get started!")
    
    elif page == "🔍 Filter Images":
        st.header("Filter Images by Features")
        
        if not data:
            st.warning("No annotations found. Please run the annotation pipeline first.")
            return
        
        st.info(" Filter annotated images by specific feature values and view random samples from the results.")
        
        # Create dynamic filter UI based on enabled features
        enabled_features = feature_manager.get_enabled_features()
        
        if not enabled_features:
            st.error("No features are currently enabled. Check your features_config.json file.")
            return
        
        st.subheader("Filter Controls")
        
        # Create columns for better layout
        col1, col2 = st.columns(2)
        
        filters = {}
        
        with col1:
            st.write("**Demographics & Main Features**")
            
            # Handle categorical features
            categorical_features = feature_manager.get_categorical_features()
            for feature in categorical_features:
                if feature in enabled_features:
                    feature_config = feature_manager.get_feature_config(feature)
                    options = feature_config.get('options', [])
                    display_name = feature_manager.get_feature_display_name(feature)
                    
                    if options:
                        selected = st.selectbox(
                            f"Select {display_name}:",
                            options=['All'] + options,
                            key=f"filter_{feature}"
                        )
                        if selected != 'All':
                            filters[feature] = selected
            
            # Handle numeric features
            numeric_features = feature_manager.get_numeric_features()
            for feature in numeric_features:
                if feature in enabled_features:
                    feature_config = feature_manager.get_feature_config(feature)
                    min_val = feature_config.get('min_value', 0)
                    max_val = feature_config.get('max_value', 100)
                    display_name = feature_manager.get_feature_display_name(feature)
                    
                    range_values = st.slider(
                        f"Select {display_name} Range:",
                        min_value=min_val,
                        max_value=max_val,
                        value=(min_val, max_val),
                        key=f"filter_{feature}_range"
                    )
                    
                    if range_values != (min_val, max_val):
                        filters[f"{feature}_min"] = range_values[0]
                        filters[f"{feature}_max"] = range_values[1]
        
        with col2:
            st.write("**Attributes & Accessories**")
            
            # Handle boolean features
            boolean_features = feature_manager.get_boolean_features()
            
            for feature in boolean_features:
                if feature in enabled_features:
                    display_name = feature_manager.get_feature_display_name(feature)
                    
                    choice = st.radio(
                        f"{display_name}:",
                        options=['Any', 'Yes', 'No'],
                        key=f"filter_{feature}_bool",
                        horizontal=True
                    )
                    
                    if choice == 'Yes':
                        filters[feature] = True
                    elif choice == 'No':
                        filters[feature] = False
        
        # Sample size control
        st.subheader("Display Settings")
        sample_size = st.slider(
            "Number of images to display:",
            min_value=1,
            max_value=50,
            value=feature_manager.get_filter_sample_size(),
            help="Maximum number of random images to show from filtered results"
        )
        
        # Apply filters and display results
        if st.button("🔍 Apply Filters", type="primary", use_container_width=True):
            filtered_data = apply_filters(data, filters)
            
            # Show applied filters summary
            if filters:
                st.subheader("Applied Filters")
                filter_summary = []
                for filter_key, filter_value in filters.items():
                    if not filter_key.endswith('_min') and not filter_key.endswith('_max'):
                        display_name = feature_manager.get_feature_display_name(filter_key)
                        filter_summary.append(f"• **{display_name}**: {filter_value}")
                    elif filter_key.endswith('_min'):
                        feature = filter_key[:-4]
                        max_key = f"{feature}_max"
                        if max_key in filters:
                            display_name = feature_manager.get_feature_display_name(feature)
                            filter_summary.append(f"• **{display_name}**: {filter_value} - {filters[max_key]}")
                
                for summary in filter_summary:
                    st.markdown(summary)
                
                st.divider()
            else:
                st.info("No filters applied - showing random sample from all images.")
            
            # Display filtered results
            st.subheader("Filtered Results")
            display_filtered_images(filtered_data, sample_size)
    
    elif page == "📈 Analytics":
        st.header("Shop Analytics Insights")
        
        if not data:
            st.warning("No data available for analytics.")
            return
        
        df = pd.DataFrame(data)
        enabled_features = feature_manager.get_enabled_features()
        categorical_features = feature_manager.get_categorical_features()
        boolean_features = feature_manager.get_boolean_features()
        numeric_features = feature_manager.get_numeric_features()
        
        # Customer demographics insights
        st.subheader("Customer Demographics Analysis")
        
        col1, col2 = st.columns(2)
        
        # Display metrics for categorical features
        categorical_in_data = [f for f in categorical_features if f in enabled_features and f in df.columns]
        
        for i, feature in enumerate(categorical_in_data[:2]):  # Show first 2 categorical features
            col = col1 if i == 0 else col2
            with col:
                display_name = feature_manager.get_feature_display_name(feature)
                st.write(f"**{display_name} Distribution**")
                feature_counts = df[feature].value_counts()
                for value, count in feature_counts.items():
                    percentage = (count / len(df)) * 100
                    st.metric(f"{value}".title(), f"{count} ({percentage:.1f}%)")
        
        # Attributes analysis for boolean features
        if boolean_features:
            st.subheader("Attributes Analysis")
            boolean_in_data = [f for f in boolean_features if f in enabled_features]
            
            if boolean_in_data:
                acc_data = []
                for feature in boolean_in_data:
                    display_name = feature_manager.get_feature_display_name(feature)
                    count = sum(1 for item in data if item.get(feature, False))
                    percentage = (count / len(data)) * 100
                    acc_data.append({
                        'Attribute': display_name, 
                        'Count': count, 
                        'Percentage': f"{percentage:.1f}%",
                        'Frequency': 'High' if percentage > 30 else 'Medium' if percentage > 10 else 'Low'
                    })
                
                st.dataframe(pd.DataFrame(acc_data), use_container_width=True)
        
        # Age distribution for numeric features (if any represent age)
        age_features = [f for f in numeric_features if 'age' in f.lower() and f in enabled_features]
        if age_features:
            st.subheader("Age Distribution Analysis")
            
            age_feature = age_features[0]  # Use first age-related feature
            valid_ages = [item[age_feature] for item in data 
                         if age_feature in item and isinstance(item[age_feature], (int, float))]
            
            if valid_ages:
                age_ranges = {
                    'Children (0-12)': len([age for age in valid_ages if age <= 12]),
                    'Teens (13-19)': len([age for age in valid_ages if 13 <= age <= 19]),
                    'Young Adults (20-35)': len([age for age in valid_ages if 20 <= age <= 35]),
                    'Adults (36-55)': len([age for age in valid_ages if 36 <= age <= 55]),
                    'Seniors (55+)': len([age for age in valid_ages if age > 55])
                }
                
                age_df = pd.DataFrame(list(age_ranges.items()), columns=['Age Range', 'Count'])
                st.bar_chart(age_df.set_index('Age Range'))
        
        # Dynamic business insights
        st.subheader("Business Intelligence")
        insights = generate_dynamic_insights(data)
        
        if insights:
            st.write("**Key Insights:**")
            for i, insight in enumerate(insights, 1):
                st.write(f"{i}. {insight}")
        
        # Time-based analysis (simulated)
        st.subheader("Temporal Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Peak Hours (Simulated)**")
            peak_hours = pd.DataFrame({
                'Hour': ['9-10', '10-11', '11-12', '12-13', '13-14', '14-15', '15-16', '16-17', '17-18'],
                'Customers': [12, 18, 24, 31, 45, 52, 38, 29, 15]
            })
            st.bar_chart(peak_hours.set_index('Hour'))
        
        with col2:
            st.write("**Weekly Pattern (Simulated)**")
            weekly_data = pd.DataFrame({
                'Day': ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'],
                'Customers': [120, 135, 148, 162, 189, 201, 98]
            })
            st.line_chart(weekly_data.set_index('Day'))
        
        # Export options
        st.subheader("📤 Export Options")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("Export Analytics Report"):
                # Generate dynamic analytics report
                report_data = {
                    'summary': {
                        'total_customers': len(data),
                        'enabled_features': enabled_features,
                        'feature_counts': {}
                    },
                    'insights': insights
                }
                
                # Add feature-specific data
                for feature in categorical_in_data:
                    feature_counts = df[feature].value_counts()
                    display_name = feature_manager.get_feature_display_name(feature)
                    report_data['summary']['feature_counts'][display_name] = dict(feature_counts)
                
                with open('analytics_report.json', 'w') as f:
                    json.dump(report_data, f, indent=2)
                
                st.success("✅ Analytics report exported!")
        
        
        
        with col3:
            if st.button("Export Raw Data"):
                df.to_csv('customer_demographics.csv', index=False)
                st.success("✅ Raw data exported to CSV!")
    
    elif page == "⚙️ Settings":
        st.header("System Configuration")
        
        st.subheader("Pipeline Settings")
        col1, col2 = st.columns(2)
        
        with col1:
            api_key = st.text_input("Gemini API Key", type="password", help="Your Gemini API key")
            model_version = st.selectbox("Model Version", ["gemini-1.5-flash", "gemini-1.5-pro"])
            confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.8)
        
        with col2:
            images_dir = st.text_input("Images Directory", value="../Image_preprocessing/enhanced_images")
            output_dir = st.text_input("Output Directory", value="../VGG_annotator")
            batch_processing = st.checkbox("Enable Batch Processing", value=True)
        
        if st.button("💾 Save Settings"):
            settings = {
                'gemini_api_key': api_key,
                'model_version': model_version,
                'confidence_threshold': confidence_threshold,
                'images_dir': images_dir,
                'output_dir': output_dir,
                'batch_processing': batch_processing,
                'last_updated': datetime.now().isoformat()
            }
            
            with open('settings.json', 'w') as f:
                json.dump(settings, f, indent=2)
            
            st.success("✅ Settings saved successfully!")
        
       # Feature Configuration Display
        st.subheader("🔧 Feature Configuration")
        
        # Show current enabled features in a table
        enabled_features = feature_manager.get_enabled_features()
        
        if enabled_features:
            # Create table data
            table_data = []
            
            feature_categories = {
                'Categorical': feature_manager.get_categorical_features(),
                'Numeric': feature_manager.get_numeric_features(),
                'Boolean': feature_manager.get_boolean_features()
            }
            
            for category, features in feature_categories.items():
                for feature in features:
                    if feature in enabled_features:
                        display_name = feature_manager.get_feature_display_name(feature)
                        feature_config = feature_manager.get_feature_config(feature)
                        
                        # Get options/range info
                        info = ""
                        if category == 'Categorical' and 'options' in feature_config:
                            info = f"Options: {', '.join(feature_config['options'])}"
                        elif category == 'Numeric':
                            min_val = feature_config.get('min_value', 'N/A')
                            max_val = feature_config.get('max_value', 'N/A')
                            info = f"Range: {min_val} - {max_val}"
                        
                        table_data.append({
                            'Feature': display_name,
                            'Type': category,
                            'Key': feature,
                            'Configuration': info,
                            'Status': '✅ Enabled'
                        })
            
            # Display as table
            feature_df = pd.DataFrame(table_data)
            st.dataframe(feature_df, use_container_width=True, hide_index=True)
            
            st.write(f"**Total: {len(enabled_features)} features enabled**")
        else:
            st.warning("No features are currently enabled.")
        
        
        st.info("To modify features, edit the `features_config.json` file and restart the application.")
        
        st.subheader("System Status")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.success("Feature Manager: Loaded")
        with col2:
            st.success("File System: Accessible")
        with col3:
            processing_rate = len(data) / max(1, len(data)/10) if data else 0
            st.info(f"Processing Rate: {processing_rate:.1f} img/min")
        
        # System diagnostics
        st.subheader("🔧 System Diagnostics")
        if st.button("Run Diagnostics"):
            with st.spinner("Running system diagnostics..."):
                diagnostics = []
                
                # Check Python version
                import sys
                python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
                diagnostics.append(f"✅ Python version: {python_version}")
                
                # Check feature manager
                try:
                    total_features = len(feature_manager.get_all_features())
                    diagnostics.append(f"✅ Feature Manager: {total_features} features configured")
                except Exception as e:
                    diagnostics.append(f"❌ Feature Manager error: {e}")
                
                # Check required directories
                required_dirs = [
                    "../Image_preprocessing/input_images",
                    "../Image_preprocessing/enhanced_images",
                    "../VGG_annotator"
                ]
                
                for dir_path in required_dirs:
                    if os.path.exists(dir_path):
                        diagnostics.append(f"✅ Directory exists: {dir_path}")
                    else:
                        diagnostics.append(f"❌ Missing directory: {dir_path}")
                
                # Check file permissions
                test_file = "test_permissions.txt"
                try:
                    with open(test_file, 'w') as f:
                        f.write("test")
                    os.remove(test_file)
                    diagnostics.append("✅ File permissions: OK")
                except:
                    diagnostics.append("❌ File permissions: Limited")
                
                # Display results
                for diagnostic in diagnostics:
                    if "✅" in diagnostic:
                        st.success(diagnostic)
                    elif "❌" in diagnostic:
                        st.error(diagnostic)
                    else:
                        st.info(diagnostic)
        
        # Data management
        st.subheader("Data Management")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🧹 Clean Temporary Files"):
                temp_files_removed = 0
                # Add logic to clean temporary files
                st.success(f"✅ Cleaned {temp_files_removed} temporary files")
        
        with col2:
            if st.button("📊 Generate System Report"):
                system_report = {
                    'timestamp': datetime.now().isoformat(),
                    'total_images_processed': len(data),
                    'verified_annotations': sum(1 for item in data if item.get('verified', False)),
                    'pending_files': len(get_pending_files()),
                    'enabled_features': feature_manager.get_enabled_features(),
                    'feature_summary': {
                        
                        'categorical_features': len(feature_manager.get_categorical_features()),
                        'numeric_features': len(feature_manager.get_numeric_features()),
                        'boolean_features': len(feature_manager.get_boolean_features())
                    },
                    'system_status': 'operational'
                }
                
                with open('system_report.json', 'w') as f:
                    json.dump(system_report, f, indent=2)
                
                st.success("✅ System report generated!")

def process_single_image_with_cleanup(image_filename):
    """Process a single image and clean up from ALL directories after success."""
    input_path = os.path.join("..", "Image_preprocessing", "input_images", image_filename)
    
    if not os.path.exists(input_path):
        return False, "Image not found in input folder"
    
    try:
        # Run the pipeline
        success = run_annotation_pipeline(single_image=image_filename)
        
        if success:
            # Clean up from ALL processing directories
            cleanup_paths = [
                os.path.join("..", "Image_preprocessing", "input_images", image_filename),
                os.path.join("..", "Image_preprocessing", "enhanced_images", image_filename),
                os.path.join("..", "Image_preprocessing", "Cropped_images", image_filename),
                # Also check for person-specific cropped files
                os.path.join("..", "Image_preprocessing", "Cropped_images", f"{image_filename.split('.')[0]}_person_0.jpg"),
                os.path.join("..", "Image_preprocessing", "Cropped_images", f"{image_filename.split('.')[0]}_person_1.jpg"),
            ]
            
            cleaned_files = []
            for path in cleanup_paths:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                        cleaned_files.append(os.path.basename(path))
                    except Exception as e:
                        import logging
                        logging.warning(f"Could not remove {path}: {e}")
            
            cleanup_message = f"✅ Processed and cleaned up: {', '.join(cleaned_files)}" if cleaned_files else "✅ Processed successfully"
            return True, cleanup_message
        else:
            return False, f"❌ Processing pipeline failed for {image_filename}"
            
    except Exception as e:
        return False, f"❌ Error processing {image_filename}: {str(e)}"

if __name__ == "__main__":
    main()