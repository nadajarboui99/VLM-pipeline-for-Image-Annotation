import os
import json
import logging
import base64
import requests
from PIL import Image
import io
from feature_manager import FeatureManager
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Initialize feature manager
feature_manager = FeatureManager()

# Configure logging for pipeline monitoring
log_dir = '../VGG_annotator'
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(log_dir, 'annotation_pipeline.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Gemini API configuration - Use environment variable for security
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is not set. Please check your .env file.")

GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent"

# Directory paths
CROPPED_IMAGES_DIR = "../Image_preprocessing/enhanced_images"
OUTPUT_ANNOTATIONS_DIR = "../VGG_annotator"
os.makedirs(OUTPUT_ANNOTATIONS_DIR, exist_ok=True)

def encode_image(image_path):
    """Encode image to base64 for Gemini API."""
    try:
        with open(image_path, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode('utf-8')
        logging.info(f"Successfully encoded image: {image_path}")
        return encoded
    except Exception as e:
        logging.error(f"Failed to encode image {image_path}: {str(e)}")
        return None

def call_gemini_api(image_path, prompt):
    """Send cropped image to Gemini API and get annotations."""
    encoded_image = encode_image(image_path)
    if not encoded_image:
        return None

    # FIXED: Use correct Gemini API authentication
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY
    }

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": encoded_image
                        }
                    }
                ]
            }
        ]
    }

    try:
        response = requests.post(GEMINI_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        annotations = result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        logging.info(f"Gemini API response for {image_path}: {annotations}")
        return annotations
    except Exception as e:
        logging.error(f"Gemini API call failed for {image_path}: {str(e)}")
        return None

def parse_gemini_response(response_text):
    """Parse Gemini API response to extract structured annotations."""
    try:
        # Clean up the response text in case it has markdown formatting
        clean_text = response_text.strip()
        if clean_text.startswith('```json'):
            clean_text = clean_text[7:]  # Remove ```json
        if clean_text.endswith('```'):
            clean_text = clean_text[:-3]  # Remove ```
        clean_text = clean_text.strip()
        
        # Parse JSON
        annotations = json.loads(clean_text)
        
        # Dynamic validation based on enabled features
        enabled_features = feature_manager.get_enabled_features()
        required_features = [name for name in enabled_features 
                           if feature_manager.get_feature_config(name).get('required', False)]
        
        # Check for required features
        missing_features = []
        for feature in required_features:
            if feature not in annotations and feature not in annotations.get('attributes', {}):
                missing_features.append(feature)
        
        if missing_features:
            logging.error(f"Missing required features in response: {missing_features}")
            return {}
        
        # Validate boolean attributes if they exist
        boolean_features = feature_manager.get_boolean_features()
        if boolean_features and 'attributes' not in annotations:
            logging.error(f"Missing attributes section for boolean features: {boolean_features}")
            return {}
        
        return annotations
    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse JSON response: {response_text}, Error: {str(e)}")
        return {}
    except Exception as e:
        logging.error(f"Unexpected error parsing response: {str(e)}")
        return {}

def generate_vgg_annotation(image_path, annotations):
    """Generate VGG-compatible annotation JSON using dynamic features."""
    filename = os.path.basename(image_path)
    try:
        image = Image.open(image_path)
        width, height = image.size
    except Exception as e:
        logging.error(f"Could not get image dimensions for {image_path}: {str(e)}")
        width, height = 0, 0
    
    # Use feature manager to export VGG attributes
    region_attributes = feature_manager.export_vgg_attributes(annotations)
    
    vgg_annotation = {
        filename: {
            "fileref": "",
            "size": os.path.getsize(image_path),
            "filename": filename,
            "base64_img_data": "",
            "file_attributes": {},
            "regions": {
                "0": {
                    "shape_attributes": {
                        "name": "rect",
                        "x": 0,
                        "y": 0,
                        "width": width,
                        "height": height
                    },
                    "region_attributes": region_attributes
                }
            }
        }
    }
    return vgg_annotation

def save_vgg_annotation(vgg_annotation, output_path):
    """Save VGG annotation to JSON file."""
    try:
        with open(output_path, 'w') as f:
            json.dump(vgg_annotation, f, indent=4)
        logging.info(f"Saved VGG annotation to {output_path}")
    except Exception as e:
        logging.error(f"Failed to save VGG annotation to {output_path}: {str(e)}")

def process_image(image_path, prompt):
    """Process a single cropped image through the pipeline."""
    logging.info(f"Processing image: {image_path}")
    
    # Step 1: Call Gemini API
    gemini_response = call_gemini_api(image_path, prompt)
    if not gemini_response:
        logging.warning(f"No Gemini response for {image_path}")
        return
    
    # Step 2: Parse Gemini response
    annotations = parse_gemini_response(gemini_response)
    if not annotations:
        logging.warning(f"No valid annotations parsed for {image_path}")
        return
    
    # Step 3: Generate VGG annotation
    vgg_annotation = generate_vgg_annotation(image_path, annotations)
    
    # Step 4: Save VGG annotation
    output_path = os.path.join(OUTPUT_ANNOTATIONS_DIR, f"{os.path.splitext(os.path.basename(image_path))[0]}_vgg.json")
    save_vgg_annotation(vgg_annotation, output_path)

def main():
    """Main function to process all cropped images."""
    # Generate dynamic prompt based on enabled features
    prompt = feature_manager.generate_prompt()
    
    print("Using dynamic feature configuration:")
    print(f"Enabled features: {feature_manager.get_enabled_features()}")
    print(f"Boolean features: {feature_manager.get_boolean_features()}")
    print(f"Categorical features: {feature_manager.get_categorical_features()}")
    print("="*50)
    
    # Check if input directory exists
    if not os.path.exists(CROPPED_IMAGES_DIR):
        logging.error(f"Input directory {CROPPED_IMAGES_DIR} does not exist")
        print(f"Error: Directory '{CROPPED_IMAGES_DIR}' not found. Please create it and add images.")
        return
    
    # Get list of image files
    image_files = [f for f in os.listdir(CROPPED_IMAGES_DIR) if f.endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'))]
    
    if not image_files:
        logging.warning(f"No image files found in {CROPPED_IMAGES_DIR}")
        print(f"No image files found in '{CROPPED_IMAGES_DIR}' directory.")
        return
    
    print(f"Found {len(image_files)} images to process...")
    
    # Process each image
    for i, image_file in enumerate(image_files, 1):
        print(f"Processing {i}/{len(image_files)}: {image_file}")
        image_path = os.path.join(CROPPED_IMAGES_DIR, image_file)
        process_image(image_path, prompt)
    
    print(f"Processing complete! Check '{OUTPUT_ANNOTATIONS_DIR}' for results.")
    print(f"Check 'annotation_pipeline.log' for detailed logs.")

if __name__ == "__main__":
    main()