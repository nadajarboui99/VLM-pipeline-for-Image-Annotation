import cv2
import os
from ultralytics import YOLO

# Load YOLOv8 nano model (pretrained on COCO)
model = YOLO("yolov8n.pt")  # 'n' = nano (fastest and lightest)

# Input and output paths
input_folder = "input_images"
output_folder = "cropped_images"

# Make sure output folder exists
os.makedirs(output_folder, exist_ok=True)

# Class ID for 'person' in COCO dataset
PERSON_CLASS_ID = 0

def detect_and_crop_people(image_path, output_dir):
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f" Unable to load image: {image_path}")
        return

    # Run inference
    results = model(img, verbose=False)

    # Loop through detected boxes
    for idx, box in enumerate(results[0].boxes):
        if box.cls.item() == PERSON_CLASS_ID:  # Only 'person' class
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_crop = img[y1:y2, x1:x2]

            # Save cropped person
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            output_path = os.path.join(output_dir, f"{base_name}_person_{idx}.jpg")
            cv2.imwrite(output_path, person_crop)
            print(f" Saved: {output_path}")
    
# ========================
# ====== USAGE AREA ======
# ========================

if __name__ == "__main__":
    print(" Detecting people and saving full-body crops...")

    # Process all images in input folder
    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(input_folder, filename)
            detect_and_crop_people(image_path, output_folder)

    print(" Done! Check the 'cropped_images' folder.")
