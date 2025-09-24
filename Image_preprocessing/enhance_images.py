import cv2
import numpy as np
import os

# Input and output folders
input_folder = "cropped_images"
output_folder = "enhanced_images"

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

def enhance_image(img):
    # Resize to standard size
    img = cv2.resize(img, (256, 256))

    # Convert to LAB color space to enhance contrast without affecting color
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Apply CLAHE to the L-channel (brightness)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)

    # Merge channels back
    lab = cv2.merge((l_eq, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Sharpen the image slightly
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    enhanced = cv2.filter2D(enhanced, -1, kernel)

    return enhanced

def enhance_all_images():
    print(" Enhancing images...")

    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)

            img = cv2.imread(input_path)
            if img is None:
                print(f"Could not load image: {filename}")
                continue

            enhanced_img = enhance_image(img)
            cv2.imwrite(output_path, enhanced_img)
            print(f"Enhanced and saved: {output_path}")
            
    print("Enhancement complete! Check the 'enhanced_images' folder.")

if __name__ == "__main__":
    enhance_all_images()