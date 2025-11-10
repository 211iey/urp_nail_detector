
import os
import pandas as pd
import cv2
import ast
from sklearn.model_selection import train_test_split
import numpy as np

def convert_to_yolo(box, img_width, img_height):
    """Converts bounding box from [xmin, ymin, xmax, ymax] to YOLO format."""
    xmin, ymin, xmax, ymax = box
    x_center = ((xmin + xmax) / 2) / img_width
    y_center = ((ymin + ymax) / 2) / img_height
    width = (xmax - xmin) / img_width
    height = (ymax - ymin) / img_height
    return x_center, y_center, width, height

def process_data(csv_path, img_dir, label_dir):
    """
    Reads CSV, processes images to create YOLO labels, and returns a list of image paths.
    """
    # Create label directory if it doesn't exist
    if not os.path.exists(label_dir):
        os.makedirs(label_dir)
        print(f"Created directory: {label_dir}")

    df = pd.read_csv(csv_path)
    
    # Drop rows where NAIL_BOUNDING_BOXES is NaN or not a valid string
    df.dropna(subset=['NAIL_BOUNDING_BOXES'], inplace=True)
    
    processed_image_paths = []
    
    for index, row in df.iterrows():
        patient_id = row['PATIENT_ID']
        
        # Handle both integer and float patient_ids
        if isinstance(patient_id, float) and patient_id.is_integer():
            patient_id = int(patient_id)
        
        img_name = f"{patient_id}.jpg"
        img_path = os.path.join(img_dir, img_name)
        label_path = os.path.join(label_dir, f"{patient_id}.txt")

        if not os.path.exists(img_path):
            # print(f"Image not found, skipping: {img_path}")
            continue

        try:
            # Read image to get dimensions
            img = cv2.imread(img_path)
            if img is None:
                # print(f"Could not read image, skipping: {img_path}")
                continue
            img_height, img_width, _ = img.shape

            # Safely evaluate the string representation of the list
            boxes_str = row['NAIL_BOUNDING_BOXES']
            boxes = ast.literal_eval(boxes_str)

            if not isinstance(boxes, list) or not boxes:
                continue

            with open(label_path, 'w') as f:
                for box in boxes:
                    # Assuming class 'nail' is class 0
                    yolo_box = convert_to_yolo(box, img_width, img_height)
                    f.write(f"0 {yolo_box[0]} {yolo_box[1]} {yolo_box[2]} {yolo_box[3]}\n")
            
            # Add absolute path of the image for train/val lists
            processed_image_paths.append(os.path.abspath(img_path))

        except (ValueError, SyntaxError) as e:
            # print(f"Could not parse boxes for patient {patient_id}, error: {e}")
            continue
        except Exception as e:
            # print(f"An unexpected error occurred for patient {patient_id}: {e}")
            continue
            
    return processed_image_paths

def main():
    # Using relative paths from the script's location
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir) # Assumes script is in urp_nail_detector
    
    csv_path = os.path.join(project_root, 'data1', 'metadata.csv')
    img_dir = os.path.join(project_root, 'data1', 'photo')
    label_dir = os.path.join(project_root, 'data1', 'labels')
    
    print("Starting data processing...")
    
    # Process data and get a list of all valid image paths
    all_image_paths = process_data(csv_path, img_dir, label_dir)
    
    if not all_image_paths:
        print("No images were processed. Please check CSV and image paths.")
        return

    # Split data into training and validation sets (80% train, 20% val)
    train_paths, val_paths = train_test_split(all_image_paths, test_size=0.2, random_state=42)

    # Define paths for train.txt and val.txt inside the data1 directory
    train_txt_path = os.path.join(project_root, 'data1', 'train.txt')
    val_txt_path = os.path.join(project_root, 'data1', 'val.txt')

    # Write the file lists
    with open(train_txt_path, 'w') as f:
        for path in train_paths:
            f.write(f"{path}\n")
            
    with open(val_txt_path, 'w') as f:
        for path in val_paths:
            f.write(f"{path}\n")

    print(f"\nProcessing complete.")
    print(f"Total images processed: {len(all_image_paths)}")
    print(f"Number of training images: {len(train_paths)}")
    print(f"Number of validation images: {len(val_paths)}")
    print(f"Label files created in: {os.path.abspath(label_dir)}")
    print(f"Training list created at: {os.path.abspath(train_txt_path)}")
    print(f"Validation list created at: {os.path.abspath(val_txt_path)}")

if __name__ == '__main__':
    main()
