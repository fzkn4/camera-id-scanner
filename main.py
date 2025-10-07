"""
ID Number Detection System
Main script for detecting and recognizing ID numbers from images
"""

import cv2
import torch
import numpy as np
from ultralytics import YOLO
import easyocr
from paddleocr import PaddleOCR
import pandas as pd
import os
from datetime import datetime
import re

class IDNumberDetector:
    def __init__(self, model_path='models/id_detection_model.pt'):
        """
        Initialize the ID Number Detection System
        
        Args:
            model_path (str): Path to the trained YOLO model
        """
        self.model_path = model_path
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Initialize YOLO model
        try:
            self.yolo_model = YOLO(model_path)
            print(f"YOLO model loaded from {model_path}")
        except:
            print("Warning: Custom model not found. Using YOLOv8n as fallback.")
            self.yolo_model = YOLO('yolov8n.pt')
        
        # Initialize OCR readers
        self.easyocr_reader = easyocr.Reader(['en'])
        self.paddleocr_reader = PaddleOCR(use_angle_cls=True, lang='en')
        
        # Results storage
        self.results = []
        
    def detect_id_regions(self, image_path):
        """
        Detect ID number regions in the image using YOLO
        
        Args:
            image_path (str): Path to the input image
            
        Returns:
            list: List of detected bounding boxes and confidence scores
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Run YOLO detection
        results = self.yolo_model(image)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(confidence),
                        'class_id': class_id
                    })
        
        return detections, image
    
    def detect_id_regions_from_frame(self, frame):
        """
        Detect ID number regions in a frame using YOLO
        
        Args:
            frame: OpenCV frame (numpy array)
            
        Returns:
            list: List of detected bounding boxes and confidence scores
        """
        # Run YOLO detection on frame
        results = self.yolo_model(frame)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(confidence),
                        'class_id': class_id
                    })
        
        return detections, frame
    
    def extract_id_text(self, image, bbox):
        """
        Extract text from the detected ID region using OCR
        
        Args:
            image: Input image
            bbox: Bounding box coordinates [x1, y1, x2, y2]
            
        Returns:
            str: Extracted text
        """
        x1, y1, x2, y2 = bbox
        
        # Crop the ID region
        id_region = image[y1:y2, x1:x2]
        
        if id_region.size == 0:
            return ""
        
        # Preprocess the image for better OCR
        processed_region = self.preprocess_image(id_region)
        
        # Try EasyOCR first
        easyocr_text = self.extract_with_easyocr(processed_region)
        
        # Try PaddleOCR as backup
        paddleocr_text = self.extract_with_paddleocr(processed_region)
        
        # Choose the best result
        best_text = self.choose_best_ocr_result(easyocr_text, paddleocr_text)
        
        return best_text
    
    def preprocess_image(self, image):
        """
        Preprocess image for better OCR results
        
        Args:
            image: Input image
            
        Returns:
            numpy.ndarray: Preprocessed image
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Morphological operations to clean up
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        return cleaned
    
    def extract_with_easyocr(self, image):
        """
        Extract text using EasyOCR
        
        Args:
            image: Preprocessed image
            
        Returns:
            str: Extracted text
        """
        try:
            results = self.easyocr_reader.readtext(image)
            text = ' '.join([result[1] for result in results])
            return text.strip()
        except Exception as e:
            print(f"EasyOCR error: {e}")
            return ""
    
    def extract_with_paddleocr(self, image):
        """
        Extract text using PaddleOCR
        
        Args:
            image: Preprocessed image
            
        Returns:
            str: Extracted text
        """
        try:
            results = self.paddleocr_reader.ocr(image, cls=True)
            if results and results[0]:
                text = ' '.join([line[1][0] for line in results[0]])
                return text.strip()
            return ""
        except Exception as e:
            print(f"PaddleOCR error: {e}")
            return ""
    
    def choose_best_ocr_result(self, easyocr_text, paddleocr_text):
        """
        Choose the best OCR result based on length and character validation
        
        Args:
            easyocr_text (str): Text from EasyOCR
            paddleocr_text (str): Text from PaddleOCR
            
        Returns:
            str: Best text result
        """
        # Simple heuristic: choose the longer, more valid text
        easyocr_valid = self.validate_id_text(easyocr_text)
        paddleocr_valid = self.validate_id_text(paddleocr_text)
        
        if easyocr_valid and paddleocr_valid:
            return easyocr_text if len(easyocr_text) >= len(paddleocr_text) else paddleocr_text
        elif easyocr_valid:
            return easyocr_text
        elif paddleocr_valid:
            return paddleocr_text
        else:
            return easyocr_text if easyocr_text else paddleocr_text
    
    def validate_id_text(self, text):
        """
        Validate if the extracted text looks like a valid ID number
        
        Args:
            text (str): Extracted text
            
        Returns:
            bool: True if text appears to be a valid ID
        """
        if not text:
            return False
        
        # Remove spaces and special characters for validation
        clean_text = re.sub(r'[^A-Za-z0-9]', '', text)
        
        # Check if it has reasonable length (adjust based on your ID format)
        if len(clean_text) < 3 or len(clean_text) > 20:
            return False
        
        # Check if it contains at least some alphanumeric characters
        if not re.search(r'[A-Za-z0-9]', clean_text):
            return False
        
        return True
    
    def process_image(self, image_path, save_results=True):
        """
        Process a single image to detect and extract ID numbers
        
        Args:
            image_path (str): Path to the input image
            save_results (bool): Whether to save results to CSV
            
        Returns:
            dict: Processing results
        """
        print(f"Processing image: {image_path}")
        
        # Detect ID regions
        detections, image = self.detect_id_regions(image_path)
        
        results = {
            'image_path': image_path,
            'timestamp': datetime.now().isoformat(),
            'detections': []
        }
        
        for i, detection in enumerate(detections):
            bbox = detection['bbox']
            confidence = detection['confidence']
            
            # Extract text from the detected region
            extracted_text = self.extract_id_text(image, bbox)
            
            detection_result = {
                'detection_id': i + 1,
                'bbox': bbox,
                'confidence': confidence,
                'extracted_text': extracted_text,
                'is_valid': self.validate_id_text(extracted_text)
            }
            
            results['detections'].append(detection_result)
            print(f"Detection {i+1}: {extracted_text} (confidence: {confidence:.2f})")
        
        # Store results
        self.results.append(results)
        
        # Save to CSV if requested
        if save_results:
            self.save_results_to_csv()
        
        return results
    
    def save_results_to_csv(self, filename='id_detection_results.csv'):
        """
        Save detection results to CSV file
        
        Args:
            filename (str): Output CSV filename
        """
        if not self.results:
            return
        
        # Flatten results for CSV
        csv_data = []
        for result in self.results:
            for detection in result['detections']:
                csv_data.append({
                    'image_path': result['image_path'],
                    'timestamp': result['timestamp'],
                    'detection_id': detection['detection_id'],
                    'bbox_x1': detection['bbox'][0],
                    'bbox_y1': detection['bbox'][1],
                    'bbox_x2': detection['bbox'][2],
                    'bbox_y2': detection['bbox'][3],
                    'confidence': detection['confidence'],
                    'extracted_text': detection['extracted_text'],
                    'is_valid': detection['is_valid']
                })
        
        # Save to CSV
        df = pd.DataFrame(csv_data)
        df.to_csv(filename, index=False)
        print(f"Results saved to {filename}")
    
    def visualize_results(self, image_path, output_path=None):
        """
        Visualize detection results on the image
        
        Args:
            image_path (str): Path to the input image
            output_path (str): Path to save the output image
        """
        # Find results for this image
        image_results = None
        for result in self.results:
            if result['image_path'] == image_path:
                image_results = result
                break
        
        if not image_results:
            print("No results found for this image")
            return
        
        # Load image
        image = cv2.imread(image_path)
        
        # Draw bounding boxes and text
        for detection in image_results['detections']:
            bbox = detection['bbox']
            text = detection['extracted_text']
            confidence = detection['confidence']
            is_valid = detection['is_valid']
            
            x1, y1, x2, y2 = bbox
            
            # Choose color based on validity
            color = (0, 255, 0) if is_valid else (0, 0, 255)
            
            # Draw bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # Draw text
            label = f"{text} ({confidence:.2f})"
            cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Save or display image
        if output_path:
            cv2.imwrite(output_path, image)
            print(f"Visualization saved to {output_path}")
        else:
            cv2.imshow('ID Detection Results', image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

