# Task 03 — Python Code and Sample Results

## Contents
- `task03.py`: complete Google Colab program for document preprocessing, OCR, boundary candidate visualization, MediaPipe face detection, ORB feature extraction/matching, CSV reports, and ZIP packaging.
- `input_documents/sample_document.png`: synthetic sample application form.
- `sample_results/`: example document preprocessing images, OCR text, and CSV report.

## Run in Google Colab
1. Upload `task03.py` to Google Colab.
2. Install dependencies in a cell:
   `!pip install -q opencv-contrib-python-headless==4.10.0.84 mediapipe==0.10.21 pytesseract pandas matplotlib`
3. Install Tesseract:
   `!apt-get -qq update && apt-get -qq install -y tesseract-ocr`
4. Run the script. It asks for optional document uploads, then asks for two consented facial images.
5. It creates and downloads `Task03_Results.zip`.

## Note about sample results
The sample document and OCR/preprocessing outputs are generated from fictional data. Face outputs are not fabricated; they require two actual consented face images to run the detector and feature comparison.

ORB matching is a local visual-feature demonstration, not secure biometric identification or proof that two images show the same person.
