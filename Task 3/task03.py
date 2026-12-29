# TASK 3: INTELLIGENT DOCUMENT RECOGNITION AND BIOMETRIC FEATURE DEMONSTRATION
# Run in Google Colab. Upload document images, then two consented face images.
# Face matching uses ORB local features; it is NOT identity verification.

# In Colab, run this file in a cell or upload it and execute:
# !pip install -q opencv-contrib-python-headless==4.10.0.84 mediapipe==0.10.21 pytesseract pandas matplotlib
# !apt-get -qq update && apt-get -qq install -y tesseract-ocr

import os, sys, subprocess, zipfile
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pytesseract
from google.colab import files

BASE = "/content/Task03"
DOCS = os.path.join(BASE, "input_documents")
FACES = os.path.join(BASE, "face_samples")
OUT = os.path.join(BASE, "output_images")
for d in (DOCS, FACES, OUT):
    os.makedirs(d, exist_ok=True)

def show(title, image, is_gray=False):
    plt.figure(figsize=(8, 5))
    if is_gray:
        plt.imshow(image, cmap="gray")
    else:
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()

# Create a synthetic sample form so the notebook can run even without a document upload.
sample = np.full((1000, 800, 3), 255, dtype=np.uint8)
cv2.putText(sample, "SAMPLE APPLICATION FORM", (70, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,0,0), 2)
fields = [
    "Applicant Name: Arun Kumar",
    "Application No: DEM01024",
    "Department: Urban Services",
    "City: Chennai",
    "Purpose: Registration"
]
y = 220
for line in fields:
    cv2.putText(sample, line, (70, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (0,0,0), 2)
    y += 85
cv2.rectangle(sample, (560, 620), (730, 850), (0,0,0), 2)
cv2.putText(sample, "PHOTO", (610, 745), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0,0,0), 2)
sample_file = os.path.join(DOCS, "sample_document.png")
cv2.imwrite(sample_file, sample)

print("Upload any additional JPG/JPEG/PNG document images (optional).")
uploaded_docs = files.upload()
doc_paths = [sample_file]
for name, data in uploaded_docs.items():
    if name.lower().endswith((".png", ".jpg", ".jpeg")):
        path = os.path.join(DOCS, os.path.basename(name))
        with open(path, "wb") as f:
            f.write(data)
        doc_paths.append(path)

doc_rows = []
for path in doc_paths:
    image = cv2.imread(path)
    if image is None:
        print("Could not read:", path)
        continue
    h, w = image.shape[:2]
    if w > 1600:
        image = cv2.resize(image, (1600, int(h * 1600 / w)))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 11
    )

    # Conservative skew correction based on foreground pixels.
    corrected = binary.copy()
    coords = np.column_stack(np.where(binary < 128))
    if len(coords) > 100:
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if 0.5 < abs(angle) < 15:
            hh, ww = binary.shape
            M = cv2.getRotationMatrix2D((ww//2, hh//2), angle, 1.0)
            corrected = cv2.warpAffine(
                binary, M, (ww, hh), flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT, borderValue=255
            )

    stem = os.path.splitext(os.path.basename(path))[0]
    cv2.imwrite(os.path.join(OUT, stem+"_grayscale.png"), gray)
    cv2.imwrite(os.path.join(OUT, stem+"_denoised.png"), denoised)
    cv2.imwrite(os.path.join(OUT, stem+"_binary.png"), binary)
    cv2.imwrite(os.path.join(OUT, stem+"_corrected.png"), corrected)

    # Contour visualization (candidate contours, not guaranteed page corners).
    edges = cv2.Canny(corrected, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boundary = image.copy()
    valid = [c for c in contours if cv2.contourArea(c) > 1000]
    if valid:
        cv2.drawContours(boundary, [max(valid, key=cv2.contourArea)],
                         -1, (0,255,0), 3)
    cv2.imwrite(os.path.join(OUT, stem+"_boundary.png"), boundary)

    text = pytesseract.image_to_string(corrected, config="--psm 6")
    with open(os.path.join(OUT, stem+"_OCR.txt"), "w",
              encoding="utf-8") as f:
        f.write(text)
    print(f"\nOCR TEXT — {os.path.basename(path)}\n{text}")
    show("Original document", image)
    show("Grayscale", gray, True)
    show("Denoised", denoised, True)
    show("Thresholded", binary, True)
    show("Boundary candidates", boundary)
    doc_rows.append({
        "Document": os.path.basename(path),
        "Extracted Characters": len(text),
        "Extracted Words": len(text.split()),
        "Status": "Processed"
    })

pd.DataFrame(doc_rows).to_csv(
    os.path.join(BASE, "document_processing_report.csv"), index=False
)

print("\nUpload two clear, front-facing facial images for the feature demo.")
print("Use images only with the subjects' permission.")
uploaded_faces = files.upload()
face_paths = []
for name, data in uploaded_faces.items():
    if name.lower().endswith((".png", ".jpg", ".jpeg")):
        path = os.path.join(FACES, os.path.basename(name))
        with open(path, "wb") as f:
            f.write(data)
        face_paths.append(path)

mp_face = mp.solutions.face_detection
orb = cv2.ORB_create(nfeatures=500)
face_rows, face_items = [], []

with mp_face.FaceDetection(
    model_selection=1, min_detection_confidence=0.5
) as detector:
    for path in face_paths:
        image = cv2.imread(path)
        if image is None:
            continue
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = detector.process(rgb)
        annotated = image.copy()
        detections = result.detections or []
        print(f"{os.path.basename(path)}: {len(detections)} face(s)")
        H, W = image.shape[:2]

        for idx, detection in enumerate(detections):
            box = detection.location_data.relative_bounding_box
            x = max(0, int(box.xmin * W))
            y = max(0, int(box.ymin * H))
            bw = min(W-x, int(box.width * W))
            bh = min(H-y, int(box.height * H))
            if bw <= 0 or bh <= 0:
                continue
            cv2.rectangle(annotated, (x,y), (x+bw,y+bh),
                          (0,255,0), 2)
            crop = image[y:y+bh, x:x+bw]
            gray_face = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            keypoints, descriptors = orb.detectAndCompute(gray_face, None)
            count = len(keypoints) if keypoints is not None else 0
            face_rows.append({
                "Image": os.path.basename(path),
                "Face Number": idx+1,
                "ORB Features": count
            })
            face_items.append({
                "image": os.path.basename(path),
                "crop": gray_face,
                "keypoints": keypoints,
                "descriptors": descriptors
            })
        cv2.imwrite(os.path.join(OUT, os.path.basename(path)+"_detected.png"),
                    annotated)
        show("MediaPipe face detection", annotated)

pd.DataFrame(face_rows, columns=[
    "Image", "Face Number", "ORB Features"
]).to_csv(os.path.join(BASE, "face_feature_report.csv"), index=False)

# Compare the first detected face from each of the first two distinct images.
distinct = []
for item in face_items:
    if item["image"] not in distinct:
        distinct.append(item["image"])
matching_rows = []
if len(distinct) >= 2:
    a = next(v for v in face_items if v["image"] == distinct[0])
    b = next(v for v in face_items if v["image"] == distinct[1])
    if a["descriptors"] is not None and b["descriptors"] is not None:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(matcher.match(a["descriptors"], b["descriptors"]),
                         key=lambda m: m.distance)
        visual = cv2.drawMatches(
            a["crop"], a["keypoints"], b["crop"], b["keypoints"],
            matches[:30], None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        cv2.imwrite(os.path.join(OUT, "ORB_feature_matching.png"), visual)
        show("ORB local feature matching", visual)
        avg = float(np.mean([m.distance for m in matches])) if matches else None
        matching_rows.append({
            "Image 1": a["image"], "Image 2": b["image"],
            "Feature Matches": len(matches),
            "Average Descriptor Distance": avg,
            "Note": "Local feature comparison only; not identity verification"
        })
        print("Feature matches:", len(matches),
              "| Average descriptor distance:", avg)
    else:
        print("Not enough ORB descriptors to match these faces.")
else:
    print("Upload two images with detectable faces to generate matching output.")

pd.DataFrame(matching_rows, columns=[
    "Image 1", "Image 2", "Feature Matches",
    "Average Descriptor Distance", "Note"
]).to_csv(os.path.join(BASE, "feature_matching_report.csv"), index=False)

# Package generated results.
zip_path = "/content/Task03_Results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, names in os.walk(BASE):
        for name in names:
            full = os.path.join(root, name)
            z.write(full, os.path.relpath(full, BASE))

print("\nTASK 3 COMPLETED. Downloading Task03_Results.zip")
files.download(zip_path)
