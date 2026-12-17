#-----------------------------------------------
# PhotoAnalyzer - analyzes photos and create a
#                 report with metadata
#-----------------------------------------------
# Version 1.00 - © 2026, Rui Pinto
# License: CC BY-NC-ND 4.0
#-----------------------------------------------

#!/usr/bin/env python3
"""
photo_analyzer.py - it reads photos and displays/exports the information it can extract.

Extract:
  - basic data (format, size, color mode)
  - EXIF metadata (camera, date, settings)
  - GPS coordinates (if available) + link to the map
  - text in the image (OCR, optional)
  - QR codes (optional)
  - detected objects (YOLO, optional, with --objects)

Installation:
  pip install pillow                      # mandatory
  pip install pytesseract                 # optional (OCR) - requires Tesseract to be installed on the system
  pip install opencv-python               # optional (QR codes)
  pip install ultralytics                 # optional (objets detection; download the template the first time)
  pip install pillow-heif                 # optional (iPhone's HEIC photos)

Use:
  python photo_analyzer.py photo.jpg
  python photo_analyzer.py photo_folder/ --objects
  python photo_analyzer.py photo_folder/ --json results.json --csv results.csv
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from PIL import ExifTags, Image

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".webp", ".heic"}

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass


# ----------------------------------------------------------------- EXIF / GPS
def clean(value):
    """Converts EXIF values to simple data types (str, float, tuples)."""
    if isinstance(value, bytes):
        return value.decode(errorrs="replace").strip("\x00")
    if isinstance(value, (tuple, list)):
        return tuple(clean(v) for v in value)
    if hasattr(value, "numerator"):
        try:
            return float(value)
        except (ZeroDivisionError, TypeError):
            return None
    return value


def read_exif(img):
    exif = img.getexif()
    data = {}
    for tag_id, value in exif.items():
        data[ExifTags.TAGS.get(tag_id, tag_id)] = clean(value)
    for tag_id, value in exif.get_ifd(0x8769).items():
        data[ExifTags.TAGS.get(tag_id, tag_id)] = clean(value)
    gps = {
        ExifTags.GPSTAGS.get(k, k): clean(v)
        for k, v in exif.get_ifd(0x8825).items()
    }
    return data, gps


def gps_to_decimal(gps):
    try:
        def conv(dms, ref):
            degrees, minutes, seconds = dms
            v = degrees + minutes / 60 + seconds / 3600
            return -v if ref in ("S", "W") else v

        return (conv(gps["GPSLatitude"], gps["GPSLatitudeRef"]),
                conv(gps["GPSLongitude"], gps["GPSLongitudeRef"]))
    except (KeyError, TypeError, ValueError):
        return None


# ------------------------------------------------------------ OCR / QR / YOLO
def read_text(path):
    try:
        import pytesseract
        with Image.open(path) as img:
            return pytesseract.image_to_string(img).strip()
    except ImportError:
        return None
    except Exception as e:
        return f"(OCR errorr: {e})"


def qr_read(path):
    try:
        import cv2
    except ImportError:
        return None
    image = cv2.imread(str(path))
    if image is None:
        return []
    text, _, _ = cv2.QRCodeDetector().detectAndDecode(image)
    return [text] if text else []


_yolo_model = None


def detecting_objects(path, min_trust=0.35):
    """Returns {‘person’: {‘quantity’: 2, ‘max_confidence’: 0.91}, ...} or None."""
    global _yolo_model
    try:
        from ultralytics import YOLO
    except ImportError:
        return None
    try:
        if _yolo_model is None:
            _yolo_model = YOLO("yolov8n.pt")  # small, fast model
        result = _yolo_model(str(path), verbose=False)[0]
    except Exception as e:
        return {"error": str(e)}

    counting = defaultdict(lambda: {"count": 0, "max_trust": 0.0})
    for box in result.boxes:
        conf = float(box.conf)
        if conf < min_trust:
            continue
        name = _yolo_model.names[int(box.cls)]
        counting[name]["quantity"] += 1
        counting[name]["max_trust"] = round(max(counting[name]["max_trust"], conf), 2)
    return dict(counting)


# ------------------------------------------------------------------ Analysis
def analyze(path, objects=False):
    r = {"file_name": str(path)}

    with Image.open(path) as img:
        r.update(format=img.format, width=img.width, height=img.height, mode=img.mode)
        exif, gps = read_exif(img)

    r["exif"] = exif
    coords = gps_to_decimal(gps) if gps else None
    r["gps"] = {"latitude": coords[0], "longitude": coords[1]} if coords else None
    r["text"] = read_text(path)
    r["qr"] = qr_read(path)
    r["objects"] = detecting_objects(path) if objects else "not requested"
    return r


def view(r):
    print("=" * 60)
    print(f"File: {r['file_name']}")
    print("=" * 60)
    print(f"Format: {r['format']} | Size: {r['width']}x{r['height']} | Mode: {r['mode']}")

    exif = r["exif"]
    if exif:
        print("\n-- EXIF --")
        for key in ["Make", "Model", "LensModel", "Software", "DateTimeOriginal",
                      "DateTime", "ExposureTime", "FNumber", "ISOSpeedRatings",
                      "FocalLength", "Flash", "Orientation"]:
            if key in exif:
                print(f"{key}: {exif[key]}")
    else:
        print("\nNo EXIF metadata (it may have been removed).")

    if r["gps"]:
        lat, lon = r["gps"]["latitude"], r["gps"]["longitude"]
        print("\n-- GPS --")
        print(f"Latitude: {lat:.6f} | Longitude: {lon:.6f}")
        print(f"Map: https://www.google.com/maps?q={lat:.6f},{lon:.6f}")
    else:
        print("\nNo GPS coordinates.")

    if r["text"] is None:
        print("\nOCR unavailable (pip install pytesseract + install Tesseract).")
    elif r["text"]:
        print("\n-- Detected text --")
        print(r["text"])
    else:
        print("\nNo text detected.")

    if r["qr"] is None:
        print("\nQR code unavailable (pip install opencv-python).")
    elif r["qr"]:
        print("\n-- QR code --")
        for q in r["qr"]:
            print(q)

    obj = r["objects"]
    if obj is None:
        print("\nObject detection is unavailable (pip install ultralytics).")
    elif isinstance(obj, dict):
        print("\n-- Detected objects --")
        if not obj:
            print("No objects recognized.")
        for name, info in obj.items():
            if name == "error":
                print(f"Erro: {info}")
            else:
                print(f"{name}: {info['quantity']} (max. trust {info['max_trust']})")


# ------------------------------------------------------------------ Export
def export_json(results, destination):
    with open(destination, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nJSON saved in {destination}")


def export_csv(results, destination):
    columns = ["file_name", "format", "width", "height", "brand", "model",
               "data", "latitude", "longitude", "text", "qr", "objects"]
    with open(destination, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in results:
            gps = r["gps"] or {}
            obj = r["objects"]
            if isinstance(obj, dict):
                obj = "; ".join(f"{n} x{i['quantity']}" for n, i in obj.items() if n != "error")
            w.writerow({
                "file_name": r["file_name"], "format": r["format"],
                "width": r["width"], "height": r["height"],
                "brand": r["exif"].get("Make", ""), "model": r["exif"].get("Model", ""),
                "data": r["exif"].get("DateTimeOriginal", r["exif"].get("DateTime", "")),
                "latitude": gps.get("latitude", ""), "longitude": gps.get("longitude", ""),
                "text": (r["text"] or "").replace("\n", " "),
                "qr": " | ".join(r["qr"] or []),
                "objects": obj if obj not in (None, "not requested") else "",
            })
    print(f"CSV saved in {destination}")


# ----------------------------------------------------------------------- Main
def main():
    p = argparse.ArgumentParser(description="Analyzes photos and extracts information.")
    p.add_argument("path", help="photo or folder with photos")
    p.add_argument("--objects", action="store_true", help="detects objects using YOLO")
    p.add_argument("--json", metavar="FILE", help="exports results to JSON")
    p.add_argument("--csv", metavar="FILE", help="exports results to CSV")
    args = p.parse_args()

    target = Path(args.path)
    if target.is_dir():
        file_names = sorted(f for f in target.iterdir() if f.suffix.lower() in EXTENSIONS)
    elif target.is_file():
        file_names = [target]
    else:
        sys.exit(f"Path not found: {target}")

    results = []
    for f in file_names:
        try:
            r = analyze(f, objects=args.objects)
            view(r)
            results.append(r)
        except Exception as e:
            print(f"Error analyzing {f}: {e}")

    if args.json:
        export_json(results, args.json)
    if args.csv:
        export_csv(results, args.csv)


if __name__ == "__main__":
    main()
