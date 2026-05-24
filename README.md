# PCB Inspector

Automatic Visual Inspection of Printed Circuit Boards for Defect Detection and Classification.
Based on the paper by Chaudhary, Dave & Upla (S.V. National Institute of Technology, Surat).

## Features
- End-to-end processing pipeline split logically into core modules.
- **Stage 1**: Image Registration (ORB)
- **Stage 2**: Pre-processing (Greyscale, Median, Gaussian filters)
- **Stage 3**: Segmentation (Wiring Tracks, Soldering Pads, Holes)
- **Stage 4**: Defect Detection (Positive & Negative defect grouping)
- **Stage 5**: Defect Classification (14 different defect types identified using Blob Analysis & Hu Moments)
- **Web UI**: Embedded single-page application for easy visualization.

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate Test Images (Optional)**
   If you don't have sample PCB images, run this helper script to generate synthetic test and template boards.
   ```bash
   python generate_test_images.py
   ```

3. **Start the Application**
   ```bash
   python app.py
   ```

4. **Access the UI**
   Open your browser and navigate to `http://localhost:5050`. Upload your template and test images to run the inspection.

## Directory Structure
- `app.py` - Main Flask application entry point.
- `core/` - Core processing algorithms organized by pipeline stage.
- `utils/` - Shared helper functions (image encoding, etc.).
- `templates/` & `static/` - Web user interface assets.
