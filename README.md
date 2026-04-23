# Layout Pattern Detection (POC)

## Overview

This project detects and extracts **layout patterns from PDF drawings** and converts them into structured JSON outputs.

It processes input PDFs, identifies layout structures, and generates:
- Debug visualization images
- Structured JSON data

---

## 📁 Project Structure

```
input/
├── pattern-1.pdf
├── pattern-2.pdf

output/
├── pattern-1/
│   ├── pattern-1_debug.png
│   └── pattern-1.json
│
├── pattern-2/
│   ├── pattern-2_debug.png
│   └── pattern-2.json

layout_pattern-1.py
layout_pattern-2.py
```

---

## 🔄 Workflow

```
PDF Input
   ↓
Pattern Script Execution
   ↓
Image Processing / Detection
   ↓
Debug Image Generation
   ↓
Structured JSON Output
```

---

## 🚀 Usage

### 1. Install dependencies

```
pip install -r requirements.txt
```

### 2. Run scripts

```
python layout_pattern-1.py
python layout_pattern-2.py
```

---

## 📂 Output

For each input PDF:

```
output/
└── pattern-x/
    ├── pattern-x_debug.png
    └── pattern-x.json
```

---

## 🧠 Notes

- Each pattern has its own detection script  
- Debug images help visualize extraction  
- JSON contains structured layout data  

---

## 🔧 Tech Stack

- Python  
- OpenCV  
- PDF processing  
- Image processing  