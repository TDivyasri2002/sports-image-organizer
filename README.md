# Sports Event Image Classifier & Organizer

An AI-based desktop application to classify and organize sports meet images. Built in Python using Tkinter and TensorFlow/Keras.

This project was developed for the Master of Computer Applications (MCA) degree at **Sir C R Reddy Autonomous College for PG Courses, Eluru**.

## Features

1. **Academic Standard Framework**: Integrates the pages from the original project report (Welcome, Login, SignUp, Abstract, Flowchart, Help, Single Image Classifier, Preprocessing steps display).
2. **Batch Event Image Organizer**: Processes folders containing thousands of mixed images (Cricket, Football, Basketball, Volleyball, Tennis) and sorts them into subfolders based on deep learning classification.
3. **Dual ML Engine Integration**:
   - Automatically loads custom `model.h5` in the same directory for Cricket, Football, and Basketball.
   - Falls back to pre-trained `MobileNetV2` trained on ImageNet to support 5-sport sorting.
4. **Multithreaded Architecture**: Organizes large directories in the background, keeping the UI smooth (60fps) and updating progress bars, speeds, and logs in real-time.
5. **Interactive Ratios Chart**: Dynamic custom-rendered bar chart displaying the sport classifications.
6. **SQLite User Management**: Integrates a local database for secure user credentials.

## Setup & Running Instructions

### 1. Requirements

Ensure you have Python 3.10+ installed. Install dependencies via pip:

```bash
pip install tensorflow opencv-python pillow numpy
```

*(Note: TensorFlow is required for the deep learning engine. If it is already installed in your environment, you do not need to reinstall it).*

### 2. Execution

Run the application entry script:

```bash
python main.py
```

### 3. Using your Custom CNN Model (`model.h5`)

If you have trained a custom Keras model, name it `model.h5` and place it in the same directory as `main.py`. The application will detect and load it automatically on startup.
