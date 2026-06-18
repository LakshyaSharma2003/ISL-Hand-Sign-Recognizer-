# ISL Hand Sign Recognizer

A real-time Indian Sign Language (ISL) alphabet recognition system using MediaPipe and TensorFlow. This project captures hand landmarks, trains a deep learning model, and provides a real-time interface for sign-to-text conversion.

## Features
- **Data Collection**: Capture hand landmarks for each alphabet using MediaPipe.
- **Deep Learning Model**: A robust classification model built with Keras/TensorFlow.
- **Real-time Prediction**: Interactive interface with "Sentence Editor" functionality.
- **Normalization**: Automatic feature scaling for consistent performance.

## Project Structure
- `collect_data.py`: Script to collect hand landmark data for specific signs.
- `train_model.py`: Script to train the neural network on the collected dataset.
- `realtime_predict.py`: Main application for real-time sign recognition and sentence building.
- `Data/`: Directory containing the collected hand landmark datasets (`.npy` files).
- `isl_alphabet_model.h5`: Pre-trained model file.
- `mean.npy` & `std.npy`: Normalization constants.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/LakshyaSharma2003/ISL-Hand-Sign-Recognizer-
   cd ISL-Hand-Sign-Recognizer-
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Usage

### 1. Collect Data
To collect data for a specific sign (e.g., 'A'), update the `ALPHABET` variable in `collect_data.py` and run:
```bash
python collect_data.py
```
Press 'X' to start/stop collection.

### 2. Train Model
Once data is collected for all desired signs, run:
```bash
python train_model.py
```

### 3. Real-time Prediction
Run the main application to start the recognizer:
```bash
python realtime_predict.py
```
- **Controls**:
  - `SPACE`: Add the current predicted letter to the sentence.
  - `TAB`: Add a space.
  - `BACKSPACE`: Delete the last character.
  - `C`: Clear the sentence.
  - `ENTER`: New line.
  - `ESC`: Exit.

## Technologies Used
- Python
- OpenCV
- MediaPipe
- TensorFlow / Keras
- NumPy
- Scikit-learn
