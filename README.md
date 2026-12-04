# Advanced CNN Image Classification

An end-to-end Deep Learning project that classifies natural scene images into six categories using a Convolutional Neural Network (CNN).

## Project Overview

This project implements an advanced CNN-based image classification system using the Intel Image Classification dataset.

The application allows users to upload images and receive predictions with confidence scores through an interactive web interface.

## Classification Categories

The model identifies six natural scene categories:

- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

## Technologies Used

- Python 3.14
- TensorFlow / Keras
- NumPy
- Pandas
- Pillow
- Scikit-learn
- FastAPI
- Streamlit
- Plotly
- Matplotlib

## CNN Architecture

- Input Image: 128 × 128 × 3
- Convolutional layers
- Batch Normalization
- ReLU Activation
- Max Pooling
- Global Average Pooling
- Fully Connected Dense Layer
- Dropout Regularization
- Softmax Output Layer

Total Parameters: 423,526

## Model Performance

Baseline CNN Model V1:

- Test Accuracy: 64.77%
- Number of Classes: 6
- Training Epochs: 5

Performance may vary depending on the input image.

## Application Features

- Image upload and preview
- CNN-based image classification
- Class probability visualization
- Prediction confidence
- FastAPI backend integration
- Interactive Streamlit dashboard
- Model inference time measurement

## Project Structure
```css
Advanced_CNN_Classification/
│
├── app/
│   ├── main.py
│   ├── streamlit_app.py
│   └── __init__.py
│
├── models/
│   ├── best_cnn.keras
│   ├── final_cnn.keras
│   └── class_names.json
│
├── src/
├── dataset/
├── results/
│
├── requirements.txt
├── .python-version
├── .gitignore
└── README.md
```

## Installation

Clone the repository:
```
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project:
```
cd Advanced_CNN_Classification
```

Create a virtual environment:
```
python -m venv venv
```

Activate the environment on Windows:
```
venv\Scripts\activate
```

Install dependencies:
```
pip install -r requirements.txt
```

## Running the Application

### Start FastAPI Backend
```
uvicorn app.main:app --reload
```

API documentation:
```yaml
http://127.0.0.1:8000/docs
```

### Start Streamlit Frontend

Open another terminal:
```
streamlit run app/streamlit_app.py
```

Application URL:
```
http://localhost:8501
```

## Model Deployment

The project is designed for deployment using:

- GitHub – Source Code Management
- Render – FastAPI Backend Hosting
- Streamlit Community Cloud – Frontend Hosting

## Future Improvements

- Improve classification accuracy
- Apply data augmentation
- Experiment with transfer learning
- Optimize inference performance
- Deploy the application publicly

## Author

Teja

## License

This project is intended for educational and research purposes.

