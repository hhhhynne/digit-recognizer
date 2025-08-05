# Digit Recognizer

A Convolutional Neural Network (CNN) project for handwritten digit recognition using the MNIST dataset. This project includes both the model training pipeline and a web-based interactive application for real-time digit recognition.


## Features

- **CNN Architecture**: Custom convolutional neural network with two convolutional layers, pooling, and fully connected layers
- **MNIST Dataset**: Uses the standard MNIST handwritten digit dataset (60,000 training samples, 10,000 test samples)
- **Interactive Web App**: Streamlit-based application for real-time digit drawing and recognition
- **High Accuracy**: Achieves ~98.6% accuracy on the test set


## Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd digit-recognizer
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

1. Navigate to the notebooks directory:

```bash
cd notebooks
```

2. Open the Jupyter notebook:

```bash
jupyter notebook mnist_cnn.ipynb
```

3. Run all cells to train the model. The notebook includes:
   - Custom MNIST data loader
   - CNN model definition
   - Training loop (10 epochs)
   - Model evaluation and saving

4. Move the saved model from [notebooks](/notebooks/) to [app](/app/) 

### Running the Web Application

1. Navigate to the app directory:

```bash
cd app
```

2. Start the Streamlit app:

```bash
streamlit run streamlit_app.py
```

3. Open your browser and go to the provided URL (usually `http://localhost:8501`)

4. Draw a digit on the canvas and click "Predict" to see the model's prediction

## Model Performance

- **Training Samples**: 60,000
- **Test Samples**: 10,000
- **Test Accuracy**: ~98.6%


## Dependencies

- `torch` >= 2.0.0 
- `torchvision` >= 0.15.0 
- `streamlit` >= 1.29.0 
- `streamlit-drawable-canvas` >= 0.9.3 
- `numpy` >= 1.21.0 
- `matplotlib` >= 3.5.0 
- `Pillow` >= 10.0.0 
- `tqdm` >= 4.64.0 
- `jupyter` >= 1.0.0 

## Learning Resources

This project was developed following tutorials and resources from:

- [DataCamp PyTorch CNN Tutorial](https://www.datacamp.com/tutorial/pytorch-cnn-tutorial)
- MNIST dataset from Kaggle
- Various PyTorch and CNN learning materials

