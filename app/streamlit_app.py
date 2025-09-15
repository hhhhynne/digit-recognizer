import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import numpy as np

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(in_features=16*7*7, out_features=10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.reshape(x.shape[0], -1)
        x = self.fc1(x)
        return x

@st.cache_resource
def load_model():
    model = CNN()
    model.load_state_dict(torch.load("model.pth", weights_only=True))
    model.eval()
    return model

def process_image(image):
    image = Image.fromarray(image.astype("uint8"), "RGBA")
    image = image.convert("L")
    image = image.resize((28, 28))
    image = np.array(image)
    image = image / 255.0

    image = torch.FloatTensor(image).unsqueeze(0).unsqueeze(0)
    return image

def drawing_canvas():
    st.write("Draw a digit")
    canvas_result = st_canvas(
        fill_color="rgba(255, 165, 0, 0.3)",
        stroke_width=20,
        stroke_color="#FFFFFF",
        background_image=None,
        background_color="#000000",
        width=280,
        height=280,
        drawing_mode="freedraw",
        key="canvas",
        
    )
    return canvas_result

def main():
    st.title("Digit Recognizer")
    
    model = load_model()

    canvas_result = drawing_canvas()

    if canvas_result.image_data is not None:
        image = Image.fromarray(canvas_result.image_data.astype("uint8"), "RGBA")
        st.image(image, caption="Your drawing", use_container_width=True)

    if st.button("Predict"):
        with st.spinner("Predicting..."):
            image = process_image(canvas_result.image_data)

            with torch.no_grad():
                output = model(image)
                probabilities = torch.softmax(output, 1)
                predicted = torch.argmax(output, 1).item()
                confidence = probabilities[0][predicted]



            st.success(f"Predicted digit: {predicted}")
            st.write(f"Confidence: {confidence.item():.2%}")

            

if __name__ == "__main__":
    main()
