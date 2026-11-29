import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models

# Step 1: Configure page title and layout
st.set_page_config(
    page_title="ResNet-18 CPU Image Classifier",
    page_icon="🖼️",
    layout="centered",
)

st.title("ResNet-18 Image Classification Web App")
st.write("CPU-based image classification using **PyTorch ResNet-18** and **Streamlit**.")

# Step 3: Force CPU-only execution
DEVICE = torch.device("cpu")
torch.set_num_threads(max(1, torch.get_num_threads()))


# Step 4 & Step 5: Load pre-trained ResNet-18 in eval mode with its recommended transforms
@st.cache_resource
def load_model_and_transforms():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()
    preprocess = weights.transforms()
    labels = weights.meta["categories"]
    return model, preprocess, labels


model, preprocess, labels = load_model_and_transforms()
st.caption(f"Execution Device: `{DEVICE.type.upper()}` | Model: `ResNet-18 (ImageNet Pretrained)`")

# Step 6: Allow users to upload an image file (JPG or PNG)
uploaded_file = st.file_uploader(
    "Upload an image (JPG, JPEG, or PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Step 7: Convert image to tensor and perform inference on CPU without gradients
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(DEVICE)  # Shape: [1, 3, 224, 224]

    with torch.no_grad():
        logits = model(input_batch)
        # Step 8: Apply softmax to model output and extract top-5 classes + probabilities
        probabilities = F.softmax(logits[0], dim=0)
        top5_prob, top5_catid = torch.topk(probabilities, 5)

    results_df = pd.DataFrame({
        "Rank": [1, 2, 3, 4, 5],
        "Predicted Class": [labels[idx] for idx in top5_catid.tolist()],
        "Probability": [round(float(prob), 6) for prob in top5_prob.tolist()],
    })

    st.subheader("Top-5 Predicted Classes")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    # Step 9: Visualize prediction probabilities using a Streamlit bar chart
    st.subheader("Prediction Probability Bar Chart")
    chart_df = results_df.set_index("Predicted Class")[["Probability"]]
    st.bar_chart(chart_df)
else:
    st.info("Please upload a JPG or PNG image to run classification.")