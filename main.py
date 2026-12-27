import os
import pickle
import numpy as np
import streamlit as st
from PIL import Image

os.chdir(os.path.dirname(os.path.abspath(__file__)))
st.set_page_config(page_title="Fashion Recommender System", page_icon="👕", layout="wide")

st.markdown("""
<style>
.stApp {background:#faf7f2; color:#2f2a26;}
header[data-testid="stHeader"] {background:#faf7f2;}
.block-container {max-width:1600px; padding-top:3.5rem;}
h1,h2,h3,h4,p,li,label {color:#2f2a26 !important;}
.hero {background:#f1e4d8; border-radius:14px; padding:20px 34px; margin-bottom:8px;}
.hero h1 {font-family:Georgia,serif; padding:0 0 6px 0;}
.hero p {margin:0; font-size:1.05rem;}
.card {background:#fff; border:1px solid #e8ddd1; border-radius:12px; padding:18px 20px; height:100%;}
.card h4 {padding:0 0 8px 0; color:#9c4f36 !important;}
section[data-testid="stFileUploaderDropzone"] {background:#fff; border:2px dashed #cfa893;}
section[data-testid="stFileUploaderDropzone"] * {color:#2f2a26;}
.stat {background:#fff; border:1px solid #e8ddd1; border-radius:12px; padding:10px; text-align:center;}
.stat b {display:block; font-size:1.5rem; color:#9c4f36;}
.foot {text-align:center; color:#7a6e65; border-top:1px solid #e8ddd1; margin-top:34px; padding-top:14px;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    with open('embeddings.pkl', 'rb') as f:
        features = np.array(pickle.load(f))
    with open('filenames.pkl', 'rb') as f:
        filenames = pickle.load(f)
    return features, filenames


@st.cache_resource(show_spinner="Loading model, please wait...")
def load_model(size):
    # pick the same model that app.py used to build embeddings.pkl
    import tensorflow as tf
    if size == 1280:
        from tensorflow.keras.applications import mobilenet_v2 as net
        base = net.MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    else:
        from tensorflow.keras.applications import resnet50 as net
        base = net.ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    model = tf.keras.Sequential([base, tf.keras.layers.GlobalMaxPooling2D()])
    return model, net.preprocess_input


def save_uploaded_file(uploaded_file):
    try:
        os.makedirs('uploads', exist_ok=True)
        with open(os.path.join('uploads', uploaded_file.name), 'wb') as f:
            f.write(uploaded_file.getbuffer())
        return True
    except OSError:
        return False


def recommend(img, features):
    model, preprocess = load_model(features.shape[1])
    x = np.array(img.resize((224, 224)), dtype='float32')
    result = model(preprocess(x[None]), training=False).numpy()[0]
    result /= np.linalg.norm(result)
    return np.argsort(np.linalg.norm(features - result, axis=1))[:5]


features, filenames = load_data()

st.markdown("""<div class="hero"><h1>Fashion Recommender System</h1>
<p>Found a shirt you like? Upload its photo and we will show you similar styles from our collection.</p></div>""",
            unsafe_allow_html=True)

model_name = "MobileNetV2" if features.shape[1] == 1280 else "ResNet50"
stats = [(len(filenames), "Products in collection"), (model_name, "Deep learning model"),
         (features.shape[1], "Features per image"), (5, "Recommendations")]
for col, (value, label) in zip(st.columns(4), stats):
    col.markdown(f'<div class="stat"><b>{value}</b>{label}</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Choose an image", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    if save_uploaded_file(uploaded_file):
        img = Image.open(uploaded_file).convert('RGB')
        left, right = st.columns([1, 4])
        left.subheader("Your photo")
        left.image(img, width="stretch")
        with right:
            st.subheader("Recommended for you")
            with st.spinner("Finding similar products..."):
                best = recommend(img, features)
            for col, i in zip(st.columns(5), best):
                col.image(filenames[i], width="stretch")
            st.success("Matches are ordered from most similar to least similar.")
    else:
        st.error("Some error occurred+ in file upload")

def cards(title, items):
    st.subheader(title)
    for col, (head, text) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="card"><h4>{head}</h4><p>{text}</p></div>', unsafe_allow_html=True)


cards("How it works", [
    ("1. Upload", "Choose a clear photo of one clothing item."),
    ("2. Prepare", "The photo is resized to 224 × 224 pixels and scaled for the model."),
    ("3. Extract", f"{model_name} turns it into {features.shape[1]} numbers describing its appearance."),
    ("4. Recommend", "The five items with the smallest Euclidean distance are shown.")])

cards("About this project", [
    ("The problem", "Describing a style in words is hard. A photo lets shoppers search by look."),
    ("Our approach", "Content-based recommendation: items are matched by image features, not by ratings or purchase history."),
    ("Transfer learning", f"{model_name} was pre-trained on ImageNet, so we use it without training from scratch.")])

cards("Technology used", [
    ("Python", "The language for the whole project."),
    ("TensorFlow / Keras", "Runs the deep learning model."),
    ("NumPy", "Normalises features and measures distance."),
    ("Streamlit", "Builds this web page."),
    ("Pillow and Pickle", "Read images and store features.")])

cards("Good to know", [
    ("Where it helps", "Online clothing stores, visual product search and \"similar items\" sections."),
    ("Limitations", "Background, lighting and pose can affect matches. Only items in the collection can be shown."),
    ("Future scope", "Filters for gender, colour and price, clothing detection and faster search for large catalogues.")])

st.subheader("Tips for better results")
st.markdown("Use good lighting, keep a plain background and show one item facing the front.")

st.markdown('<div class="foot">Fashion Recommender System · A deep learning student project</div>', unsafe_allow_html=True)

# RUN :-
# ----------------------------------------------------------------------------------------------------
# py -3.13 -m venv .venv 
# .venv\Scripts\activate 
#  python -m pip install --upgrade pip
# pip install tensorflow streamlit numpy pillow scikit-learn tqdm opencv-python                                          
# mkdir images, uploads, sample 
# python app.py   
# python test.py
# streamlit run main.py
# Our browser should open at http://localhost:8501. Upload a clothing photo to see 5 recommendations.

# Next time

## You only need:

## powershell
## .\venv\Scripts\Activate.ps1
## streamlit run main.py

# If activation is blocked, run the Set-ExecutionPolicy line from step 3 again.

# To use all the images later, remove [:2000] and run python app.py again.

