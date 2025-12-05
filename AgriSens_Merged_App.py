import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
# Removed imports for external image search: requests, json, time

# Set Streamlit page configuration (must be the first Streamlit command)
st.set_page_config(page_title="AgriSens", layout="wide", initial_sidebar_state="expanded")

# --- CUSTOM CSS FOR AGRICULTURE/SOFT THEME & UI HIDING ---
CSS = """
/* -------------------------
 Global App (Soft Theme)
--------------------------*/
:root {
    --primary-text-color: #2f5130; 
    --accent-green: #6ab04c;
    --light-green: #e6ffe6;
    --soft-border: #d0d0d0;
    --background-color: #ffffff;
}

[data-testid="stAppViewContainer"] {
    background: var(--background-color) !important;
}
[data-testid="stAppViewContainer"] > .main {
    background: var(--background-color);
    padding: 1.5rem;
    border-radius: 18px;
    box-shadow: 0 6px 22px rgba(0,0,0,0.04);
    color: var(--primary-text-color) !important;
    transition: all 0.28s ease-in-out;
}

/* Force text to deep green */
html, body, p, span, div, label, h1, h2, h3, h4 {
    color: var(--primary-text-color) !important;
}

/* ----------------------------------------------
 UI HIDING: REMOVES DEPLOY BUTTON AND 3-DOT MENU
-----------------------------------------------*/
/* Hides the entire Streamlit header which contains the deploy button and menu */
[data-testid="stHeader"] {
    visibility: hidden;
    height: 0px !important;
    max-height: 0px !important;
    overflow: hidden;
}
/* Hides the three-dot menu button in the main app area */
button[data-testid="baseButton-header"] {
    display: none !important;
}
/* Hides the rerun/settings bar at the top right if the stHeader hide fails */
div[data-testid="stToolbar"] {
    display: none !important;
}


/* ----------------------------------------------
 HEADER AREA (Toolbar)
-----------------------------------------------*/
.header-banner {
    background: linear-gradient(90deg, #f0fcf0, #e6ffe6);
    border: 1px solid #e0e0e0;
    border-radius: 14px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.04);
    padding: 1.5rem;
}
.header-title {
    color: var(--primary-text-color) !important;
    font-size: 2.25rem;
}

/* ----------------------------------------------
 TABS (Active State Highlight)
-----------------------------------------------*/
[data-baseweb="tab"] {
    font-weight: 500;
    color: #6a6a6a !important;
    transition: all 0.2s ease;
}
/* Active Tab */
[data-baseweb="tab"][aria-selected="true"] {
    color: var(--primary-text-color) !important; /* Dark green text */
    border-bottom: 3px solid var(--accent-green) !important; /* Green bottom border */
    background-color: var(--light-green) !important; /* Light background for active tab */
    border-radius: 8px 8px 0 0 !important;
    font-weight: 700;
}


/* ----------------------------------------------
 TAB CARD (Content Container)
-----------------------------------------------*/
.tab-card {
    background: var(--background-color) !important;
    border-radius: 16px;
    padding: 1.5rem;
    border: 1px solid #f0f0f0;
    box-shadow: 0 8px 20px rgba(0,0,0,0.04);
    transition: 0.22s ease;
}
.tab-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(0,0,0,0.08);
}

/* ----------------------------------------------
 INPUT FIELDS (Soft Grey and Green Focus)
-----------------------------------------------*/
.stTextInput > div > div > input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
textarea,
.stTextArea textarea {
    background: #f8f8f8 !important;     
    color: var(--primary-text-color) !important;
    border: 1px solid #dcdcdc !important;
    border-radius: 10px !important;
    padding: 12px 14px !important; /* Increased padding for better height */
    box-shadow: 0 4px 12px rgba(0,0,0,0.03);
    transition: 0.22s ease;
}
.stTextInput input:focus,
.stNumberInput input:focus,
.stSelectbox div[data-baseweb="select"]:focus,
textarea:focus {
    border-color: var(--accent-green) !important; 
    background: #ffffff !important;
    box-shadow: 0 6px 18px rgba(106, 176, 76, 0.15);
    transform: translateY(-1px);
}
.stNumberInput button {
    background: var(--accent-green) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 0 10px 10px 0 !important;
}
.stNumberInput button:hover {
    background: #509b3a !important;
    transform: scale(1.05);
}

/* ----------------------------------------------
 FILE UPLOADER (Green Dashed Border)
-----------------------------------------------*/
/* This is the outer container */
.st-emotion-cache-1qg05tj {
    background-color: var(--background-color) !important;
    color: var(--primary-text-color) !important;
    border: 2px dashed var(--accent-green) !important; 
    border-radius: 10px !important;
}
.st-emotion-cache-1qg05tj p,
.st-emotion-cache-1qg05tj span {
    color: var(--primary-text-color) !important;
}

/* Browse files button (Green outline) */
.st-emotion-cache-1vbkxwb {
    background-color: var(--background-color) !important;
    color: var(--primary-text-color) !important;
    border: 1px solid var(--accent-green) !important;
    border-radius: 8px !important;
    padding: 6px 12px !important;
    transition: all 0.2s ease;
}
.st-emotion-cache-1vbkxwb:hover {
    background-color: #c8e6c9 !important; /* Medium green on hover */
    color: var(--primary-text-color) !important;
}
.st-emotion-cache-1vbkxwb:active {
    background-color: var(--accent-green) !important; /* Accent green when clicked */
    color: white !important;
    border-color: #509b3a !important;
}

/* ----------------------------------------------
 BUTTONS (Solid Green) - Updated Style
-----------------------------------------------*/
.stButton>button {
    background: var(--accent-green); /* Solid accent green */
    color: white !important; /* White text for contrast */
    font-weight: 700;
    border-radius: 10px;
    padding: 10px 18px;
    border: none;
    box-shadow: 0 4px 12px rgba(106, 176, 76, 0.3); /* Stronger green shadow */
    transition: 0.18s ease;
}
.stButton>button:hover {
    transform: none; /* Removed vertical shift */
    box-shadow: 0 6px 18px rgba(106, 176, 76, 0.4);
    background: #509b3a; /* Darker green on hover */
}

/* ----------------------------------------------
 CAMERA AND UPLOADER DARK BACKGROUND FIX 
-----------------------------------------------*/

/* Target the file uploader dropzone (the internal dark area) */
[data-testid="stFileUploaderDropzone"] {
    background-color: var(--light-green) !important;
    color: var(--primary-text-color) !important;
    border: 1px solid var(--accent-green) !important;
}

/* Target the camera input container background from dark to light green */
[data-testid="stCameraInput"] > div > div:nth-child(2) {
    background-color: var(--light-green) !important;
    border: 1px solid var(--accent-green) !important;
}

/* Target the "Take Photo" button inside the camera input */
[data-testid="stCameraInput"] button {
    background: var(--accent-green) !important;
    color: white !important; /* Ensure text is readable */
    font-weight: bold !important;
    border: none !important;
    transition: background 0.2s ease; /* Add transition for smoothness */
}
[data-testid="stCameraInput"] button:hover {
    background: #509b3a !important; /* Darker green on hover */
}
[data-testid="stCameraInput"] button:active {
    background: #408a2e !important; /* Even darker green when clicked */
}

/* Ensure text inside these components is the primary green color */
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stCameraInput"] * {
    color: var(--primary-text-color) !important;
}


/* ----------------------------------------------
 SIDEBAR
-----------------------------------------------*/
[data-testid="stSidebar"] {
    background: #f7fcf7 !important;
    border-right: 1px solid #e0e0e0 !important;
}
[data-testid="stSidebar"] * {
    color: var(--primary-text-color) !important;
    font-size: 15px !important;
}

/* ----------------------------------------------
 RESULT BOXES (Success/Warning/Info) - Enhanced design
-----------------------------------------------*/
[data-testid="stAlert"] {
    border-radius: 12px !important;
    padding: 1.2rem 1.5rem !important;
    font-size: 1.05rem !important;
}

/* Success Box (for recommendations/predictions) */
[data-testid="stAlert"] > div[style*="background-color: rgb(230, 255, 230)"] { /* Target Streamlit's success color */
    background-color: var(--light-green) !important;
    border: 1px solid var(--accent-green) !important;
    color: var(--primary-text-color) !important;
    box-shadow: 0 4px 12px rgba(106, 176, 76, 0.2);
}

/* Info Box */
[data-testid="stAlert"] > div[style*="background-color: rgb(235, 247, 255)"] { /* Target Streamlit's info color */
    background-color: #f0f8ff !important;
    border: 1px solid #4a90e2 !important;
    color: #1e3a8a !important;
}

/* Warning Box */
[data-testid="stAlert"] > div[style*="background-color: rgb(255, 250, 230)"] { /* Target Streamlit's warning color */
    background-color: #fff9e6 !important;
    border: 1px solid #ffaa00 !important;
    color: #6a4c00 !important;
}


/* Subtle animation for all elements */
* {
    transition: all 0.18s ease-in-out;
}
"""

# Apply Custom CSS
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# --- LLM API Helper Functions (REMOVED: image_search_tool) ---
# The function for external image generation has been removed to comply with the user request.


# --- Header/Banner ---
banner_path = "assets/banner.png"
if os.path.exists(banner_path):
    banner_img = Image.open(banner_path)
    st.image(banner_img, use_column_width=True)
else:
    st.markdown(
        """
        <div class="header-banner">
          <div>
            <h1 class="header-title">🌱 AgriSens – Smart Farming Assistant</h1>
            <div style="color: #6a6a6a; font-size: 0.9rem;">Plant disease detection • Smart crop recommendation • Farmer assistant</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("") 

# --- Disease Prediction Model Function (Placeholder/Mock Load) ---
def model_prediction(test_image):
    try:
        # NOTE: Loading models like this repeatedly is inefficient in Streamlit
        # Best practice is to use st.cache_resource, but leaving as-is per user's original logic.
        model = tf.keras.models.load_model("trained_plant_disease_model.keras")
    except Exception as e:
        # Mocking the prediction result for demonstration if model loading fails
        st.error(f"Could not load TensorFlow model: {e}. Returning a mock result.")
        return 3 # Mocking 'Apple___healthy'
    
    image = tf.keras.preprocessing.image.load_img(test_image, target_size=(128, 128))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr])
    predictions = model.predict(input_arr)
    return np.argmax(predictions)

# Disease Class Names
class_name = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry___Powdery_mildew', 'Cherry___healthy',
    'Corn___Cercospora_leaf_spot', 'Corn___Common_rust', 'Corn___Northern_Leaf_Blight',
    'Corn___healthy', 'Grape___Black_rot', 'Grape___Esca', 'Grape___Leaf_blight',
    'Grape___healthy', 'Orange___Citrus_greening', 'Peach___Bacterial_spot',
    'Peach___healthy', 'Pepper___Bacterial_spot', 'Pepper___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot',
    'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites',
    'Tomato___Target_Spot', 'Tomato___Yellow_Leaf_Curl_Virus',
    'Tomato___Mosaic_virus', 'Tomato___healthy'
]

# --- Crop Recommendation Model Setup ---
try:
    df = pd.read_csv("Crop_recommendation.csv")
    X = df[['N','P','K','temperature','humidity','ph','rainfall']]
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    RF = RandomForestClassifier(n_estimators=50, random_state=0)
    RF.fit(X_train, y_train)

    pickle.dump(RF, open("RF.pkl","wb"))
    model_crop = pickle.load(open("RF.pkl","rb"))
    crop_model_loaded = True
except Exception as e:
    # st.error(f"Could not load Crop Recommendation data or model: {e}. Using mock model.")
    crop_model_loaded = False
    class MockModel:
        def predict(self, input_data):
            # Simple mock prediction based on random input
            crops = ["rice", "maize", "kidneybeans", "pigeonpeas", "mothbeans", "mungbean"]
            return [crops[np.random.randint(0, len(crops))]]
    model_crop = MockModel()


def predict_crop(n,p,k,temp,hum,ph,rain):
    input_data = np.array([n,p,k,temp,hum,ph,rain]).reshape(1,-1)
    return model_crop.predict(input_data)[0]

# --- Streamlit Tabs ---
tab1, tab2 = st.tabs(["🩺 Disease Detection", "🌾 Crop Recommendation"])


with tab1:
    st.markdown('<div class="tab-card">', unsafe_allow_html=True)
 
    st.markdown('<h3 class="section-title">🌿 Plant Disease Identification</h3>', unsafe_allow_html=True)

    col1, col2 = st.columns([1,1.2])

    with col1:
        st.markdown("<div class='section-title'>Upload / Capture</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload Plant Leaf Image", type=["jpg","jpeg","png"], help="Upload a clear image of the leaf.")
        camera_image = st.camera_input("Or Capture Using Camera")

    final_image = camera_image if camera_image else uploaded_file

    with col2:
        st.markdown("<div class='section-title'>Preview & Predict</div>", unsafe_allow_html=True)
        if final_image:
            st.markdown('<div class="upload-preview">', unsafe_allow_html=True)
            st.image(final_image, width=380)
            st.markdown('</div>', unsafe_allow_html=True)

            if st.button("🔍 Predict Disease"):
                with st.spinner("Processing image and running model..."):
                    result = model_prediction(final_image)
                st.success(f"🌱 Disease Predicted: **{class_name[result]}**")
                
                # --- START: Removed ALL image display logic for Disease Detection ---
                st.info("Visual reference image is not provided for predictions.")
                # --- END: Removed ALL image display logic for Disease Detection ---

        else:
            st.info("Upload a leaf image or capture using the camera to begin prediction.")

    st.markdown('</div>', unsafe_allow_html=True) 
    
    
with tab2:
    st.markdown('<div class="tab-card">', unsafe_allow_html=True)
    
    st.markdown('<h3 class="section-title">🌾 Smart Crop Recommendation</h3>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        n = st.number_input("Nitrogen (N)", min_value=0.0, max_value=140.0, format="%.1f", value=10.0)
        p = st.number_input("Phosphorus (P)", min_value=0.0, max_value=145.0, format="%.1f", value=10.0)
        k = st.number_input("Potassium (K)", min_value=0.0, max_value=205.0, format="%.1f", value=10.0)
        temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, format="%.1f", value=25.0)

    with right:
        hum = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, format="%.1f", value=70.0)
        ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, format="%.1f", value=6.5)
        rain = st.number_input("Rainfall (mm)", min_value=0.0, max_value=300.0, format="%.1f", value=50.0)

    st.write("") 
    if st.button("🌱 Recommend Crop", key="recommend_crop"):
        if not crop_model_loaded:
            st.warning("Model data not available. Showing a simulated recommendation.")
            
        with st.spinner("Analysing soil and climate to recommend..."):
            crop = predict_crop(n,p,k,temp,hum,ph,rain)
        
        st.success(f"Recommended Crop: **{crop.title()}**")
        
        # --- START: Removed ALL image display logic for Crop Recommendation ---
        st.info("Visual representation is not provided for recommendations.")
        # --- END: Removed ALL image display logic for Crop Recommendation ---

    st.markdown('</div>', unsafe_allow_html=True) 


st.markdown(
    """
    <div style="text-align:center; margin-top: 1rem; color:#6ab04c;">
        <small>Smart Farming Assistant powered by ML.</small>
    </div>
    """,
    unsafe_allow_html=True,
)