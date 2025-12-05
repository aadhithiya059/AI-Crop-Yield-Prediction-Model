import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import io

# --- 1. Model Prediction Function ---
def model_prediction(test_image):
    """
    Loads the trained Keras model and predicts the class index 
    for the provided image (which is a file-like object).
    """
    try:
        # Load the model
        model = tf.keras.models.load_model("trained_plant_disease_model.keras")
    except FileNotFoundError:
        st.error("Error: The trained model file 'trained_plant_disease_model.keras' was not found.")
        return -1 

    # Load image directly from the file-like object (UploadedFile)
    image = tf.keras.preprocessing.image.load_img(test_image, target_size=(128, 128))
    
    # Convert image to numpy array and prepare for batch prediction
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr]) 
    
    predictions = model.predict(input_arr)
    
    return np.argmax(predictions)

# --- 2. Class Labels ---
class_name = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 
    'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 
    'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 
    'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 
    'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
    'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 
    'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 
    'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# --- 3. Streamlit App Layout ---

# Set initial application mode
app_mode = "d" 

# Display the header image (if it exists)
try:
    img = Image.open("Diseases.png")
    st.image(img, caption="Plant Disease Detection System")
except FileNotFoundError:
    st.warning("Image 'Diseases.png' not found. Ensure it's in the same directory.")

# --- Prediction Page Logic ---
if(app_mode=="d"):
    st.header("🌿 DISEASE RECOGNITION: Camera or Upload")
    
    # Use a sidebar or expander to keep the main area clean
    with st.expander("Choose Input Method"):
        # Option 1: Camera Input
        st.subheader("1. Take a Live Photo")
        camera_image = st.camera_input("Use your camera to capture a leaf:")

        st.markdown("---")
        
        # Option 2: File Upload
        st.subheader("2. Upload an Image File")
        uploaded_file = st.file_uploader("Browse files to upload an existing image:", type=['jpg', 'jpeg', 'png'])

    # Determine which input was provided and assign it to the 'final_image' variable
    final_image = None
    if camera_image is not None:
        final_image = camera_image
        input_source = "Camera Image"
    elif uploaded_file is not None:
        final_image = uploaded_file
        input_source = "Uploaded File"
    
    # --- Prediction Trigger ---
    if final_image is not None:
        st.subheader(f"Image Preview ({input_source})")
        # Display the image chosen by the user
        st.image(final_image, caption=input_source, use_column_width=True)
        
        # Use a button to trigger the prediction
        if st.button("🔬 Predict Disease"):
            st.write("---")
            st.info("Analyzing image...")
            
            # Call the prediction function
            result_index = model_prediction(final_image)
            
            if result_index != -1:
                # Display the result
                st.success("Model is Predicting it's a **{}**".format(class_name[result_index]))
            
    else:
        st.info("Awaiting input. Please take a photo or upload a file.")

# --- Home Page Logic (if you ever need it) ---
elif(app_mode=="HOME"):
    st.markdown("<h1 >SMART DISEASE DETECTION", unsafe_allow_html=True)