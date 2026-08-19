import os
# Force CPU execution to prevent CUDA driver hangs on Windows
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import tensorflow as tf

class SportsClassifier:
    def __init__(self, log_callback=None):
        self.log_callback = log_callback
        self.model = None
        self.use_custom_model = False
        self.class_labels = ['Cricket', 'Football', 'Basketball']
        self.custom_model_path = 'model.h5'
        
    def log(self, message):
        if self.log_callback:
            self.log_callback(message)
        else:
            print(message)

    def load_model(self):
        # Check if the student's custom model.h5 exists in the working directory
        if os.path.exists(self.custom_model_path):
            self.log(f"Custom model '{self.custom_model_path}' found! Loading Keras model...")
            try:
                self.model = tf.keras.models.load_model(self.custom_model_path)
                self.use_custom_model = True
                self.log("Custom model loaded successfully. Sports supported: Cricket, Football, Basketball.")
                return True
            except Exception as e:
                self.log(f"Error loading custom model: {e}. Falling back to pre-trained MobileNetV2.")
        
        self.log("Loading pre-trained MobileNetV2 (ImageNet) for 5-sport organization...")
        
        # Ensure weights are cached locally with a visual progress bar
        weights_url = "https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224.h5"
        keras_home = os.path.expanduser('~/.keras')
        weights_dir = os.path.join(keras_home, 'models')
        weights_path = os.path.join(weights_dir, 'mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224.h5')
        
        if not os.path.exists(weights_path):
            self.log("Model weights not found in local cache. Preparing download...")
            try:
                import urllib.request
                os.makedirs(weights_dir, exist_ok=True)
                self.log("Downloading weights from Google APIs (14MB)...")
                
                headers = {'User-Agent': 'Mozilla/5.0'}
                req = urllib.request.Request(weights_url, headers=headers)
                
                with urllib.request.urlopen(req) as response:
                    total_size = int(response.info().get('Content-Length', 0))
                    block_size = 1024 * 32  # 32KB block
                    downloaded = 0
                    last_percent = -1
                    
                    with open(weights_path, 'wb') as f:
                        while True:
                            buffer = response.read(block_size)
                            if not buffer:
                                break
                            f.write(buffer)
                            downloaded += len(buffer)
                            
                            if total_size > 0:
                                percent = int((downloaded / total_size) * 100)
                                if percent != last_percent and percent % 10 == 0:
                                    self.log(f"Weights Download: {percent}% ({downloaded / (1024*1024):.1f}MB/{total_size / (1024*1024):.1f}MB)")
                                    last_percent = percent
                self.log("Weights cached successfully.")
            except Exception as download_err:
                self.log(f"Connection issue: {download_err}. Reverting to standard Keras loader.")
        
        try:
            self.model = tf.keras.applications.MobileNetV2(weights='imagenet')
            self.use_custom_model = False
            self.log("Pre-trained MobileNetV2 loaded successfully. Sports supported: Cricket, Football, Basketball, Volleyball, Tennis.")
            return True
        except Exception as e:
            self.log(f"Critical error loading model: {e}")
            raise e

    def predict(self, image_path):
        if self.model is None:
            raise RuntimeError("Model has not been loaded yet. Call load_model() first.")
            
        if self.use_custom_model:
            # Custom model preprocessing (as in documentation: 150x150, normalize, expand dims)
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError("Could not read image file.")
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(img_rgb, (150, 150))
            img_array = np.asarray(resized, dtype=np.float32) / 255.0
            model_input = np.expand_dims(img_array, axis=0)
            
            predictions = self.model.predict(model_input, verbose=0)
            predicted_index = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_index])
            label = self.class_labels[predicted_index]
            
            # Create dict of preprocessing steps to match project requirement
            steps = {
                'Original': img_rgb,
                'RGB Conversion': img_rgb,
                'Resized (150x150)': resized,
                'Conversion to Array': img_array,
                'Normalization': img_array,
                'Model Input Prepared': model_input[0]
            }
            
            return label, confidence, steps
            
        else:
            # MobileNetV2 ImageNet preprocessing (224x224, preprocess_input, expand dims)
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError("Could not read image file.")
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(img_rgb, (224, 224))
            img_array = np.asarray(resized, dtype=np.float32)
            # MobileNetV2 preprocessing scales inputs to [-1, 1] range
            preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
            model_input = np.expand_dims(preprocessed, axis=0)
            
            predictions = self.model.predict(model_input, verbose=0)
            # Decode top 3 predictions
            decoded = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=3)[0]
            
            # Map decoded labels to target sports categories
            from config import SPORTS_MAPPING
            
            label = 'Unclassified'
            confidence = float(decoded[0][2]) # Fallback is top-1 score
            
            for class_id, class_name, score in decoded:
                mapped_name = SPORTS_MAPPING.get(class_name.lower())
                if mapped_name:
                    label = mapped_name
                    confidence = float(score)
                    break
                    
            # Create preprocessing steps dict for displaying in Single Predict
            steps = {
                'Original': img_rgb,
                'RGB Conversion': img_rgb,
                'Resized (224x224)': resized,
                'Conversion to Array': img_array,
                'Normalization': preprocessed, # Show preprocess_input result
                'Model Input Prepared': preprocessed
            }
            
            return label, confidence, steps
