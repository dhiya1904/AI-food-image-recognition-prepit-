import os
import json
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
from pathlib import Path
from io import BytesIO

MODEL_PATH = "saved_models/food_recognition_model.keras"
CLASS_INDICES_PATH = "class_indices.json"
NUTRITION_DIR = "dataset_nutrition"

class FoodPredictor:
    def __init__(self):
        self.model = None
        self.class_names = {}
        self.nutrition_db = {}
        self.is_ready = False
        
        self.load_system()

    def load_system(self):
        """Loads the model, class indices, and builds the nutrition database."""
        # 1. Load Model
        if os.path.exists(MODEL_PATH):
            try:
                self.model = tf.keras.models.load_model(MODEL_PATH)
                print(f"Loaded model from {MODEL_PATH}")
            except Exception as e:
                print(f"Error loading model: {e}")
        else:
            print(f"Warning: Model not found at {MODEL_PATH}. Please run train.py first.")
            
        # 2. Load class indices
        if os.path.exists(CLASS_INDICES_PATH):
            with open(CLASS_INDICES_PATH, 'r') as f:
                indices = json.load(f)
                # Invert mapping: index -> class_name
                self.class_names = {v: k for k, v in indices.items()}
                print(f"Loaded {len(self.class_names)} class indices.")
        else:
            print(f"Warning: {CLASS_INDICES_PATH} not found. Please run train.py first.")

        # 3. Load nutrition DB
        self._build_nutrition_db()
        
        if self.model is not None and self.class_names:
            self.is_ready = True

    def _build_nutrition_db(self):
        """Scans the nutrition directory for CSVs and builds a lookup dictionary."""
        if not os.path.exists(NUTRITION_DIR):
            print(f"Warning: Nutrition directory '{NUTRITION_DIR}' not found.")
            return
            
        csv_files = list(Path(NUTRITION_DIR).rglob('*.csv'))
        if not csv_files:
            print("No CSV files found in nutrition directory.")
            return
            
        for file in csv_files:
            try:
                df = pd.read_csv(file)
                
                # Flexibly find columns containing relevant keywords
                food_col = next((c for c in df.columns if 'food' in c.lower() or 'name' in c.lower() or 'item' in c.lower()), None)
                cal_col = next((c for c in df.columns if 'calor' in c.lower()), None)
                pro_col = next((c for c in df.columns if 'protein' in c.lower()), None)
                carb_col = next((c for c in df.columns if 'carb' in c.lower()), None)
                fat_col = next((c for c in df.columns if 'fat' in c.lower()), None)
                
                if not food_col:
                    continue
                    
                for _, row in df.iterrows():
                    food_name = str(row[food_col]).strip().lower()
                    
                    def safe_float(val):
                        try:
                            # Handle cases where value might be a string like "10g"
                            if pd.isna(val): return None
                            if isinstance(val, str):
                                import re
                                val = re.sub(r'[^\d.]', '', val)
                                if not val: return None
                            return float(val)
                        except:
                            return None

                    self.nutrition_db[food_name] = {
                        "calories": safe_float(row[cal_col]) if cal_col else None,
                        "protein": safe_float(row[pro_col]) if pro_col else None,
                        "carbs": safe_float(row[carb_col]) if carb_col else None,
                        "fat": safe_float(row[fat_col]) if fat_col else None,
                    }
            except Exception as e:
                print(f"Error processing {file}: {e}")
                
        print(f"Loaded {len(self.nutrition_db)} nutrition entries.")

    def get_nutrition_for_class(self, class_name):
        """Matches the predicted class name to the nutrition database."""
        target = class_name.lower().replace("_", " ")
        
        # Exact match
        if target in self.nutrition_db:
            return self.nutrition_db[target]
            
        # Partial match (fallback)
        for k, v in self.nutrition_db.items():
            if target in k or k in target:
                return v
                
        # No match found
        return {
            "calories": None,
            "protein": None,
            "carbs": None,
            "fat": None
        }

    def predict(self, image_bytes):
        """Runs inference on the image and returns predictions with macros."""
        if not self.is_ready:
            return {"error": "Model not loaded. Please ensure train.py was run successfully."}
            
        try:
            # Preprocess Image
            img = Image.open(BytesIO(image_bytes))
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img = img.resize((224, 224))
            img_array = np.array(img) / 255.0  # Normalize to [0, 1]
            img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
            
            # Predict
            predictions = self.model.predict(img_array, verbose=0)[0]
            
            # Get top 3 predictions
            top_3_indices = np.argsort(predictions)[-3:][::-1]
            
            best_idx = top_3_indices[0]
            best_class = self.class_names.get(best_idx, "Unknown")
            best_conf = float(predictions[best_idx]) * 100
            
            # Get Macros for the best prediction
            macros = self.get_nutrition_for_class(best_class)
            
            # Form response
            result = {
                "food": best_class,
                "confidence": round(best_conf, 2),
                "calories": macros["calories"],
                "protein": macros["protein"],
                "carbs": macros["carbs"],
                "fat": macros["fat"],
                "top_3_alternatives": [
                    {
                        "food": self.class_names.get(idx, "Unknown"),
                        "confidence": round(float(predictions[idx]) * 100, 2)
                    }
                    for idx in top_3_indices[1:]
                ]
            }
            
            return result
        except Exception as e:
            return {"error": str(e)}

# Initialize singleton to be used by FastAPI
predictor = FoodPredictor()
