from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from predict import predictor

app = FastAPI(
    title="Food Recognition API",
    description="API for recognizing food images and returning nutritional information. Designed for production and mobile integration.",
    version="1.0.0"
)

# Enable CORS to allow requests from any frontend (e.g., Flutter app)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", tags=["Health Check"])
def read_root():
    return {
        "status": "online",
        "message": "Welcome to the Food Recognition API! Use /docs to see the available endpoints.",
        "model_loaded": predictor.is_ready
    }

@app.post("/predict", tags=["Prediction"], summary="Predict Food from Image")
async def predict_food(file: UploadFile = File(...)):
    """
    Upload an image of food to get the predicted class and its nutritional values.
    
    Returns:
    - **food**: Best predicted food class
    - **confidence**: Prediction confidence (0-100)
    - **calories**: Estimated calories
    - **protein**: Estimated protein (g)
    - **carbs**: Estimated carbohydrates (g)
    - **fat**: Estimated fat (g)
    - **top_3_alternatives**: The next 2 best guesses
    """
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File uploaded is not an image. Please upload a JPEG or PNG file.")
        
    try:
        # Read image bytes
        image_bytes = await file.read()
        
        # Make prediction using our predict.py module
        result = predictor.predict(image_bytes)
        
        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])
            
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
