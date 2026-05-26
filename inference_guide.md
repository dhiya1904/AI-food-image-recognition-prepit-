# Inference & API Guide

This guide explains how to run the backend and test your `/predict` endpoint. The backend uses **FastAPI**, which is blazing fast and creates auto-generated API documentation.

## Running the Backend

1. **Activate your environment** (if using a virtual environment):
   ```bash
   .\venv\Scripts\activate
   ```

2. **Start the FastAPI server**:
   Run the following command from the same directory as `app.py`:
   ```bash
   uvicorn app:app --reload --host 0.0.0.0 --port 8000
   ```
   *Note: `--reload` automatically restarts the server if you change the code. `--host 0.0.0.0` allows access from other devices on your local network (useful for Flutter mobile app testing).*

## Testing the API

Once the server is running, it will be available at `http://localhost:8000`.

### Using the Built-in Swagger UI (Easiest)
1. Open your browser and go to `http://localhost:8000/docs`.
2. Expand the `POST /predict` endpoint.
3. Click "Try it out".
4. Upload an image using the file chooser.
5. Click "Execute" and scroll down to see the JSON response.

### Using cURL (Command Line)
You can test the endpoint using `curl` from a new terminal window:
```bash
curl -X 'POST' \
  'http://localhost:8000/predict' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'file=@path_to_your_test_image.jpg'
```

### Using Python Requests
If you are integrating this API into another Python script:
```python
import requests

url = "http://localhost:8000/predict"
file_path = "path_to_your_test_image.jpg"

with open(file_path, "rb") as f:
    files = {"file": (file_path, f, "image/jpeg")}
    response = requests.post(url, files=files)

print(response.json())
```

## JSON Output Format
The API will return a JSON object like this:
```json
{
  "food": "biryani",
  "confidence": 96.2,
  "calories": 290.0,
  "protein": 9.0,
  "carbs": 35.0,
  "fat": 12.0
}
```
If the model detects a food class but it isn't found in the nutrition datasets, it will return the class and confidence, but `null` for the macros.
