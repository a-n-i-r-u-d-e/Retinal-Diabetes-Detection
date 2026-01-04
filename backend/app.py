from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from .predict_diabetes import predict as predict_diabetes
from .predict_heart import predict as predict_heart

app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict/diabetes")
async def predict_diabetes_api(file: UploadFile = File(...)):
    image_bytes = await file.read()
    prediction = predict_diabetes(image_bytes)
    return {"prediction": prediction}

@app.post("/predict/heart")
async def predict_heart_api(file: UploadFile = File(...)):
    image_bytes = await file.read()
    prediction = predict_heart(image_bytes)
    return {"prediction": prediction}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
