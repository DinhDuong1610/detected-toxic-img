import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
import io
import uvicorn

CLASS_NAMES = ['safe', 'violence']
MODEL_PATH = "model/toxic_detector_final.pth"

app = FastAPI(title="Toxic Image Detection API")


def load_model():
    print("Đang tải model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.resnet50(weights=None)

    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, len(CLASS_NAMES))
    )

    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    print("Model đã sẵn sàng!")
    return model, device


model, device = load_model()

image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


@app.get("/")
def home():
    return {"message": "API kiểm tra ảnh độc hại đang chạy."}


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Chỉ chấp nhận file ảnh (jpg, png).")

    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")

        img_tensor = image_transforms(image).unsqueeze(0)
        img_tensor = img_tensor.to(device)

        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)

        probs = probabilities[0].tolist()

        result = {}
        for i, class_name in enumerate(CLASS_NAMES):
            result[class_name] = round(probs[i] * 100, 2)

        top_class = CLASS_NAMES[probs.index(max(probs))]

        return {
            "filename": file.filename,
            "prediction": top_class,
            "confidence": result,
            "is_toxic": top_class != "safe"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý ảnh: {str(e)}")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)