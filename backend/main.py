from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import torch
import io
import os
from PIL import Image
from model import SimpleUNet
import torchvision.transforms as T

# Global State
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load Model on Startup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleUNet().to(device)
    
    # Path to the trained weights
    model_path = "checkpoints/cleartext_vgg.pth"
    
    if os.path.exists(model_path):
        # map_location ensures CPU compatibility if trained on GPU
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        ml_models["model"] = model
        ml_models["device"] = device
        print(f"✅ Model loaded from {model_path}")
    else:
        print(f"⚠️ Warning: No model found at {model_path}. Inference will fail.")
    
    yield
    ml_models.clear()

app = FastAPI(lifespan=lifespan)

# Allow React Frontend (Port 5173 usually) to access this
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/deblur")
async def deblur_image(file: UploadFile = File(...)):
    # 1. Read Image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    # 2. Preprocess
    transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor()
    ])
    input_tensor = transform(image).unsqueeze(0).to(ml_models["device"])
    
    # 3. Inference
    with torch.no_grad():
        output = ml_models["model"](input_tensor)
    
    # 4. Post-process (Clamp to valid image range)
    output = output.squeeze().cpu().clamp(0, 1)
    output_image = T.ToPILImage()(output)
    
    # 5. Return Response
    img_byte_arr = io.BytesIO()
    output_image.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    
    from fastapi.responses import StreamingResponse
    return StreamingResponse(img_byte_arr, media_type="image/png")