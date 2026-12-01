from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from PIL import Image, UnidentifiedImageError
import io

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from .pipeline import run_pipeline
from .classifiers import classify_brain_mri as run_brain_classifier
from .classifiers import get_brain_classifier
from .enhance import EnhancementAgent
from .volume import analyze_volume, VolumeError

_enhancer = EnhancementAgent()

app=FastAPI(title="RadiaSense API",version="0.1.0",
 description="Research prototype imaging assistant. Not a clinical diagnostic system.")

@app.get("/")
def root():
    return {"project":"RadiaSense","status":"ready","warning":"Not for clinical use"}

@app.get("/health")
def health():
    return {"status":"ok","service":"RadiaSense API"}

@app.get("/classifiers")
def classifiers():
    return {"tasks":[get_brain_classifier().availability()]}

@app.post("/classify/brain-mri")
async def classify_brain_mri(image: UploadFile=File(...), task: str=Form("tumor"),
                             enhance: bool=Form(True)):
    raw=await image.read()
    if len(raw)>15*1024*1024: raise HTTPException(413,"Image exceeds 15 MB limit")
    try: im=Image.open(io.BytesIO(raw))
    except UnidentifiedImageError: raise HTTPException(400,"Unsupported or invalid image")
    if im.format not in ["PNG","JPEG","WEBP"]: raise HTTPException(400,"Use PNG, JPEG or WEBP")
    try:
        working, enhancement=_enhancer.process(im, enabled=enhance)
        result=run_brain_classifier(working,task)
        if enhancement.get("applied"):
            result["enhancement"]={k:v for k,v in enhancement.items() if k!="image"}
        return result
    except Exception as e: raise HTTPException(500,f"Classifier error: {e}")

@app.post("/volume/preview")
async def volume_preview(file: UploadFile=File(...), threshold: float=Form(0.5),
                         max_dim: int=Form(80), high_percentile: float=Form(99.0)):
    raw=await file.read()
    if len(raw)>100*1024*1024: raise HTTPException(413,"Volume exceeds 100 MB limit")
    try:
        return analyze_volume(file.filename or "volume",raw,threshold,max_dim,high_percentile)
    except VolumeError as e: raise HTTPException(400,str(e))
    except Exception as e: raise HTTPException(500,f"Volume error: {e}")

@app.post("/analyze")
async def analyze(image: UploadFile=File(...), modality: str=Form("X-Ray"),
                  concepts: str=Form("normal, suspicious opacity, mass-like region, artifact"),
                  enhance: bool=Form(True)):
    raw=await image.read()
    if len(raw)>15*1024*1024: raise HTTPException(413,"Image exceeds 15 MB limit")
    try: im=Image.open(io.BytesIO(raw))
    except UnidentifiedImageError: raise HTTPException(400,"Unsupported or invalid image")
    if im.format not in ["PNG","JPEG","WEBP"]: raise HTTPException(400,"Use PNG, JPEG or WEBP")
    try:
        concept_list=[c.strip() for c in concepts.split(",") if c.strip()]
        return run_pipeline(im,modality,concept_list,enhance=enhance)
    except Exception as e: raise HTTPException(500,f"Pipeline error: {e}")
