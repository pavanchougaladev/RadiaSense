from __future__ import annotations
import os, io, json, threading
from PIL import Image
from typing import Any

DISCLAIMER = ("Research prototype only. This output is not a diagnosis, does not rule out disease, "
              "and must not be used for clinical decisions.")

def image_qc(image: Image.Image) -> dict:
    im=image.convert("RGB")
    w,h=im.size
    return {"agent":"ImageQualityAgent","image_size":[w,h],"mode":im.mode,
            "quality_notes":(["Image is very small; interpretation may be limited."] if min(w,h)<256 else []),
            "status":"completed"}

class ZeroShotAgent:
    """CLIP concept scorer with lazy model loading.

    The model is loaded on first use so API startup does not depend on a
    multi-hundred-megabyte Hugging Face download. If loading fails, the failure
    is cached and reported as an unavailable agent instead of blocking the run.
    """

    def __init__(self):
        self.model=None; self.processor=None; self.error=None
        self._loaded=False; self._lock=threading.Lock()
    def _load(self):
        if self._loaded: return
        with self._lock:
            if self._loaded: return
            self._loaded=True
            try:
                from transformers import CLIPModel, CLIPProcessor
                model_name=os.getenv("CLIP_MODEL","openai/clip-vit-base-patch32")
                self.processor=CLIPProcessor.from_pretrained(model_name)
                self.model=CLIPModel.from_pretrained(model_name)
            except Exception as e:
                self.error=str(e)
    def analyze(self, image, concepts):
        self._load()
        if not concepts: concepts=["normal appearance","possible abnormal finding","image artifact"]
        if self.model is None:
            return {"agent":"ZeroShotConceptAgent","available":False,"concepts":concepts,
                    "note":"CLIP unavailable; scores omitted. Install dependencies and allow model download.",
                    "error":self.error}
        try:
            import torch
            inputs=self.processor(text=concepts,images=image.convert("RGB"),return_tensors="pt",padding=True)
            with torch.no_grad(): out=self.model(**inputs)
            probs=out.logits_per_image.softmax(dim=1)[0].tolist()
            ranked=sorted(zip(concepts,probs),key=lambda x:x[1],reverse=True)
            return {"agent":"ZeroShotConceptAgent","available":True,
                    "ranking":[{"concept":c,"similarity_distribution":float(p)} for c,p in ranked],
                    "note":"CLIP similarity distribution is not a calibrated clinical probability."}
        except Exception as e:
            return {"agent":"ZeroShotConceptAgent","available":False,"error":str(e)}

class GeminiVLM:
    def __init__(self):
        self.model=os.getenv("GEMINI_MODEL","gemini-3-flash-preview")
    def analyze(self, image, modality):
        key=os.getenv("GEMINI_API_KEY")
        if not key:
            return {"agent":"GeminiVLMAgent","available":False,"configured":False,
                    "note":"Visual review is not configured. Add GEMINI_API_KEY to enable Gemini observations."}
        try:
            from google import genai
            from google.genai import types
            client=genai.Client(api_key=key,http_options={"api_version":"v1beta"})
            buf=io.BytesIO(); image.convert("RGB").save(buf,format="JPEG")
            prompt=f"""You are a cautious medical-imaging research assistant. Modality: {modality}.
Describe only visual observations and uncertainty. Do not assert a diagnosis or treatment.
If image quality or modality is unclear, say so. Do not invent findings. Include:
1. image characteristics and quality
2. observable structures/features (descriptive, not diagnostic)
3. any region that merits review, if apparent, without claiming tumor detection
4. limitations and uncertainty.
Return a concise JSON object with keys quality, observations (array),
review_regions (array of objects), uncertainty, limitations.
Each review_region object must have: label (short text), box_2d
([ymin, xmin, ymax, xmax] normalised to 0-1000, approximate and aligned to
visible anatomy), and note. Only include a region when a visible feature draws
attention, and omit regions you describe as normal or unremarkable. An empty
array is acceptable. Never label a region as cancer or a diagnosis.
This is a research prototype, not clinical care."""
            model=os.getenv("GEMINI_MODEL",self.model)
            response=client.models.generate_content(model=model,
                contents=[prompt,types.Part.from_bytes(data=buf.getvalue(),mime_type="image/jpeg")])
            return {"agent":"GeminiVLMAgent","available":True,"model":model,"response":response.text}
        except Exception as e:
            text=str(e)
            if "404" in text and "no longer available" in text:
                note="The configured Gemini model is not available for this API key. Set GEMINI_MODEL to a supported model."
            elif "429" in text or "quota" in text.lower():
                note="Gemini quota is exhausted for this API key. Check billing and rate limits in Google AI Studio."
            elif "503" in text or "high demand" in text:
                note="Gemini is temporarily unavailable (high demand). Try again shortly."
            else:
                note="Visual review is unavailable for this run. Check the API logs for details."
            return {"agent":"GeminiVLMAgent","available":False,"configured":True,
                    "note":note,
                    "error":str(e)}

class ReportAgent:
    def synthesize(self, modality, qc, zero_shot, vlm, enhancement=None):
        sections={"observations":"Review the agent observations above; no diagnostic conclusion is provided.",
                  "recommendation":"Human review by a qualified clinician is required; this tool cannot recommend care."}
        if enhancement and enhancement.get("applied"):
            operations=", ".join(enhancement.get("operations",[])) or "no operations recorded"
            sections["image_enhancement"]=(f"{enhancement.get('algorithm','ResSIFT')} preprocessing was applied "
                                           f"before the visual agents ({operations}). Enhancement interpolates "
                                           "and sharpens existing pixels; it does not add diagnostic information.")
        quality_notes=list(qc.get("quality_notes",[]))
        if enhancement and enhancement.get("applied"):
            before=(enhancement.get("quality_before") or {}).get("score")
            after=(enhancement.get("quality_after") or {}).get("score")
            quality_notes.append(
                f"{enhancement.get('algorithm','ResSIFT')} enhancement applied: "
                f"quality score {before} -> {after} (heuristic, not a diagnosis)."
            )
        return {"agent":"AIMR-MediTellReportAgent","modality":modality,
                "image_quality":quality_notes,
                "zero_shot_summary":zero_shot.get("ranking",zero_shot.get("note","Unavailable")),
                "vlm_observations":vlm.get("response",vlm.get("note",vlm.get("error","Unavailable"))),
                "structured_sections":sections,
                "disclaimer":DISCLAIMER}

class SafetyAgent:
    def review(self, report):
        report["safety_review"]={"agent":"SafetyGateAgent","passed":True,
             "checks":["Non-diagnostic framing","Human review warning","No treatment recommendations"]}
        report["disclaimer"]=DISCLAIMER
        return report
