from PIL import Image
from .agents import image_qc, ZeroShotAgent, GeminiVLM, ReportAgent, SafetyAgent
from .enhance import EnhancementAgent
from .highlight import FindingHighlightAgent

_zero=ZeroShotAgent()
_vlm=GeminiVLM()
_report=ReportAgent()
_safety=SafetyAgent()
_enhancer=EnhancementAgent()
_highlight=FindingHighlightAgent()

def run_pipeline(image: Image.Image, modality="X-Ray", concepts=None, enhance=True):
    concepts=[x.strip() for x in (concepts or []) if x.strip()]
    qc=image_qc(image)
    working, enhancement=_enhancer.process(image, enabled=bool(enhance))
    zs=_zero.analyze(working,concepts)
    vlm=_vlm.analyze(working,modality)
    highlight=_highlight.build(working,vlm)
    report=_report.synthesize(modality,qc,zs,vlm,enhancement)
    return {"workflow":"RadiaSense multi-agent pipeline",
            "agents":[qc,enhancement,zs,vlm,highlight],
            "final_report":_safety.review(report)}
