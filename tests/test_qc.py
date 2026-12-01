from PIL import Image
from radiasense.agents import image_qc
def test_qc():
    out=image_qc(Image.new("RGB",(512,512)))
    assert out["image_size"]==[512,512]
