import numpy as np
from PIL import Image
from cellpose import models

p = "/export/home/bs2021/haocheng/3DReconstruction/Raw_Data/Neural3DRecon/BRCA_1000/images/TCGA-OL-A97C-01Z-00-DX1_26393_20079__x15736__y11653__sz1000.png"
img = np.array(Image.open(p).convert("RGB"))
print("img", img.shape, img.dtype)
print("has_Cellpose", hasattr(models, "Cellpose"))
print("has_CellposeModel", hasattr(models, "CellposeModel"))

for gpu in (True, False):
    print("probe_gpu", gpu)
    if hasattr(models, "CellposeModel"):
        m = models.CellposeModel(gpu=gpu)
        out = m.eval(img, channels=[0, 0], diameter=None)
    else:
        m = models.Cellpose(model_type="nuclei", gpu=gpu)
        out = m.eval(img, channels=[0, 0], diameter=None)
    masks = out[0]
    print("ok", gpu, masks.shape, masks.dtype, int(masks.max()))
