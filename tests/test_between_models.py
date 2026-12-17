import numpy as np
import pandas as pd

from brats_seg.fpsize import between_models


def test_between_models_paired_difference():
    rows=[]
    for m,off in (("unet",0.02),("swinunetr",0.0)):
        for t in (0,50):
            for i in range(30): rows.append(dict(model=m,split="test",threshold=t,case_id=f"c{i}",patient=f"p{i}",lw_dice_ET=0.7+off+(0.03 if t else 0)+0.01*np.sin(i)))
    r=between_models(pd.DataFrame(rows),{"unet":50,"swinunetr":50}); assert abs(r["after_filter"][0]-0.02)<1e-6
