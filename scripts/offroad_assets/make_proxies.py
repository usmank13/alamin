"""Regenerate metric proxy triangles from Inicio db05fd93 src/site/site_assets.py."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(sys.argv[1])/"src/site"))
import site_assets
data={}
for kind in ("dump_truck","dozer","container","cone","barrier","rock"):
    vertices,faces=site_assets.build(kind,{"seed":7})["body"]
    data[kind+"_v"]=np.asarray(vertices,dtype=np.float32)
    data[kind+"_f"]=np.array([(f[0],f[i],f[i+1]) for f in faces for i in range(1,len(f)-1)],np.int32)
np.savez_compressed(sys.argv[2],**data)
