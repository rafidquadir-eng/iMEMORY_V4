"""Check both polarizer supports independently without reading sensor columns."""
from pathlib import Path
import hashlib,sys,zipfile
import pandas as pd
import numpy as np
from light import sha
path=Path(sys.argv[1])
assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
with zipfile.ZipFile(path) as z:
    print('channel,rows,levels,minimum,maximum,nominal_upper_present')
    for key in ['pol_1','pol_2']:
        with z.open('lt_interventions_standard_v1/uniform_'+key+'_strong.csv') as f:
            a=pd.read_csv(f,usecols=[key])[key].to_numpy()
        assert np.max(abs(a-a.round()))<.06
        levels=set(a.round().astype(int))
        print(key,len(a),len(levels),min(levels),max(levels),int(105 in levels),sep=',')
