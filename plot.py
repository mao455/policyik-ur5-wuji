from pathlib import Path
import json,csv,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
A=Path('artifacts')
colors={'left':'#027e80','right':'#d55521'}
def curves():
    rows=list(csv.DictReader((A/'validation.csv').open()))
    fig,axes=plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
    for i,(item,label,target) in enumerate([('mean','Mean errors within tolerance (%)',90),('hold','All 20 samples within tolerance (%)',85),('mm','Median terminal position error (mm)',10),('deg','Median terminal rotation error (degrees)',2)]):
        ax=axes.flat[i]
        ax.set_title(label,loc='left',fontsize=12)
        ax.axhline(target,color='#75869a',ls='--',lw=1)
        for side in colors:
            sub=[x for x in rows if x['side']==side]
            ax.plot([float(x['steps'])/1e6 for x in sub],[float(x[item])*(100/256 if i<2 else 1) for x in sub],
                    marker='o' if side=='left' else 'x',ms=6,color=colors[side],label=side,linestyle='-' if side=='left' else ':')
        if i<2:ax.set_ylim(-2,102)
        else:
            ax.set_yscale('log')
            ax.set_xlabel('Total transitions (millions)')
        ax.grid(alpha=.15)
        ax.spines[['top','right']].set_visible(False)
        if i==0:ax.legend(frameon=False)
    fig.suptitle('UR5 + Wuji    /    Fixed validation    /    256 pairs, 10 mm and 2°',fontsize=16)
    fig.savefig(A/'validation.png',dpi=160)
    plt.close(fig)
if __name__=='__main__':curves()
