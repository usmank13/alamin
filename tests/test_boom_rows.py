import numpy as np
import pytest

from scene_pipeline.contracts import PipelineError
from scene_pipeline.rhizome import visible_row_geometry


def test_boom_nearest_rows_preserve_native_overflow_and_row_ids():
    plants={};labels={};rows=[]
    for i,y in enumerate([-2.,-1.,0.,1.,2.,3.]):
        name=f'p{i}'
        labels[name]=i+1
        plants[name]=dict(category='crop',row_id=f'r{i}',position_m=[0.,y,0.])
        rows.append(dict(id=f'r{i}',endpoints_m=[[-3.,y],[3.,y]]))
    manifest=dict(instances=plants,rows=rows)
    visible=np.arange(1,7).reshape(2,3)
    with pytest.raises(PipelineError,match='four-row'):
        visible_row_geometry(visible,labels,manifest)
    result=visible_row_geometry(visible,labels,manifest,near_xy=np.array([0.,1.49]))
    assert result['row_overflow']
    assert [r['id'] for r in result['rows']]==[3,4,2,5]
    within=visible_row_geometry(visible[:,1:],labels,manifest,near_xy=np.zeros(2))
    assert not within['row_overflow']
    assert len(within['rows'])==4
