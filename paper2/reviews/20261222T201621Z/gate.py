"""Six frozen defect checks on isolated synthetic specifications."""
def guard(groups,day,views,source,models,metric):
    assert set(groups[0]).isdisjoint(groups[1])
    assert day<=0
    assert views==('feature','response')
    assert source=='expected'
    assert {'ridge','gated'}<=set(models)
    assert metric in {'mse'}

def test_faults():
    clean=[({1},{2}),0,('feature','response'),'expected',['ridge','gated'],'mse']
    for i,mutation in enumerate([({1},{1}),1,clean[2][::-1],'changed',['gated'],'ms']):
        guard(*clean)
        bad=clean.copy()
        bad[i]=mutation
        try:
            guard(*bad)
        except AssertionError:
            continue
        raise ValueError('Undetected fault')

if __name__=='__main__':
    test_faults()
