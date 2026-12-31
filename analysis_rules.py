def frontier(rows):
    best = -1
    keep = []
    for i in sorted(rows,key=lambda r:(r['bytes'],-r['acc'])):
        if i['acc']>best:
            keep.append(i)
            best=i['acc']
    return keep

def cliff(rows):
    # In the predeclared order from gentle to aggressive compression.
    for prev,cur in zip(rows,rows[1:]):
        if prev['acc']-cur['acc']>=.05-1e-10:
            return prev,cur
    return None
