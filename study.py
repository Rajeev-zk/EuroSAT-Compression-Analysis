"""EuroSAT paired compression study. Run from a fresh working directory."""
import os, copy, random, hashlib, json, math, struct, platform
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from weight_codec import quantize, dequantize, sparse, restore

OUT = Path('results')
OUT.mkdir(exist_ok=True)
SEEDS = [17, 43, 91]
BUDGET = 128*1024
LEVELS = {'prune':[20,40,60,70,80,85,90,95,98,99], 'bits':[8,4,2]}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EPOCHS = 18
NAMES = 'AnnualCrop Forest HerbaceousVegetation Highway Industrial Pasture PermanentCrop Residential River SeaLake'.split()
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.set_num_threads(2)

def data():
    if os.getenv('EUROSAT_DIR'):
        root = Path(os.environ['EUROSAT_DIR'])
    else:
        import kagglehub
        root = Path(kagglehub.dataset_download('apollo2506/eurosat-dataset'))
    groups = defaultdict(list)
    for p in sorted(root.rglob('*')):
        if p.suffix.lower() in ['.jpg','.jpeg','.png']:
            label = p.parent.name if p.parent.name in NAMES else p.stem.split('_')[0]
            if label in NAMES:
                groups[label].append(p)
    rng = random.Random(2026)
    splits = defaultdict(list)
    seen = set()
    for c in NAMES:
        items = []
        for p in groups[c]:
            with Image.open(p) as im:
                rgb = np.array(im.convert('RGB').resize((64,64)))
            key = hashlib.sha256(rgb.tobytes()).hexdigest()
            if key not in seen:
                seen.add(key)
                items.append((rgb,NAMES.index(c),key))
        assert len(items)>=200, f'Check RGB dataset path for {c}: {len(items)} files'
        rng.shuffle(items)
        n = len(items)//10
        for tag,part in zip(['test','val','train'],[items[:n],items[n:2*n],items[2*n:]]):
            splits[tag].extend(part)
    pd.DataFrame([(k,NAMES[y],h) for k,rows in splits.items() for _,y,h in rows],
                 columns=['split','class','sha256']).to_csv(OUT/'split.csv',index=False)
    print({k:len(v) for k,v in splits.items()})
    return splits

class Tiles(Dataset):
    def __init__(self, rows, augment=False):
        self.rows,self.augment = rows,augment
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,i):
        x,y,_ = self.rows[i]
        x = torch.from_numpy(x).permute(2,0,1)
        if self.augment:
            x = x.rot90(random.randrange(4),(1,2))
            if random.random()<.5:
                x = x.flip(2)
        return x,y

def model():
    layers = []
    channels = 3
    for w in (24,48,96,128):
        layers.extend([nn.Conv2d(channels,w,3,padding=1,bias=False),
                       nn.BatchNorm2d(w),nn.ReLU(),nn.MaxPool2d(2)])
        channels=w
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(128,10))

def epoch(net,loader,opt=None):
    net.train(opt is not None)
    cm = torch.zeros(100,dtype=torch.long,device=DEVICE)
    total = torch.zeros((),device=DEVICE)
    with torch.set_grad_enabled(opt is not None):
        for x,y in loader:
            x,y = x.to(DEVICE).float()/127.5-1,y.to(DEVICE)
            logits = net(x)
            loss = nn.functional.cross_entropy(logits,y)
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.detach()*len(y)
            cm += torch.bincount(10*y+logits.argmax(1),minlength=100)
    cm = cm.cpu().reshape(10,10)
    return dict(loss=total.item()/len(loader.dataset),acc=cm.trace().item()/len(loader.dataset),
                **dict(zip(NAMES,(cm.diag()/cm.sum(1)).tolist())))

def train(seed,splits,val):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loader = DataLoader(Tiles(splits['train'],True),batch_size=128,shuffle=True)
    net = model().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
    best = math.inf
    history = []
    for e in range(EPOCHS):
        tr = epoch(net,loader,opt)
        v = epoch(net,val)
        sched.step()
        history.append(dict(seed=seed,epoch=e+1,train_loss=tr['loss'],train_acc=tr['acc'],val_loss=v['loss'],val_acc=v['acc']))
        print(seed,e+1,round(v['acc'],4),flush=True)
        if v['loss']<best:
            best = v['loss']
            state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            net.to(DEVICE)
    return state,history

def targets(state):
    return [k for k,v in state.items() if v.ndim>=2 and k.endswith('weight')]

def save(state,path,kind='base',level=0,layer='all'):
    keys = targets(state) if layer=='all' else [layer]
    header,blocks = [],[]
    for k,v in state.items():
        x = v.numpy()
        raw = x.tobytes()
        mode = 'raw'
        if k in keys and kind=='prune':
            a = x.flatten()
            count = int(len(a)*level/100)
            a[np.argsort(np.abs(a),kind='stable')[:count]]=0
            raw,mode = sparse(a.tolist()),'mask'
        if k in keys and kind=='bits':
            raw,mode = quantize(x.flatten().tolist(),level),'int'
        header.append([k,x.dtype.str,list(x.shape),mode,len(raw)])
        blocks.append(raw)
    meta = json.dumps(header,separators=(',',':')).encode()
    path.write_bytes(struct.pack('<I',len(meta))+meta+b''.join(blocks))
    return path.stat().st_size

def read(path):
    buf = path.read_bytes()
    start = struct.unpack_from('<I',buf)[0]+4
    state = {}
    for k,dtype,shape,mode,n in json.loads(buf[4:start]):
        raw = buf[start:start+n]
        start += n
        if mode=='mask':
            raw = restore(raw)
        if mode=='int':
            raw = dequantize(raw)
        state[k] = torch.from_numpy(np.frombuffer(raw,dtype=dtype).reshape(shape).copy())
    assert start==len(buf)
    return state

def evaluate_file(path,loader):
    net = model()
    net.load_state_dict(read(path))
    return epoch(net.to(DEVICE),loader)

def sweep(seed,state,val):
    path = OUT/f'baseline_{seed}.bin'
    size = save(state,path)
    assert all(torch.equal(state[k],v) for k,v in read(path).items())
    base = evaluate_file(path,val)
    rows = []
    tests = [('base',0,'all')]
    for kind,levels in LEVELS.items():
        tests.extend((kind,l,'all') for l in levels)
        tests.extend((kind,l,key) for key in targets(state) for l in levels)
    for kind,l,key in tests:
        path = OUT/'trial.bin'
        size = save(state,path,kind,l,key)
        result = evaluate_file(path,val)
        rows.append(dict(seed=seed,kind=kind,level=l,layer=key,bytes=size,**result,
                         **{'drop_'+c:100*(base[c]-result[c]) for c in ['acc']+NAMES}))
    path.unlink()
    return rows

from analysis_rules import frontier,cliff

def report(df,hist):
    cols = ['kind','level','layer']
    avg = df.groupby(cols,as_index=False).mean(numeric_only=True).drop(columns='seed')
    avg['sd_acc'] = df.groupby(cols).acc.std().values
    avg['sd_loss'] = df.groupby(cols).loss.std().values
    avg['sd_bytes'] = df.groupby(cols).bytes.std().values
    avg['sd_drop_pp'] = df.groupby(cols).drop_acc.std().values
    avg.to_csv(OUT/'summary.csv',index=False)
    allrows = avg[avg.layer=='all']
    single = avg[avg.layer!='all']
    base = allrows[allrows.kind=='base'].iloc[0]
    pareto = pd.DataFrame(frontier(allrows.to_dict('records')))
    pareto.to_csv(OUT/'frontier.csv',index=False)
    fig,ax = plt.subplots(figsize=(9,5))
    ax.plot(pareto.bytes/1024,100*pareto.acc,'k--',label='Non-dominated')
    for k,g in allrows.groupby('kind'):
        ax.errorbar(g.bytes/1024,100*g.acc,yerr=100*g.sd_acc,fmt='o',label=k,capsize=3)
        for r in g.itertuples():
            ax.annotate(str(r.level) if k!='base' else 'FP32',(r.bytes/1024,100*r.acc),xytext=(3,6),textcoords='offset points',fontsize=8)
    ax.axvline(BUDGET/1024,color='grey',ls=':')
    ax.set(xlabel='File size (KiB)',ylabel='Validation accuracy (%)',title='EuroSAT • three seeds, ±1 standard deviation')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/'frontier.png')
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    for seed,g in hist.groupby('seed'):
        for ax,m in zip(axes,['loss','acc']):
            ax.plot(g.epoch,g['train_'+m],ls='--',label=f'{seed} train')
            ax.plot(g.epoch,g['val_'+m],label=f'{seed} validation')
            ax.set(xlabel='Epoch',ylabel=m)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT/'training.png')
    plt.close(fig)
    lines = ['# EuroSAT compression results',
             f'FP32 averaged {base.acc:.2%} validation accuracy and {base.loss:.4f} cross-entropy at {base.bytes:,.0f} bytes.',
             'A cliff is the first adjacent decrease of at least five percentage points. Its location depends on the tested grid. Positive drops indicate worse performance.']
    fig,axes = plt.subplots(2,2,figsize=(13,9))
    for j,(kind,levels) in enumerate(LEVELS.items()):
        g = allrows[allrows.kind==kind].set_index('level').loc[levels].reset_index()
        seq = [base.to_dict()]+g.to_dict('records')
        pair = cliff(seq)
        lines.append('## '+kind)
        if pair:
            a,b = pair
            lines.append(f"First cliff from {a['level'] or 'FP32'} to {b['level']} ({a['acc']:.2%} to {b['acc']:.2%}).")
        else:
            b = seq[-1]
            lines.append('No five-point cliff on this grid. Inspecting the most aggressive setting instead.')
        layer = single[(single.kind==kind)&(single.level==b['level'])].sort_values('drop_acc',ascending=False).iloc[0]
        drops = {c:b['drop_'+c] for c in NAMES}
        hi,lo = max(drops,key=drops.get),min(drops,key=drops.get)
        lines.append(f"At {b['level']}, the largest isolated layer drop was {layer.layer} ({layer.drop_acc:.2f} pp). Class drops ranged from {lo} ({drops[lo]:.2f} pp) to {hi} ({drops[hi]:.2f} pp).")
        lines.append('Pruning removes low-magnitude connections. At high sparsity even moderately sized connections disappear.' if kind=='prune' else 'Fewer bits widen rounding intervals. A single large weight can set the scale for a whole tensor and round small values to zero.')
        lines.append('Isolated drops identify vulnerable layers. Their effects may interact, so they cannot be added to establish causality.')
        early = {}
        for c in NAMES:
            early[c] = next((str(r['level']) for r in seq[1:] if r['drop_'+c]>=5),'none')
        lines.append('First setting with ≥5 pp class loss vs baseline — '+', '.join(f'{c} {v}' for c,v in early.items()))
        for ax,table,title in [(axes[j,0],single[single.kind==kind].pivot(index='layer',columns='level',values='drop_acc').loc[:,levels],'One layer at a time'),
                               (axes[j,1],g.set_index('level')[['drop_'+c for c in NAMES]].T,'Class accuracy loss')]:
            im = ax.imshow(table.values,aspect='auto',cmap='coolwarm',vmin=-max(abs(table.values).max(),1),vmax=max(abs(table.values).max(),1))
            ax.set_xticks(range(len(levels)),levels)
            ax.set_yticks(range(len(table)),[str(v).replace('drop_','') for v in table.index])
            ax.set(title=title,xlabel='Sparsity (%)' if kind=='prune' else 'Bits')
            fig.colorbar(im,ax=ax,label='pp')
    fig.tight_layout()
    fig.savefig(OUT/'sensitivity.png')
    plt.close(fig)
    candidates = allrows[(allrows.bytes<=BUDGET)&(allrows.kind!='base')].sort_values(['acc','bytes'],ascending=[False,True])
    valid = candidates[(candidates.drop_acc<=3)&(candidates[['drop_'+c for c in NAMES]].max(axis=1)<=10)]
    lines.append('## 128 KiB decision')
    if valid.empty:
        lines.append('No configuration satisfies the budget and both quality constraints.')
        if candidates.empty:
            return lines,None
        lines.append('The following is a diagnostic fallback only.')
    pick = (candidates if valid.empty else valid).iloc[0]
    lines.append(f'{pick.kind} {int(pick.level)} at {pick.bytes:,.0f} bytes, validation accuracy {pick.acc:.2%} ± {pick.sd_acc:.2%} SD and mean loss {pick.loss:.4f}.')
    return lines,pick

def main():
    splits = data()
    val = DataLoader(Tiles(splits['val']),batch_size=256)
    rows,hist = [],[]
    for seed in SEEDS:
        state,h = train(seed,splits,val)
        hist.extend(h)
        rows.extend(sweep(seed,state,val))
        pd.DataFrame(rows).to_csv(OUT/'runs.csv',index=False)
        pd.DataFrame(hist).to_csv(OUT/'history.csv',index=False)
    lines,pick = report(pd.DataFrame(rows),pd.DataFrame(hist))
    if pick is not None:
        test = DataLoader(Tiles(splits['test']),batch_size=256)
        final = []
        for seed in SEEDS:
            p = OUT/f'baseline_{seed}.bin'
            q = OUT/f'selected_{seed}.bin'
            assert save(read(p),q,pick.kind,int(pick.level))<=BUDGET
            for label,path in [('baseline',p),('selected',q)]:
                final.append(dict(seed=seed,model=label,**evaluate_file(path,test)))
        scores = pd.DataFrame(final)
        scores.to_csv(OUT/'test.csv',index=False)
        lines.append('Held-out mean accuracy — '+', '.join(f'{k} {v:.2%}' for k,v in scores.groupby('model').acc.mean().items()))
    lines.append('Random image splits can share geographic context. These results do not establish performance in new regions. Three seeds provide limited precision.')
    (OUT/'REPORT.md').write_text('\n\n'.join(lines),encoding='utf8')
    print(*lines,sep='\n')
    config = dict(seeds=SEEDS,levels=LEVELS,budget=BUDGET,epochs=EPOCHS,split_seed=2026,
                  torch=str(torch.__version__),device=DEVICE,python=platform.python_version(),optimizer='AdamW',lr=.003)
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    import shutil
    shutil.make_archive('EuroSAT_results','zip',OUT)

def upload():
    import wandb
    cfg = json.loads((OUT/'config.json').read_text())
    with wandb.init(project='eurosat-compression',config=cfg) as run:
        for file in ['runs','summary','history','frontier','test']:
            path = OUT/(file+'.csv')
            if path.exists():
                run.log({file:wandb.Table(dataframe=pd.read_csv(path))})
        for p in OUT.glob('*.png'):
            run.log({p.stem:wandb.Image(str(p))})
        run.log({'report':wandb.Html((OUT/'REPORT.md').read_text(encoding='utf8').replace('\n','<br>'),inject=False)})
        print(run.url)

if __name__=='__main__':
    main()
