import scipy.io as sio, glob, os, sys, numpy as np, collections, hashlib
root=sys.argv[1]
seen=collections.defaultdict(list); odd=collections.Counter(); rows=[]
for d in sorted(os.listdir(root)):
    n=0; secs=0; rates=[]; nus=[]; sp=0; skipped=0
    for f in sorted(glob.glob(os.path.join(root,d,'*.mat'))):
        n+=1; h=hashlib.sha1(); used=False
        for t in sio.loadmat(f)['CAttached'][0]:
            t=t[0][0]; names=t.dtype.names
            if names is None or 'fluo_time' not in names or 'fluo_mean' not in names or 'events_AP' not in names:
                odd[(d,str(names)[:80])]+=1; skipped+=1; continue
            ft=np.squeeze(t['fluo_time']).astype(float).ravel(); fm=np.squeeze(t['fluo_mean']).astype(float).ravel()
            m=min(len(ft),len(fm)); ft=ft[:m]; fm=fm[:m]; ok=~np.isnan(ft); ft=ft[ok]; fm=fm[ok]
            if len(ft)<10: continue
            r=1/np.nanmean(np.diff(ft)); rates.append(r); nus.append(np.nanmedian(np.abs(np.diff(fm)))*100/np.sqrt(r))
            ev=np.ravel(t['events_AP']).astype(float); ev=ev[~np.isnan(ev)]; sp+=len(ev); secs+=ft[-1]-ft[0]; used=True
            h.update(np.round(ev,1).tobytes())
        if used: seen[h.hexdigest()].append(d+'/'+os.path.basename(f))
    q=np.percentile(nus,[0,25,50,75,100]) if nus else [0]*5
    rows.append((d,n,skipped,secs/60,np.median(rates) if rates else 0,*q,sp))
print('%-40s %4s %3s %7s %6s  nu: min  q25  med  q75  max   spikes'%('dataset','n','sk','min','rate'))
for r in rows: print('%-40s %4d %3d %7.1f %6.1f  %5.2f %5.2f %5.2f %5.2f %6.2f %7d'%r)
print('odd',dict(odd))
dup=[v for v in seen.values() if len(v)>1]
print('duplicate groups by spike hash:',len(dup))
for v in dup[:8]: print('  ',v)
print('   ... groups involving DS03-DS20 only:',sum(all(x.split('-')[0] in ['DS%02d'%k for k in range(3,21)] for x in v) for v in dup))
