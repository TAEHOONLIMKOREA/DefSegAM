import json, os, sys
import numpy as np
base=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
names=['ce-w10','tv0.7','lov','w3']
rr={}
for n in names:
    p=os.path.join(base, n, 'recall_report.json')
    if os.path.isfile(p): rr[n]=json.load(open(p))
for d in ['hbnu','legacy']:
    print('==',d)
    print(f"{'run':8s} {'tau':>5s} {'mIoU':>6s} {'P':>6s} {'R':>6s} {'F2':>6s} {'Ptol':>6s} {'Rtol':>6s} {'objR':>6s} {'objAny':>6s} {'FA/l':>6s}  b/c/a")
    for n,j in rr.items():
        for t in sorted(j['data'][d]['taus'],key=float):
            m=j['data'][d]['taus'][t]['mean']
            print(f"{n:8s} {t:>5s} {m['defect_miou']:6.3f} {m['precision']:6.3f} {m['recall']:6.3f} {m['f2']:6.3f} {m['precision_tol']:6.3f} {m['recall_tol']:6.3f} {m['obj_recall']:6.3f} {m['obj_recall_any']:6.3f} {m['false_alarm_obj20_per_layer']:6.1f}  {m['fp_share_boundary']:.2f}/{m['fp_share_confusion']:.2f}/{m['fp_share_alarm']:.2f}")
    # matched-recall precision (interp over tau curve), and matched-FA object recall
    print('-- matched comparisons')
    def curve(j,xk,yk):
        pts=sorted((j['data'][d]['taus'][t]['mean'][xk], j['data'][d]['taus'][t]['mean'][yk]) for t in j['data'][d]['taus'])
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    if 'ce-w10' in rr:
        r0=rr['ce-w10']['data'][d]['taus']['0']['mean']['recall']; fa0=rr['ce-w10']['data'][d]['taus']['0']['mean']['false_alarm_obj20_per_layer']
        for n,j in rr.items():
            x,y=curve(j,'recall','precision'); pm=np.interp(r0,x,y) if x.min()<=r0<=x.max() else float('nan')
            x2,y2=curve(j,'false_alarm_obj20_per_layer','obj_recall'); om=np.interp(fa0,x2,y2) if x2.min()<=fa0<=x2.max() else float('nan')
            x3,y3=curve(j,'false_alarm_obj20_per_layer','obj_recall_any'); om3=np.interp(fa0,x3,y3) if x3.min()<=fa0<=x3.max() else float('nan')
            best=max(j['data'][d]['taus'][t]['mean']['defect_miou'] for t in j['data'][d]['taus']); bf2=max(j['data'][d]['taus'][t]['mean']['f2'] for t in j['data'][d]['taus'])
            print(f"{n:8s} P@R={r0:.3f}: {pm:.3f}   objR@FA={fa0:.0f}: {om:.3f}  objAny@FA: {om3:.3f}   best mIoU over tau {best:.3f}  best F2 {bf2:.3f}")
    print('-- per class IoU at tau 0')
    for n,j in rr.items():
        pc=j['data'][d]['taus']['0']['per_class']
        print(f"{n:8s} "+' '.join(f"{c}:{pc[c]['iou']:.3f}(P{pc[c]['precision'] or 0:.2f}/R{pc[c]['recall'] or 0:.2f})" for c in ['IS','PS','RS','RH','SE','SP','OM','DB'] if pc[c].get('present')))
