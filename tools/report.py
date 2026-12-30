"""Run from repository root with Python 3.9+."""
import csv
import json
from pathlib import Path

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def metrics(row):
    if 'domains' in row:
        row=row['domains']['cugmine']
    m=row['confusion']
    assert len(m)==6 and all(len(r)==6 for r in m)
    ious=[m[i][i]/(sum(m[i])+sum(r[i] for r in m)-m[i][i]) for i in range(6)]
    stored=row.get('iou',row.get('class_IoU'))
    for name,v in zip(['grass','forest','building','road','bare','water'],ious):
        assert abs(v-stored.get(name,stored.get('bare_land') if name=='bare' else None))<1e-6
    avg=sum(ious)/6
    oa=sum(m[i][i] for i in range(6))/sum(map(sum,m))
    assert abs(avg-row.get('miou',row.get('mIoU')))<1e-6
    assert abs(oa-row.get('oa',row.get('OA')))<1e-6
    return [avg,oa,*ious,m[0][4]/sum(m[0]),m[4][0]/sum(m[4]),m[5][5]/sum(r[5] for r in m),m[5][5]/sum(m[5])]

rows=[]
for file in sorted(Path('archive').glob('*/runs/*/final.json')):
    d=read(file)
    val=metrics(d['validation'])[0]
    test=metrics(d.get('test') or d.get('geographic_test') or d['test_comparison']['enabled'])
    rows.append([file.parent.name,d.get('params',d.get('parameters')),d['best_epoch'],
                 d.get('last_epoch',d.get('completed_epochs')),*[f'{100*x:.2f}' for x in [val,*test]],str(file)])
rows.sort(key=lambda r:-float(r[5]))
with open('results/metrics.csv','w',newline='',encoding='utf-8') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('model params best_epoch last_epoch val_mIoU test_mIoU OA grass forest building road bare water grass_to_bare bare_to_grass water_precision water_recall source'.split())
    w.writerows(rows)
table=['|实验 · 点击查原始结果|参数 M|最佳/结束轮|验证|测试|OA|草地|林地|建筑|道路|裸地|水体|',
       '|---|'+'---:|'*11]
for name,params,best,last,*v in rows:
    table.append(f'|[{name}]({v[-1]})|{params/1e6:.2f}|{best}/{last}|'+'|'.join(v[:9])+'|')
path=Path('README.md')
a,b='<!-- scores -->','<!-- end scores -->'
s=path.read_text()
path.write_text(s.split(a)[0]+a+'\n'+'\n'.join(table)+'\n'+b+s.split(b)[1])
print('Checked',len(rows),'validation and test pairs')
