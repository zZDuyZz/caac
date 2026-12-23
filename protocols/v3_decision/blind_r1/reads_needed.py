"""How many blind reads a grader check needs (Section 6.3, Appendix F.2). With no wrong answer among m reads of passed answers,
the 95% Clopper-Pearson bound on their wrong share q is 1-0.05**(1/m), about 3/m. A grading tolerance a is then shown when
q*N/(W+q*N) <= a, where N answers were passed and W failed (and wrong). Usage: python reads_needed.py R2_ROWS
R2_ROWS: rows.jsonl.gz of the Lock 5 pool under the sentence rule (lock5_analysis/regrade5.py). Reading added two more wrong
answers among the served ones (lock5_analysis/README.md, kind sent_only, indices 37 and 52). Standard library only."""
import gzip,json,math,sys,collections
def reads(N,W,a):
    q=a*W/((1-a)*N);return q,math.log(0.05)/math.log(1-q)
key=json.load(open('sample_key.json'));res=json.load(open('result.json'))
N1=key['n_right_population'];W1=res['failed_read']-res['failed_right']
q1,m1=reads(N1,W1,0.30)
R=collections.defaultdict(dict)
for l in gzip.open(sys.argv[1],'rt'):
    r=json.loads(l);R[r['qid']][(r['model'],r['draw'])]=r
served=wrong=0
for x in R.values():
    a,b=x[('cheap-duo',0)],x[('cheap-duo',1)]
    if a.get('answer_key') is not None and a.get('answer_key')==b.get('answer_key'): served+=1;wrong+=not a['correct']
wrong+=2
q2,m2=reads(served-wrong,wrong,0.02)
out={'R1':{'passed':N1,'wrong':W1,'tolerance':0.30,'q':q1,'reads':m1},'R2':{'served_by_small':served,'passed':served-wrong,'wrong':wrong,'tolerance':0.02,'q':q2,'reads':m2}}
json.dump(out,open('reads_needed.json','w'),indent=1);print(json.dumps(out,indent=1))
