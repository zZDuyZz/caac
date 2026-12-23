"""Recomputes the blind check of Appendix F.2 from the files in this folder. Standard library only."""
import csv,json,math
k={x['id']:x for x in json.load(open('sample_key.json'))['key']}
A={r['id']:r for r in csv.DictReader(open('grades_all.csv'))};B={r['id']:r for r in csv.DictReader(open('grades_second.csv'))}
passed=[i for i in A if k[i]['stratum']=='graded_right'];failed=[i for i in A if k[i]['stratum']=='graded_wrong']
fa=sum(A[i]['verdict']!='Right' for i in passed);fr=sum(A[i]['verdict']=='Right' for i in failed)
n=len(passed);ucb=1-0.05**(1/n) if fa==0 else None
print('passed read',n,'wrong among them',fa,'95% upper bound',round(ucb,4) if ucb else 'see exact')
print('failed read',len(failed),'right among them',fr)
N=json.load(open('sample_key.json'))['n_right_population'];wrong=len(failed)-fr
print('bound on the share a of wrong answers served',round(ucb*N/(wrong+ucb*N),3))
print('second grading agrees',sum(A[i]['verdict']==B[i]['verdict'] for i in B),'of',len(B))
json.dump({'passed_read':n,'passed_wrong':fa,'ucb95_wrong_share_of_passed':ucb,'failed_read':len(failed),'failed_right':fr,'bound_a':ucb*N/(wrong+ucb*N),'second_agree':sum(A[i]['verdict']==B[i]['verdict'] for i in B),'second_n':len(B)},open('result.json','w'),indent=1)
