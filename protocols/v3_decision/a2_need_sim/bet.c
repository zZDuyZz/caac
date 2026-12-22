#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static uint64_t s[4];
static inline uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(void){uint64_t r=rl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return r;}
static inline double u01(void){return (nx()>>11)*0x1.0p-53;}
void seed(uint64_t z){for(int i=0;i<4;i++){z+=0x9e3779b97f4a7c15ULL;uint64_t x=z;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;s[i]=x^(x>>31);}}
/* log-wealth maximum of the fixed-n bet; reject at a iff >= log(1/a) */
double bet(const double*x,int n,double lo,double hi,double level){
 double lmax=0.9/(-lo),prior=(hi-lo)*(hi-lo)/4,c=2*log(1/level),lk=0,b=0,s1=0,s2=0;
 for(int m=0;m<n;m++){double v=prior;if(m){double mu=s1/m;v=(prior+s2-m*mu*mu)/(m+1);}
  double l=sqrt(c/(n*v));if(l>lmax)l=lmax;lk+=log1p(l*x[m]);if(lk>b)b=lk;s1+=x[m];s2+=x[m]*x[m];}
 return b;}
double betidx(const double*x,const int*ix,int n,double lo,double hi,double level){
 double*y=malloc(sizeof(double)*n);for(int i=0;i<n;i++)y[i]=x[ix[i]];double r=bet(y,n,lo,hi,level);free(y);return r;}
static void draw(double*x,int n,double eps,double th,double del,double*mean){double a=(th+del)/2,S=0;for(int i=0;i<n;i++){double u=u01();double D=u<a?1:(u<th?-1:0);S+=D;x[i]=eps-D;}*mean=S/n;}
double power(int n,double eps,double th,double del,double level,int reps){
 double*x=malloc(8*n),m;int g=0;for(int r=0;r<reps;r++){draw(x,n,eps,th,del,&m);g+=bet(x,n,eps-1,eps+1,level)>=log(1/level);}free(x);return (double)g/reps;}
/* E2: out[0..5] = correct,wrong for whole, split-margin, split-cheapest */
void e2(int n,int K,double eps,double th,const double*del,double delta,int reps,double*out){
 int h=n/2;double*x=malloc(8L*n*K);double T1=log(1/delta),TK=log(K/delta);
 for(int i=0;i<6;i++)out[i]=0;
 for(int r=0;r<reps;r++){int bw=-1,bm=-1,bc=-1;double mm=9;int*o=malloc(4*K);
  for(int k=0;k<K;k++)o[k]=k;for(int k=K-1;k>0;k--){int j=nx()%(k+1);int t=o[k];o[k]=o[j];o[j]=t;}
  double*ma=malloc(8*K);
  for(int k=0;k<K;k++){double m;draw(x+(long)k*n,n,eps,th,del[k],&m);double S=0;for(int i=0;i<h;i++)S+=eps-x[(long)k*n+i];ma[k]=S/h;if(ma[k]<mm){mm=ma[k];bm=k;}}
  for(int q=0;q<K;q++){int k=o[q];if(bc<0&&ma[k]<=eps)bc=k;if(bw<0&&bet(x+(long)k*n,n,eps-1,eps+1,delta/K)>=TK)bw=k;}
  if(mm>eps)bm=-1;
  if(bw>=0)out[del[bw]<=eps?0:1]++;
  if(bm>=0&&bet(x+(long)bm*n+h,n-h,eps-1,eps+1,delta)>=T1)out[del[bm]<=eps?2:3]++;
  if(bc>=0&&bet(x+(long)bc*n+h,n-h,eps-1,eps+1,delta)>=T1)out[del[bc]<=eps?4:5]++;
  free(o);free(ma);}
 for(int i=0;i<6;i++)out[i]/=reps;free(x);}
