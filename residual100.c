#include <immintrin.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
// Scan each activated cone once. The envelope uses only previously exposed residuals.
int grow(int count, int seed, const int64_t *order,const float *scores,
 const float **weights,const int64_t **ids,const int64_t *sizes,const float *x,
 int *opened,float *leader,int conservative){
    float best=-FLT_MAX, maxerr=0;
    int token=-1;
    double sum2=0;
    for(int i=0;i<count;i++){
        int64_t c=order[i];
        float proxy=scores[c];
        if(i>=seed){
            double tension=proxy+maxerr+(conservative?sqrt(sum2/i):0)-best;
            if(tension<0)break;
        }
        const float *w=weights[c];
        float peak=-FLT_MAX;
        for(int r=0;r<sizes[c];r++,w+=896){
            __m512 a=_mm512_setzero_ps(),b=a,d=a,e=a;
            for(int k=0;k<896;k+=64){
#define STEP(v,j) v=_mm512_fmadd_ps(_mm512_loadu_ps(w+k+j),_mm512_loadu_ps(x+k+j),v)
                STEP(a,0);STEP(b,16);STEP(d,32);STEP(e,48);
#undef STEP
            }
            float z=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a,b),_mm512_add_ps(d,e)));
            if(z>peak)peak=z;
            if(z>best){best=z;token=ids[c][r];}
        }
        if(sizes[c]){
            float residual=peak-proxy;
            if(residual>maxerr)maxerr=residual;
            sum2+=residual*residual;
        }
        *opened=i+1;
    }
    *leader=best;
    return token;
}
