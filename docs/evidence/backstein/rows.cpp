#include "basalt/kernels/cpu/mxfp4_neon.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" void ggml_vec_dot_mxfp4_q8_0(int,float*,size_t,const void*,size_t,const void*,size_t,int);

#ifndef ROW_COUNT
#define ROW_COUNT 256
#endif

int main() {
    constexpr int width=2048, rows=ROW_COUNT, blocks=width/32, row_bytes=blocks*17;
    std::mt19937 rng(1701);
    std::vector<uint8_t> weights(rows*row_bytes), activations(8*blocks*34);
    for (size_t i=0;i<weights.size();++i)
        weights[i]=i%17==0 ? 123+rng()%8 : rng();
    for (size_t i=0;i<activations.size();++i)
        activations[i]=i%34==0 ? 0 : i%34==1 ? 0x34 : rng();
    const void* input[8];
    float reference[8][rows], candidate[8][rows];
    float* output[8];
    for(int t=0;t<8;++t) {
        input[t]=activations.data()+t*blocks*34;
        output[t]=candidate[t];
    }
    puts("tokens,pair,ggml_us,basalt_us");
    for(int tokens : {1,2,4,8}) {
        for(int pair=-1;pair<9;++pair) {
            double us[2];
            for(int step=0;step<2;++step) {
                int side=(step+(pair+1)%2)%2;
                auto start=std::chrono::steady_clock::now();
                for(int rep=0;rep<12;++rep) {
                    if(side) basalt::kernels::cpu::mxfp4_neon_down_rows(weights.data(),row_bytes,width,input,tokens,output,0,rows);
                    else for(int t=0;t<tokens;++t) for(int r=0;r<rows;++r)
                        ggml_vec_dot_mxfp4_q8_0(width,&reference[t][r],0,weights.data()+r*row_bytes,0,input[t],0,1);
                }
                us[side]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/12;
            }
            if(std::memcmp(reference,candidate,tokens*sizeof(reference[0]))) {fputs("mismatch\n",stderr);return 1;}
            if(pair>=0) std::printf("%d,%d,%.3f,%.3f\n",tokens,pair,us[0],us[1]);
        }
    }
}
