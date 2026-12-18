// Explicit, offline calibration only. No allocations in the inference process.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "link probe: %s\n", cudaGetErrorString(e));
        exit(1);
    }
}

static std::string uuid(int device) {
    cudaDeviceProp p;
    check(cudaGetDeviceProperties(&p, device));
    std::string s = "GPU-";
    for (int i=0; i<16; i++) {
        char hex[3];
        if (i==4 || i==6 || i==8 || i==10) s += '-';
        snprintf(hex, sizeof(hex), "%02x", (unsigned char)p.uuid.bytes[i]);
        s += hex;
    }
    return s;
}

int main() {
    constexpr size_t big = 8U << 20;
    int count = 0;
    check(cudaGetDeviceCount(&count));
    if (count < 2) { fprintf(stderr, "Need at least two visible GPUs\n"); return 1; }
    unsigned char *stage;
    check(cudaHostAlloc(&stage, big, cudaHostAllocPortable));
    std::vector<unsigned char> data(big), got(big);
    std::vector<void *> ptr(count);
    std::vector<std::string> ids;
    for (int i=0; i<count; ++i) {
        check(cudaSetDevice(i));
        ids.push_back(uuid(i));
        check(cudaMalloc(&ptr[i], big));
    }
    std::string json = "{\"Links\":{";
    for (int i=0; i<count; ++i) {
        if (i) json += ",";
        json += "\"" + ids[i] + "\":{";
        bool first = true;
        for (int j=0; j<count; ++j) {
            if (i==j) continue;
            check(cudaSetDevice(i));
            for (size_t k=0; k<big; k++) data[k] = (k*73 + k/257 + i*31 + j) & 255;
            check(cudaMemcpy(ptr[i], data.data(), big, cudaMemcpyHostToDevice));
            int can = 0;
            check(cudaDeviceCanAccessPeer(&can, i, j));
            auto measure = [&](bool peer, size_t bytes) {
                check(cudaSetDevice(j));
                check(cudaMemset(ptr[j], 0, bytes));
                check(cudaDeviceSynchronize());
                check(cudaSetDevice(i));
                std::vector<double> times;
                for (int k=0; k<8; ++k) {
                    auto start = std::chrono::steady_clock::now();
                    if (peer) {
                        check(cudaMemcpyPeerAsync(ptr[j],j,ptr[i],i,bytes,0));
                        check(cudaDeviceSynchronize());
                    } else {
                        check(cudaMemcpy(stage,ptr[i],bytes,cudaMemcpyDeviceToHost));
                        check(cudaSetDevice(j));
                        check(cudaMemcpy(ptr[j],stage,bytes,cudaMemcpyHostToDevice));
                        check(cudaDeviceSynchronize());
                        check(cudaSetDevice(i));
                    }
                    if (k) times.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
                }
                check(cudaSetDevice(j));
                check(cudaMemcpy(got.data(),ptr[j],bytes,cudaMemcpyDeviceToHost));
                check(cudaSetDevice(i));
                if (memcmp(data.data(),got.data(),bytes)) {
                    fprintf(stderr,"Transfer verification failed: %d -> %d\n",i,j);
                    exit(2);
                }
                std::sort(times.begin(),times.end());
                return times[3];
            };
            const double hs=measure(false,16384), hb=measure(false,big);
            double ps=0, pb=0;
            if (can && cudaDeviceEnablePeerAccess(j,0)==cudaSuccess) {
                ps=measure(true,16384);
                pb=measure(true,big);
                check(cudaDeviceDisablePeerAccess(j));
            } else {
                cudaGetLastError();
            }
            const bool direct = ps>0 && ps<=hs && pb<=1.25*hb;
            fprintf(stderr,"%s -> %s 16KiB/8MiB us staged %.2f/%.2f peer %.2f/%.2f preferred %s\n",
                    ids[i].c_str(),ids[j].c_str(),hs,hb,ps,pb,direct?"peer":"staged");
            if (!first) json += ",";
            first=false;
            json += "\"" + ids[j] + "\":" + std::to_string(direct ? ps+pb : hs+hb);
        }
        json += "}";
    }
    for (int i=0;i<count;i++) {check(cudaSetDevice(i)); check(cudaFree(ptr[i]));}
    check(cudaFreeHost(stage));
    printf("%s}}\n",json.c_str());
}
