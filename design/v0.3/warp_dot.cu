__device__ __forceinline__ void mma(float *r, unsigned a, unsigned b, unsigned c,
                                   unsigned d, unsigned e, unsigned f) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(r[0]), "+f"(r[1]), "+f"(r[2]), "+f"(r[3])
                 : "r"(a),"r"(b),"r"(c),"r"(d),"r"(e),"r"(f));
}

extern "C" __global__ void warp_dot(const uint4* __restrict__ w,
                                    const uint4* __restrict__ x, float* y) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x * ROWS + lane / 4;
    float acc[ROWS/16][N/8][4] = {};
    #pragma unroll UNROLL
    for (int k = warp * 4 + lane % 4; k < K/8; k += 4 * WARPS) {
        uint4 act[N/8];
        #pragma unroll
        for (int t=0; t<N/8; ++t)
            act[t] = x[(8*t + lane/4) * (K/8) + k];
        #pragma unroll
        for (int h=0; h<ROWS/16; ++h) {
            uint4 a = w[(row+16*h) * (K/8) + k], b = w[(row+16*h+8) * (K/8) + k];
            #pragma unroll
            for (int t=0; t<N/8; ++t) {
                uint4 c = act[t];
                mma(acc[h][t], a.x,b.x,a.y,b.y,c.x,c.y);
                mma(acc[h][t], a.z,b.z,a.w,b.w,c.z,c.w);
            }
        }
    }
    __shared__ float tmp[WARPS][ROWS*N];
    #pragma unroll
    for(int h=0; h<ROWS/16; ++h)
      for(int t=0;t<N/8;t++)
        for(int i=0;i<4;i++)
          tmp[warp][(16*h + lane/4 + 8*(i/2))*N + t*8 + 2*(lane%4)+i%2]=acc[h][t][i];
    __syncthreads();
    for(int i=threadIdx.x;i<ROWS*N;i+=32*WARPS){
      float p=0;
      #pragma unroll
      for(int j=0;j<WARPS;j++) p+=tmp[j][i];
      y[blockIdx.x*ROWS*N+i]=p;
    }
}
