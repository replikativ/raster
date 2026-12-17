__device__ __forceinline__ void mma(float *r, unsigned a, unsigned b, unsigned c,
                                   unsigned d, unsigned e, unsigned f) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(r[0]), "+f"(r[1]), "+f"(r[2]), "+f"(r[3])
                 : "r"(a),"r"(b),"r"(c),"r"(d),"r"(e),"r"(f));
}
