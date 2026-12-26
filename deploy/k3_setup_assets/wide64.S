// K3 A100 VLEN=1024 bits, IEEE binary16 inputs and output.
// Args: A (16-row packed panel), B (two consecutive 16-column packed
// panels), C row-major, ldc in halfwords, K/8 > 0. Same 16x16 packing.
.text
.p2align 3
.global our_a100_16x32
.hidden our_a100_16x32
.type our_a100_16x32,@function
our_a100_16x32:
    addi t3,a1,256
    vsetvli t0,zero,e32,m2,ta,ma
    vmv.v.i v16,0
    vmv.v.i v18,0
    vmv.v.i v20,0
    vmv.v.i v22,0
    vmv.v.i v24,0
    vmv.v.i v26,0
    vmv.v.i v28,0
    vmv.v.i v30,0
    vsetvli t0,zero,e16,m1,ta,ma
.Lwide_k:
    addi t1,a0,128
    addi t2,a1,128
    addi t4,t3,128
    vle16.v v2,(a0)
    vle16.v v4,(t1)
    vle16.v v8,(a1)
    vle16.v v10,(t2)
    vle16.v v12,(t3)
    vle16.v v14,(t4)
    smt.vfwmadot v16,v2,v8
    smt.vfwmadot v24,v4,v8
    smt.vfwmadot v18,v2,v10
    smt.vfwmadot v26,v4,v10
    smt.vfwmadot v20,v2,v12
    smt.vfwmadot v28,v4,v12
    smt.vfwmadot v22,v2,v14
    smt.vfwmadot v30,v4,v14
    addi a0,a0,256
    addi a1,a1,1024
    addi t3,t3,1024
    addi a4,a4,-1
    bnez a4,.Lwide_k
    vfncvt.f.f.w v0,v16
    vfncvt.f.f.w v1,v18
    vfncvt.f.f.w v2,v20
    vfncvt.f.f.w v3,v22
    vfncvt.f.f.w v4,v24
    vfncvt.f.f.w v5,v26
    vfncvt.f.f.w v6,v28
    vfncvt.f.f.w v7,v30
    // Each e64 lane now contains four consecutive FP16 columns. A tile's
    // 16 aligned stores go to 8 output rows, using offsets in bytes.
    vsetvli t0,zero,e16,mf4,ta,ma
    vid.v v14
    vsrl.vi v15,v14,1
    slli t2,a3,1
    vmul.vx v15,v15,t2
    vand.vi v14,v14,1
    vsll.vi v14,v14,3
    vadd.vv v14,v14,v15
    vsetvli t0,zero,e64,m1,ta,ma
    slli t2,a3,4
    add t1,a2,t2
    vsuxei16.v v0,(a2),v14
    vsuxei16.v v4,(t1),v14
    addi a2,a2,16
    addi t1,t1,16
    vsuxei16.v v1,(a2),v14
    vsuxei16.v v5,(t1),v14
    addi a2,a2,16
    addi t1,t1,16
    vsuxei16.v v2,(a2),v14
    vsuxei16.v v6,(t1),v14
    addi a2,a2,16
    addi t1,t1,16
    vsuxei16.v v3,(a2),v14
    vsuxei16.v v7,(t1),v14
    ret
.size our_a100_16x32,.-our_a100_16x32
.section .note.GNU-stack,"",@progbits
