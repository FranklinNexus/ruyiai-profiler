// Using wider access granularity avoids eight short stores per 8x8 transpose.
.text
.p2align 3
.global our_pack_b16
.hidden our_pack_b16
.type our_pack_b16,@function
our_pack_b16:
    // Read 8 consecutive K rows, each with 32 adjacent N values.
    // Interleave into 32 columns x 8 K for one 16x32 compute tile.
    li t0,32
    vsetvli zero,t0,e16,m1,ta,ma
    vle16.v v8,(a0)
    add a0,a0,a1
    vle16.v v9,(a0)
    add a0,a0,a1
    vle16.v v10,(a0)
    add a0,a0,a1
    vle16.v v11,(a0)
    add a0,a0,a1
    vle16.v v12,(a0)
    add a0,a0,a1
    vle16.v v13,(a0)
    add a0,a0,a1
    vle16.v v14,(a0)
    add a0,a0,a1
    vle16.v v15,(a0)
    vsseg8e16.v v8,(a2)
    ret
.size our_pack_b16,.-our_pack_b16
.p2align 3
.global our_pack_a16
.hidden our_pack_a16
.type our_pack_a16,@function
our_pack_a16:
    // Each input row contributes eight FP16 = two adjacent 64-bit words.
    // Fetch 16 rows at stride 2*K then write interleaved words into one
    // contiguous 16x8 halfword panel (unchanged order).
    vsetivli zero,16,e64,m1,ta,ma
    vlsseg2e64.v v8,(a0),a1
    vsseg2e64.v v8,(a2)
    ret
.size our_pack_a16,.-our_pack_a16
.section .note.GNU-stack,"",@progbits
