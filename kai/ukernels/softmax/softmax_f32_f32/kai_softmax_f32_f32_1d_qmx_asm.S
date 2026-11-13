//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//
// + Changes from Qualcomm Technologies, Inc. are provided under the following license:
// + Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// + SPDX-License-Identifier: BSD-3-Clause-Clear
//

#if defined(_MSC_VER)
    #define KAI_ASM_GLOBAL(name) GLOBAL name
    #define KAI_ASM_FUNCTION_TYPE(name)
    #define KAI_ASM_FUNCTION_LABEL(name) name PROC
    #define KAI_ASM_FUNCTION_END(name) ENDP

    #define KAI_ASM_CODE(name) AREA name, CODE, READONLY
    #define KAI_ASM_ALIGN
    #define KAI_ASM_LABEL(name) name
    #define KAI_ASM_INST(hex) DCD hex
    #define KAI_ASM_END END
#else
    #if defined(__APPLE__)
        #define KAI_ASM_GLOBAL(name) .globl _##name
        #define KAI_ASM_FUNCTION_TYPE(name)
        #define KAI_ASM_FUNCTION_LABEL(name) _##name:
        #define KAI_ASM_FUNCTION_END(name)
    #else
        #define KAI_ASM_GLOBAL(name) .global name
        #define KAI_ASM_FUNCTION_TYPE(name) .type name, %function
        #define KAI_ASM_FUNCTION_LABEL(name) name:
        #define KAI_ASM_FUNCTION_END(name) .size name, .-name
    #endif

    #define KAI_ASM_CODE(name) .text
    #define KAI_ASM_ALIGN .p2align 4,,11
    #define KAI_ASM_LABEL(name) name:
    #define KAI_ASM_INST(hex) .inst hex
    #define KAI_ASM_END
#endif

    // Taylor x4 assembly.
    // Processes four vectors per iteration with the Taylor exponential arithmetic,
    // a source-order sum, and predicated remainder paths.
    // p0: tail lanes. p1: all lanes, set once for the whole call.
    // x0: src, x1: dst, x2: length, x8: tail length, x9: element count of four vectors.
    // x14: last start index of a four-vector block, x15: last start index of a full vector.
    // x8-x15 and z0-z31 are scratch registers.

    KAI_ASM_CODE(softmax_f32_f32_1d_qmx)
    KAI_ASM_ALIGN
    KAI_ASM_GLOBAL(kai_kernel_softmax_f32_f32_1d_qmx)

KAI_ASM_FUNCTION_TYPE(kai_kernel_softmax_f32_f32_1d_qmx)
KAI_ASM_FUNCTION_LABEL(kai_kernel_softmax_f32_f32_1d_qmx)
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    KAI_ASM_INST(0xd503477f)  // smstart
    mov x8, #-1
    mov z3.s, #0xff7fffff
    ptrue p1.s
    incw x8
    rdvl x9, #1
    mov x10, xzr
    and x8, x2, x8
    mov z2.d, z3.d
    mov z1.d, z3.d
    whilelo p0.s, xzr, x8
    mov z0.d, z3.d
    cntw x15
    sub x14, x2, x9
    sub x15, x2, x15
    mov x11, x0
    cmp x9, x2
    b.hi label_max_remainder

    // Find the maximum in four independent vectors.
KAI_ASM_LABEL(label_max_x4)
    incb x10
    KAI_ASM_INST(0xa540a564)  // ld1w { z4.s }, p1/z, [x11]
    KAI_ASM_INST(0xa541a565)  // ld1w { z5.s }, p1/z, [x11, #1, mul vl]
    KAI_ASM_INST(0xa542a566)  // ld1w { z6.s }, p1/z, [x11, #2, mul vl]
    KAI_ASM_INST(0xa543a567)  // ld1w { z7.s }, p1/z, [x11, #3, mul vl]
    incb x11, all, mul #4
    fmax z0.s, p1/m, z0.s, z4.s
    fmax z1.s, p1/m, z1.s, z5.s
    fmax z2.s, p1/m, z2.s, z6.s
    fmax z3.s, p1/m, z3.s, z7.s
    cmp x10, x14
    b.ls label_max_x4

    // Reduce the maxima into z3, then handle full vectors and the predicated tail.
KAI_ASM_LABEL(label_max_remainder)
    mov x11, x10
    incw x11
    fmax z0.s, p1/m, z0.s, z1.s
    fmax z3.s, p1/m, z3.s, z2.s
    cmp x11, x2
    fmax z3.s, p1/m, z3.s, z0.s
    b.hi label_max_tail

KAI_ASM_LABEL(label_max_vector)
    KAI_ASM_INST(0xa54a4401)  // ld1w { z1.s }, p1/z, [x0, x10, lsl #2]
    incw x10
    fmax z3.s, p1/m, z3.s, z1.s
    cmp x10, x15
    b.ls label_max_vector

KAI_ASM_LABEL(label_max_tail)
    cbz x8, label_max_reduce
    KAI_ASM_INST(0xa54a4001)  // ld1w { z1.s }, p0/z, [x0, x10, lsl #2]
    fmax z3.s, p0/m, z3.s, z1.s

KAI_ASM_LABEL(label_max_reduce)
    fmaxv s0, p1, z3.s
    mov z1.s, s0
    mov z0.s, #0

    // Set up the Taylor coefficients and range-reduction constants once for the
    // x4, full-vector, and tail paths. z2: log2(e), z3: shift, z4: -shift,
    // z5 and z6: -ln(2) high and low parts, z7, z17, z16, z19, z18: c1-c5,
    // z26: underflow cutoff.
    mov w11, #43579
    mov w12, #127
    movk w11, #16312, lsl #16
    movk w12, #19200, lsl #16
    mov z2.s, w11
    mov w11, #29184
    mov z3.s, w12
    movk w12, #51968, lsl #16
    mov z4.s, w12
    mov w12, #48782
    movk w11, #48945, lsl #16
    movk w12, #46527, lsl #16
    mov z5.s, w11
    mov w11, #65526
    mov z6.s, w12
    mov w12, #65243
    movk w11, #16255, lsl #16
    movk w12, #16127, lsl #16
    mov z7.s, w11
    mov w11, #44851
    mov z17.s, w12
    mov w12, #40727
    movk w11, #15914, lsl #16
    movk w12, #15659, lsl #16
    mov z16.s, w11
    mov w11, #8208
    mov z19.s, w12
    mov w12, #18350
    movk w11, #15367, lsl #16
    movk w12, #49837, lsl #16
    mov z18.s, w11
    mov z26.s, w12
    mov x10, xzr
    cmp x9, x2
    b.hi label_exp_remainder
    mov x12, x0
    mov x11, x1

    // Compute four exponentials and accumulate them in source order.
    // z20-z23 hold the inputs, p2 and p3 hold the underflow lanes, and the
    // outputs finish in z24, z25, z20, and z21. x13 is the end index of the
    // next four-vector block.
KAI_ASM_LABEL(label_exp_x4)
    KAI_ASM_INST(0xa540a594)  // ld1w { z20.s }, p1/z, [x12]
    KAI_ASM_INST(0xa541a595)  // ld1w { z21.s }, p1/z, [x12, #1, mul vl]
    KAI_ASM_INST(0xa542a596)  // ld1w { z22.s }, p1/z, [x12, #2, mul vl]
    KAI_ASM_INST(0xa543a597)  // ld1w { z23.s }, p1/z, [x12, #3, mul vl]
    incb x10
    incb x12, all, mul #4
    fsub z20.s, z20.s, z1.s
    fsub z21.s, z21.s, z1.s
    mov x13, x10
    fsub z22.s, z22.s, z1.s
    fsub z23.s, z23.s, z1.s
    incb x13
    KAI_ASM_INST(0x0420bc78)  // movprfx z24, z3
    fmla z24.s, p1/m, z20.s, z2.s
    KAI_ASM_INST(0x0420bc79)  // movprfx z25, z3
    fmla z25.s, p1/m, z21.s, z2.s
    cmp x13, x2
    KAI_ASM_INST(0x0420bc7d)  // movprfx z29, z3
    fmla z29.s, p1/m, z22.s, z2.s
    KAI_ASM_INST(0x0420bc68)  // movprfx z8, z3
    fmla z8.s, p1/m, z23.s, z2.s
    fcmgt p2.s, p1/z, z26.s, z20.s
    fcmgt p3.s, p1/z, z26.s, z21.s
    fadd z27.s, z24.s, z4.s
    fadd z28.s, z25.s, z4.s
    lsl z24.s, z24.s, #23
    fadd z9.s, z29.s, z4.s
    lsl z25.s, z25.s, #23
    KAI_ASM_INST(0x0420be9e)  // movprfx z30, z20
    fmla z30.s, p1/m, z27.s, z5.s
    KAI_ASM_INST(0x0420bebf)  // movprfx z31, z21
    fmla z31.s, p1/m, z28.s, z5.s
    lsl z20.s, z29.s, #23
    lsl z21.s, z8.s, #23
    fmad z27.s, p1/m, z6.s, z30.s
    fmad z28.s, p1/m, z6.s, z31.s
    fadd z30.s, z8.s, z4.s
    KAI_ASM_INST(0x0420bedf)  // movprfx z31, z22
    fmla z31.s, p1/m, z9.s, z5.s
    fmul z10.s, z27.s, z27.s
    KAI_ASM_INST(0x0420be2b)  // movprfx z11, z17
    fmla z11.s, p1/m, z16.s, z27.s
    KAI_ASM_INST(0x0420be6c)  // movprfx z12, z19
    fmla z12.s, p1/m, z18.s, z27.s
    fmul z13.s, z28.s, z28.s
    KAI_ASM_INST(0x0420be2e)  // movprfx z14, z17
    fmla z14.s, p1/m, z16.s, z28.s
    KAI_ASM_INST(0x0420be6f)  // movprfx z15, z19
    fmla z15.s, p1/m, z18.s, z28.s
    fmla z31.s, p1/m, z9.s, z6.s
    KAI_ASM_INST(0x0420bee9)  // movprfx z9, z23
    fmla z9.s, p1/m, z30.s, z5.s
    fmul z27.s, z27.s, z7.s
    fmul z28.s, z28.s, z7.s
    fmla z11.s, p1/m, z12.s, z10.s
    fmla z14.s, p1/m, z15.s, z13.s
    fmad z30.s, p1/m, z6.s, z9.s
    fmul z9.s, z31.s, z31.s
    KAI_ASM_INST(0x0420be2c)  // movprfx z12, z17
    fmla z12.s, p1/m, z16.s, z31.s
    KAI_ASM_INST(0x0420be6f)  // movprfx z15, z19
    fmla z15.s, p1/m, z18.s, z31.s
    fmul z31.s, z31.s, z7.s
    fmla z27.s, p1/m, z11.s, z10.s
    fmla z28.s, p1/m, z14.s, z13.s
    fmul z10.s, z30.s, z30.s
    KAI_ASM_INST(0x0420be2b)  // movprfx z11, z17
    fmla z11.s, p1/m, z16.s, z30.s
    fmla z12.s, p1/m, z15.s, z9.s
    fmad z24.s, p1/m, z27.s, z24.s
    KAI_ASM_INST(0x0420be7b)  // movprfx z27, z19
    fmla z27.s, p1/m, z18.s, z30.s
    fmad z25.s, p1/m, z28.s, z25.s
    fmul z28.s, z30.s, z7.s
    fmla z31.s, p1/m, z12.s, z9.s
    fmad z27.s, p1/m, z10.s, z11.s
    mov z24.s, p2/m, #0
    fcmgt p2.s, p1/z, z26.s, z22.s
    mov z25.s, p3/m, #0
    fadd z0.s, z0.s, z24.s
    fmad z20.s, p1/m, z31.s, z20.s
    KAI_ASM_INST(0xe540e578)  // st1w { z24.s }, p1, [x11]
    KAI_ASM_INST(0xe541e579)  // st1w { z25.s }, p1, [x11, #1, mul vl]
    fmad z27.s, p1/m, z10.s, z28.s
    fadd z0.s, z0.s, z25.s
    mov z20.s, p2/m, #0
    fmad z21.s, p1/m, z27.s, z21.s
    fcmgt p2.s, p1/z, z26.s, z23.s
    fadd z0.s, z0.s, z20.s
    mov z21.s, p2/m, #0
    fadd z0.s, z0.s, z21.s
    KAI_ASM_INST(0xe542e574)  // st1w { z20.s }, p1, [x11, #2, mul vl]
    KAI_ASM_INST(0xe543e575)  // st1w { z21.s }, p1, [x11, #3, mul vl]
    incb x11, all, mul #4
    b.ls label_exp_x4

    // Handle the remaining full vectors.
KAI_ASM_LABEL(label_exp_remainder)
    mov x11, x10
    incw x11
    cmp x11, x2
    b.hi label_exp_tail

KAI_ASM_LABEL(label_exp_vector)
    KAI_ASM_INST(0xa54a4415)  // ld1w { z21.s }, p1/z, [x0, x10, lsl #2]
    fsub z21.s, z21.s, z1.s
    KAI_ASM_INST(0x0420bc76)  // movprfx z22, z3
    fmla z22.s, p1/m, z21.s, z2.s
    fcmgt p2.s, p1/z, z26.s, z21.s
    fsub z23.s, z22.s, z3.s
    lsl z22.s, z22.s, #23
    fmla z21.s, p1/m, z23.s, z5.s
    fmad z23.s, p1/m, z6.s, z21.s
    fmul z24.s, z23.s, z23.s
    KAI_ASM_INST(0x0420be39)  // movprfx z25, z17
    fmla z25.s, p1/m, z16.s, z23.s
    fmul z21.s, z23.s, z7.s
    fmad z23.s, p1/m, z18.s, z19.s
    fmla z25.s, p1/m, z23.s, z24.s
    fmla z21.s, p1/m, z25.s, z24.s
    fmad z22.s, p1/m, z21.s, z22.s
    mov z22.s, p2/m, #0
    KAI_ASM_INST(0xe54a4436)  // st1w { z22.s }, p1, [x1, x10, lsl #2]
    incw x10
    fadd z0.s, z0.s, z22.s
    cmp x10, x15
    b.ls label_exp_vector

    // Only active tail lanes are summed and stored.
KAI_ASM_LABEL(label_exp_tail)
    cbz x8, label_sum_reduce
    KAI_ASM_INST(0xa54a4015)  // ld1w { z21.s }, p0/z, [x0, x10, lsl #2]
    fsub z21.s, z21.s, z1.s
    KAI_ASM_INST(0x0420bc76)  // movprfx z22, z3
    fmla z22.s, p1/m, z21.s, z2.s
    fcmgt p2.s, p1/z, z26.s, z21.s
    fsub z23.s, z22.s, z3.s
    lsl z22.s, z22.s, #23
    fmla z21.s, p1/m, z23.s, z5.s
    fmad z23.s, p1/m, z6.s, z21.s
    fmul z24.s, z23.s, z23.s
    KAI_ASM_INST(0x0420be39)  // movprfx z25, z17
    fmla z25.s, p1/m, z16.s, z23.s
    fmul z21.s, z23.s, z7.s
    fmad z23.s, p1/m, z18.s, z19.s
    fmla z25.s, p1/m, z23.s, z24.s
    fmla z21.s, p1/m, z25.s, z24.s
    fmad z22.s, p1/m, z21.s, z22.s
    mov z22.s, p2/m, #0
    fadd z0.s, p0/m, z0.s, z22.s
    KAI_ASM_INST(0xe54a4036)  // st1w { z22.s }, p0, [x1, x10, lsl #2]

    // Reduce the sum and broadcast its reciprocal.
KAI_ASM_LABEL(label_sum_reduce)
    fmov s1, #1.00000000
    cmp x9, x2
    faddv s0, p1, z0.s
    mov x9, xzr
    fdiv s0, s1, s0
    mov z0.s, s0
    b.hi label_normalize_remainder
    mov x10, x1

    // Normalize four vectors per iteration.
KAI_ASM_LABEL(label_normalize_x4)
    KAI_ASM_INST(0xa540a544)  // ld1w { z4.s }, p1/z, [x10]
    KAI_ASM_INST(0xa541a545)  // ld1w { z5.s }, p1/z, [x10, #1, mul vl]
    KAI_ASM_INST(0xa542a546)  // ld1w { z6.s }, p1/z, [x10, #2, mul vl]
    KAI_ASM_INST(0xa543a547)  // ld1w { z7.s }, p1/z, [x10, #3, mul vl]
    incb x9
    fmul z4.s, z0.s, z4.s
    fmul z5.s, z0.s, z5.s
    fmul z6.s, z0.s, z6.s
    fmul z7.s, z0.s, z7.s
    cmp x9, x14
    KAI_ASM_INST(0xe540e544)  // st1w { z4.s }, p1, [x10]
    KAI_ASM_INST(0xe541e545)  // st1w { z5.s }, p1, [x10, #1, mul vl]
    KAI_ASM_INST(0xe542e546)  // st1w { z6.s }, p1, [x10, #2, mul vl]
    KAI_ASM_INST(0xe543e547)  // st1w { z7.s }, p1, [x10, #3, mul vl]
    incb x10, all, mul #4
    b.ls label_normalize_x4

    // Normalize the remaining full vectors and predicated tail.
KAI_ASM_LABEL(label_normalize_remainder)
    mov x10, x9
    incw x10
    cmp x10, x2
    b.hi label_normalize_tail

KAI_ASM_LABEL(label_normalize_vector)
    KAI_ASM_INST(0xa5494421)  // ld1w { z1.s }, p1/z, [x1, x9, lsl #2]
    fmul z1.s, z0.s, z1.s
    KAI_ASM_INST(0xe5494421)  // st1w { z1.s }, p1, [x1, x9, lsl #2]
    incw x9
    cmp x9, x15
    b.ls label_normalize_vector

KAI_ASM_LABEL(label_normalize_tail)
    cbz x8, label_exit
    KAI_ASM_INST(0xa5494021)  // ld1w { z1.s }, p0/z, [x1, x9, lsl #2]
    fmul z0.s, z0.s, z1.s
    KAI_ASM_INST(0xe5494020)  // st1w { z0.s }, p0, [x1, x9, lsl #2]

KAI_ASM_LABEL(label_exit)
    KAI_ASM_INST(0xd503467f)  // smstop
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp d8, d9, [sp], #64
    ret
    KAI_ASM_FUNCTION_END(kai_kernel_softmax_f32_f32_1d_qmx)

    KAI_ASM_END
