//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <stddef.h>

#include "kai/kai_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/// This packing micro-kernel produces a layout tuned for the QMX matmul micro-kernels,
/// which extract the two 4-bit values of a packed byte with only two instructions
/// (`lsl #4` and `and #0xf0`) instead of the six previously required
/// (`and`/`lsr` + `zip1`/`zip2` + zero-point `sub`s). Three transformations make this
/// possible:
///
///   -# Signed nibble encoding: every stored nibble holds ((value + 8) & 0xF) instead of
///      the raw unsigned [0, 15] value, so a left shift by 4 yields 16 x the signed value
///      directly, with no zero-point subtraction at run time.
///   -# Nibble shuffle: the nibble region of each block is re-ordered in `nr`-byte chunks
///      so that the byte order obtained from `lsl #4` / `and #0xf0` alone matches what
///      the `zip1`/`zip2` pair used to produce. For a chunk `c` of `nr` bytes:
///        out[2 * j]     = { lo: c[j].lo, hi: c[j + nr / 2].lo }
///        out[2 * j + 1] = { lo: c[j].hi, hi: c[j + nr / 2].hi }
///   -# Scales pre-multiplied by 1/16: each stored fp32 block scale is the source scale
///      times 1/16 (exact in fp32), absorbing the 16x factor introduced by the shift-based
///      nibble extraction.
///
/// @note   Because of the above, the packed nibble bytes are NOT the plain unsigned
///         s1s0 nibbles of the source matrix, and the stored scales are NOT the source
///         scales. This packed data must only be consumed by the matching QMX matmul
///         micro-kernels; micro-kernels expecting the unsigned encoding, the unshuffled
///         byte order, or the unscaled block scales will produce wrong results.
///         `nr` must not exceed the largest supported SME vector length in bytes
///         (KAI_SME_VEC_LENGTH_MAX_BYTES), which is the bound used by the shuffle.

#ifndef kai_rhs_pack_nxk_qai4c32p_params
#define kai_rhs_pack_nxk_qai4c32p_params kai_rhs_pack_qs4cxs1s0_param
#endif

/// Gets the offset in bytes for the RHS matrix (not packed), which holds
/// the int4 values in a N x K matrix, where N is number of rows and K is the number of columns.
/// Two int4 K values are stored in one byte. These values are stored in blocks
///
/// @param[in] n_idx      Row index in the RHS matrix (not packed).
/// @param[in] rhs_stride The number of bytes in in each row of the RHS matrix (not packed)
///
/// @return the offset in bytes to the RHS matrix (not packed)
size_t kai_get_rhs_offset_rhs_pack_nxk_qai4c32ps1s0nrx4_qau4c32s0s1_f32_f32_f32_qmx_neon(
    size_t n_idx,        //
    size_t rhs_stride);  //

/// Gets the offset in bytes for the packed RHS matrix.
///
/// @param[in] n_idx    Row index in the RHS matrix (not packed).
/// @param[in] k        The common dimension between the LHS and RHS matrix (K)
/// @param[in] nr       The number of columns written by the matmul micro-kernel
/// @param[in] kr       The number of columns loaded in the single inner most loop of the matmul micro-kernel.
/// @param[in] bl       The block length, which defines the number of K values stored in a single block. It must be a
/// multiple of 32.
///
/// @return the offset in bytes to the packed RHS matrix
size_t kai_get_rhs_packed_offset_rhs_pack_nxk_qai4c32ps1s0nrx4_qau4c32s0s1_f32_f32_f32_qmx_neon(
    size_t n_idx,  //
    size_t k,      //
    size_t nr,     //
    size_t kr,     //
    size_t bl      //
);

/// Gets the size in bytes for the quantized and packed RHS matrix.
///
/// @param[in] n  The number of rows in the RHS matrix (not packed)
/// @param[in] k  The number of columns in the RHS matrix (not packed).
/// @param[in] nr The number of columns written by the matmul micro-kernel
/// @param[in] kr The number of columns loaded in the single inner most loop of the matmul micro-kernel.
/// @param[in] bl The block length, which defines the number of K values stored in a single block. It must be a multiple
/// of 32.
///
/// @return the packed RHS matrix size in bytes
size_t kai_get_rhs_packed_size_rhs_pack_nxk_qai4c32ps1s0nrx4_qau4c32s0s1_f32_f32_f32_qmx_neon(
    size_t n,   //
    size_t k,   //
    size_t nr,  //
    size_t kr,  //
    size_t bl   //
);

/// Run the micro-kernel to pack the RHS matrix.
///
/// @note   The int4 values are stored in a N x K matrix, where N is number of rows and K is the number of columns.
///         Two int4 values are stored in one byte.
///         nrx4 => this function can take in generic nr values but the input is expected to have a block depth of 4
///         Block depth is calculated as kr / sr. The values of these parameters are defined in the matmul ukernel.
///
/// @note   The packed nibbles use the signed encoding ((value + 8) & 0xF), the nibble region of
///         each block is shuffled in `nr`-byte chunks, and each stored block scale is the source
///         scale times 1/16. See the description at the top of this header for the details and
///         for the matching matmul micro-kernel requirement.
///
/// @param[in]  num_groups  The number of groups. It must be 1.
/// @param[in]  n           The number of columns of the output matrix (N).
/// @param[in]  k           The common dimension between the LHS and RHS matrix (K).
/// @param[in]  nr          The number of N rows to interleave on the same output row.
///                         It must not exceed KAI_SME_VEC_LENGTH_MAX_BYTES.
/// @param[in]  kr          The number of K values loaded in the single inner most loop of the matmul micro-kernel.
/// @param[in]  sr          The number of kr splits. It can be 1 (no splits) up to kr.
///                         However, kr must be multiple of sr.
/// @param[in]  bl          The block length, which defines the number of
///                         K values stored in a single block. It must be a multiple of 32.
/// @param[in]  rhs         The RHS matrix containing the 4-bit values.
///                         Size in bytes is expected to be greater than or equal to n * k * (sizeof(uint8_t) / 2).
/// @param[in]  zero        The zero point.
/// @param[in]  bias        The biases.
/// @param[in]  scale       The scale for each output channel.
/// @param[out] rhs_packed  The packed RHS matrix.
/// @param[in]  extra_bytes Extra bytes to append to the end of each row of the packed RHS matrix.
/// @param[in]  params      Parameters for the micro-kernel.
void kai_run_rhs_pack_nxk_qai4c32ps1s0nrx4_qau4c32s0s1_f32_f32_f32_qmx_neon(
    size_t num_groups,   //
    size_t n,            //
    size_t k,            //
    size_t nr,           //
    size_t kr,           //
    size_t sr,           //
    size_t bl,           //
    const uint8_t* rhs,  //
    const void* zero,    //
    const void* bias,    //
    const void* scale,   //
    void* rhs_packed,    //
    size_t extra_bytes,  //
    const struct kai_rhs_pack_nxk_qai4c32p_params* params);
#ifdef __cplusplus
}
#endif
