/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2022 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
*/

// Definition of layer AffineTransformSparseInput of NNUE evaluation function

#ifndef NNUE_LAYERS_AFFINE_TRANSFORM_SPARSE_INPUT_H_INCLUDED
#define NNUE_LAYERS_AFFINE_TRANSFORM_SPARSE_INPUT_H_INCLUDED

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include "../nnue_common.h"

namespace Stockfish::Eval::NNUE::Layers {

  namespace DetailSparse {

    struct alignas(CacheLineSize) NnzTable {
      std::uint8_t idx[256][8];

      constexpr NnzTable() : idx{} {
        for (int m = 0; m < 256; ++m) {
          int k = 0;
          for (int b = 0; b < 8; ++b) {
            if (m & (1 << b))
              idx[m][k++] = static_cast<std::uint8_t>(b);
          }
        }
      }
    };

    inline constexpr NnzTable kNnzTable{};

    // Within each 32-byte AVX2 block, _mm256_packs_epi16 / _mm256_packus_epi16 places
    // 64-bit qwords in order [0, 2, 1, 3]. Pre-permuting L1 input weights at load time
    // eliminates all 32 runtime _mm256_permute4x64_epi64 instructions per evaluation.
    constexpr IndexType permute_avx2_pack_idx(IndexType j) {
      const IndexType block32 = j & ~IndexType(31);
      const IndexType qword   = (j >> 3) & 3;
      const IndexType rem8    = j & 7;
      const IndexType mappedQ = (qword == 1) ? 2 : (qword == 2) ? 1 : qword;
      return block32 | (mappedQ << 3) | rem8;
    }

  }  // namespace DetailSparse

  // Affine transformation layer optimized for sparse uint8 inputs in [0, 127]
  template <typename PreviousLayer, IndexType OutDims, bool PrePermuteAvx2 = true>
  class AffineTransformSparseInput {
   public:
    using InputType = typename PreviousLayer::OutputType;
    using OutputType = std::int32_t;
    static_assert(std::is_same<InputType, std::uint8_t>::value, "");

    static constexpr IndexType InputDimensions = PreviousLayer::OutputDimensions;
    static constexpr IndexType OutputDimensions = OutDims;
    static constexpr IndexType PaddedInputDimensions =
        ceil_to_multiple<IndexType>(InputDimensions, MaxSimdWidth);
    static constexpr IndexType ChunkSize = 4;
    static_assert(PaddedInputDimensions % ChunkSize == 0, "");
    static constexpr IndexType NumInputChunks = PaddedInputDimensions / ChunkSize;

#if defined(USE_AVX512)
    static constexpr IndexType OutputSimdWidth = SimdWidth / 2;
#elif defined(USE_SSSE3)
    static constexpr IndexType OutputSimdWidth = SimdWidth / 4;
#endif

    static constexpr std::size_t SelfBufferSize =
        ceil_to_multiple(OutputDimensions * sizeof(OutputType), CacheLineSize);
    static constexpr std::size_t BufferSize =
        PreviousLayer::BufferSize + SelfBufferSize;

    // Identical hash formula to AffineTransform so network structure hash stays standard
    static constexpr std::uint32_t get_hash_value() {
      std::uint32_t hashValue = 0xCC03DAE4u;
      hashValue += OutputDimensions;
      hashValue ^= PreviousLayer::get_hash_value() >> 1;
      hashValue ^= PreviousLayer::get_hash_value() << 31;
      return hashValue;
    }

    static constexpr std::size_t map_weight_index(std::size_t i) {
#if defined(USE_AVX2) && !defined(USE_AVX512)
      const IndexType outIdx = static_cast<IndexType>(i / PaddedInputDimensions);
      const IndexType logicalIn = static_cast<IndexType>(i % PaddedInputDimensions);
      const IndexType physIn = PrePermuteAvx2 ? DetailSparse::permute_avx2_pack_idx(logicalIn) : logicalIn;
      return static_cast<std::size_t>((physIn / 4) * OutputDimensions * 4 + outIdx * 4 + (physIn % 4));
#elif defined(USE_SSSE3)
      return (i / 4) % (PaddedInputDimensions / 4) * OutputDimensions * 4 +
             i / PaddedInputDimensions * 4 +
             i % 4;
#else
      return i;
#endif
    }

    bool read_parameters(std::istream& stream) {
      if (!previousLayer.read_parameters(stream)) return false;
      for (std::size_t i = 0; i < OutputDimensions; ++i)
        biases[i] = read_little_endian<BiasType>(stream);
      for (std::size_t i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
        weights[map_weight_index(i)] = read_little_endian<WeightType>(stream);
      return !stream.fail();
    }

    bool write_parameters(std::ostream& stream) const {
      if (!previousLayer.write_parameters(stream)) return false;
      for (std::size_t i = 0; i < OutputDimensions; ++i)
        write_little_endian<BiasType>(stream, biases[i]);
      std::unique_ptr<WeightType[]> unscrambledWeights =
          std::make_unique<WeightType[]>(OutputDimensions * PaddedInputDimensions);
      for (std::size_t i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
        unscrambledWeights[i] = weights[map_weight_index(i)];
      for (std::size_t i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
        write_little_endian<WeightType>(stream, unscrambledWeights[i]);
      return !stream.fail();
    }

    const OutputType* propagate(
        const TransformedFeatureType* transformedFeatures, char* buffer) const {
      const auto input = previousLayer.propagate(
          transformedFeatures, buffer + SelfBufferSize);
      auto* output = reinterpret_cast<OutputType*>(buffer);

#if defined(USE_AVX2) && !defined(USE_AVX512)
      static_assert(InputDimensions % 64 == 0, "");
      static_assert(OutputDimensions % OutputSimdWidth == 0, "");
      constexpr IndexType NumOutRegs = OutputDimensions / OutputSimdWidth;

      // 1. 2x-unrolled scan for non-zero 4-byte chunks (bytes are in [0, 127], so non-zero int32 > 0)
      alignas(CacheLineSize) std::uint16_t nnz[NumInputChunks + 16];
      std::size_t nnzCount = 0;

      const auto* inputVec = reinterpret_cast<const __m256i*>(input);
      const __m256i Zero256 = _mm256_setzero_si256();
      const __m128i Inc8    = _mm_set1_epi16(8);
      const __m128i Inc16   = _mm_set1_epi16(16);
      __m128i base0         = _mm_setzero_si128();

      for (IndexType i = 0; i < NumInputChunks / 8; i += 2) {
        const __m256i v0 = _mm256_load_si256(&inputVec[i + 0]);
        const __m256i v1 = _mm256_load_si256(&inputVec[i + 1]);
        const unsigned int m0 = static_cast<unsigned int>(
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v0, Zero256))));
        const unsigned int m1 = static_cast<unsigned int>(
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v1, Zero256))));
        if (m0) {
          const __m128i off0 = _mm_cvtepu8_epi16(
              _mm_loadl_epi64(reinterpret_cast<const __m128i*>(DetailSparse::kNnzTable.idx[m0])));
          _mm_storeu_si128(reinterpret_cast<__m128i*>(&nnz[nnzCount]), _mm_add_epi16(base0, off0));
          nnzCount += static_cast<std::size_t>(__builtin_popcount(m0));
        }
        if (m1) {
          const __m128i base1 = _mm_add_epi16(base0, Inc8);
          const __m128i off1 = _mm_cvtepu8_epi16(
              _mm_loadl_epi64(reinterpret_cast<const __m128i*>(DetailSparse::kNnzTable.idx[m1])));
          _mm_storeu_si128(reinterpret_cast<__m128i*>(&nnz[nnzCount]), _mm_add_epi16(base1, off1));
          nnzCount += static_cast<std::size_t>(__builtin_popcount(m1));
        }
        base0 = _mm_add_epi16(base0, Inc16);
      }

      // 2. Dual-bank 4x-unrolled accumulation to hide 5-cycle VNNI / madd latency completely
      const auto* input32 = reinterpret_cast<const std::int32_t*>(input);
      auto* outVec = reinterpret_cast<__m256i*>(output);
      const auto* biasVec = reinterpret_cast<const __m256i*>(biases);

      __m256i acc0[NumOutRegs];
      __m256i acc1[NumOutRegs];
      for (IndexType j = 0; j < NumOutRegs; ++j) {
        acc0[j] = _mm256_load_si256(&biasVec[j]);
        acc1[j] = _mm256_setzero_si256();
      }

      [[maybe_unused]] const __m256i Ones256 = _mm256_set1_epi16(1);

      auto add_dpbusd = [&](__m256i& dst, __m256i a, __m256i b) {
#if defined(USE_AVXVNNI)
        dst = _mm256_dpbusd_avx_epi32(dst, a, b);
#elif defined(USE_VNNI)
        dst = _mm256_dpbusd_epi32(dst, a, b);
#else
        // 2 * 127 * 127 = 32,258 <= 32,767: guaranteed zero int16 saturation
        __m256i p = _mm256_maddubs_epi16(a, b);
        p = _mm256_madd_epi16(p, Ones256);
        dst = _mm256_add_epi32(dst, p);
#endif
      };

      std::size_t k = 0;
      for (; k + 3 < nnzCount; k += 4) {
        const std::uint16_t c0 = nnz[k + 0];
        const std::uint16_t c1 = nnz[k + 1];
        const std::uint16_t c2 = nnz[k + 2];
        const std::uint16_t c3 = nnz[k + 3];

        const __m256i in0 = _mm256_set1_epi32(input32[c0]);
        const __m256i in1 = _mm256_set1_epi32(input32[c1]);
        const __m256i in2 = _mm256_set1_epi32(input32[c2]);
        const __m256i in3 = _mm256_set1_epi32(input32[c3]);

        const auto* col0 = reinterpret_cast<const __m256i*>(&weights[c0 * OutputDimensions * 4]);
        const auto* col1 = reinterpret_cast<const __m256i*>(&weights[c1 * OutputDimensions * 4]);
        const auto* col2 = reinterpret_cast<const __m256i*>(&weights[c2 * OutputDimensions * 4]);
        const auto* col3 = reinterpret_cast<const __m256i*>(&weights[c3 * OutputDimensions * 4]);

        for (IndexType j = 0; j < NumOutRegs; ++j)
          add_dpbusd(acc0[j], in0, _mm256_load_si256(&col0[j]));
        for (IndexType j = 0; j < NumOutRegs; ++j)
          add_dpbusd(acc1[j], in1, _mm256_load_si256(&col1[j]));
        for (IndexType j = 0; j < NumOutRegs; ++j)
          add_dpbusd(acc0[j], in2, _mm256_load_si256(&col2[j]));
        for (IndexType j = 0; j < NumOutRegs; ++j)
          add_dpbusd(acc1[j], in3, _mm256_load_si256(&col3[j]));
      }
      for (; k < nnzCount; ++k) {
        const std::uint16_t c0 = nnz[k];
        const __m256i in0 = _mm256_set1_epi32(input32[c0]);
        const auto* col0 = reinterpret_cast<const __m256i*>(&weights[c0 * OutputDimensions * 4]);
        for (IndexType j = 0; j < NumOutRegs; ++j)
          add_dpbusd(acc0[j], in0, _mm256_load_si256(&col0[j]));
      }

      for (IndexType j = 0; j < NumOutRegs; ++j)
        _mm256_store_si256(&outVec[j], _mm256_add_epi32(acc0[j], acc1[j]));

      return output;

#elif defined(USE_SSSE3)
      static_assert(OutputDimensions % 4 == 0, "");
      constexpr IndexType NumOutVecs128 = OutputDimensions / 4;
      const auto* input32 = reinterpret_cast<const std::int32_t*>(input);
      auto* outVec = reinterpret_cast<__m128i*>(output);
      const auto* biasVec = reinterpret_cast<const __m128i*>(biases);
      const __m128i Ones128 = _mm_set1_epi16(1);

      __m128i acc[NumOutVecs128];
      for (IndexType j = 0; j < NumOutVecs128; ++j)
        acc[j] = _mm_load_si128(&biasVec[j]);

      for (IndexType c = 0; c < InputDimensions / 4; ++c) {
        const std::int32_t v = input32[c];
        if (!v) continue;
        const __m128i in0 = _mm_set1_epi32(v);
        const auto* col0 = reinterpret_cast<const __m128i*>(&weights[c * OutputDimensions * 4]);
        for (IndexType j = 0; j < NumOutVecs128; ++j) {
          __m128i p = _mm_maddubs_epi16(in0, _mm_load_si128(&col0[j]));
          p = _mm_madd_epi16(p, Ones128);
          acc[j] = _mm_add_epi32(acc[j], p);
        }
      }

      for (IndexType j = 0; j < NumOutVecs128; ++j)
        _mm_store_si128(&outVec[j], acc[j]);

      return output;

#else
      for (IndexType i = 0; i < OutputDimensions; ++i)
        output[i] = biases[i];

      for (IndexType j = 0; j < InputDimensions; ++j) {
        const InputType inVal = input[j];
        if (!inVal) continue;
        for (IndexType i = 0; i < OutputDimensions; ++i)
          output[i] += weights[i * PaddedInputDimensions + j] * inVal;
      }
      return output;
#endif
    }

   private:
    using BiasType = OutputType;
    using WeightType = std::int8_t;

    PreviousLayer previousLayer;

    alignas(CacheLineSize) BiasType biases[OutputDimensions];
    alignas(CacheLineSize) WeightType weights[OutputDimensions * PaddedInputDimensions];
  };

}  // namespace Stockfish::Eval::NNUE::Layers

#endif // NNUE_LAYERS_AFFINE_TRANSFORM_SPARSE_INPUT_H_INCLUDED
