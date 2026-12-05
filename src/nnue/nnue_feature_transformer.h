/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2022 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

// A class that converts the input features of the NNUE evaluation function

#ifndef NNUE_FEATURE_TRANSFORMER_H_INCLUDED
#define NNUE_FEATURE_TRANSFORMER_H_INCLUDED

#include "nnue_common.h"
#include "nnue_architecture.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring> // std::memset()
#include <memory>
#include "../thread.h"

namespace Stockfish::Eval::NNUE {

  using BiasType       = std::int16_t;
  using WeightType     = std::int16_t;
  using PSQTWeightType = std::int32_t;

  // If vector instructions are enabled, we update and refresh the
  // accumulator tile by tile such that each tile fits in the CPU's
  // vector registers.
  #define VECTOR

  static_assert(PSQTBuckets % 8 == 0,
    "Per feature PSQT values cannot be processed at granularity lower than 8 at a time.");

  #ifdef USE_AVX512
  typedef __m512i vec_t;
  typedef __m256i psqt_vec_t;
  #define vec_load(a) _mm512_load_si512(a)
  #define vec_store(a,b) _mm512_store_si512(a,b)
  #define vec_add_16(a,b) _mm512_add_epi16(a,b)
  #define vec_sub_16(a,b) _mm512_sub_epi16(a,b)
  #define vec_load_psqt(a) _mm256_load_si256(a)
  #define vec_store_psqt(a,b) _mm256_store_si256(a,b)
  #define vec_add_psqt_32(a,b) _mm256_add_epi32(a,b)
  #define vec_sub_psqt_32(a,b) _mm256_sub_epi32(a,b)
  #define vec_zero_psqt() _mm256_setzero_si256()
  #define NumRegistersSIMD 32

  #elif USE_AVX2
  typedef __m256i vec_t;
  typedef __m256i psqt_vec_t;
  #define vec_load(a) _mm256_load_si256(a)
  #define vec_store(a,b) _mm256_store_si256(a,b)
  #define vec_add_16(a,b) _mm256_add_epi16(a,b)
  #define vec_sub_16(a,b) _mm256_sub_epi16(a,b)
  #define vec_load_psqt(a) _mm256_load_si256(a)
  #define vec_store_psqt(a,b) _mm256_store_si256(a,b)
  #define vec_add_psqt_32(a,b) _mm256_add_epi32(a,b)
  #define vec_sub_psqt_32(a,b) _mm256_sub_epi32(a,b)
  #define vec_zero_psqt() _mm256_setzero_si256()
  #define NumRegistersSIMD 16

  #elif USE_SSE2
  typedef __m128i vec_t;
  typedef __m128i psqt_vec_t;
  #define vec_load(a) (*(a))
  #define vec_store(a,b) *(a)=(b)
  #define vec_add_16(a,b) _mm_add_epi16(a,b)
  #define vec_sub_16(a,b) _mm_sub_epi16(a,b)
  #define vec_load_psqt(a) (*(a))
  #define vec_store_psqt(a,b) *(a)=(b)
  #define vec_add_psqt_32(a,b) _mm_add_epi32(a,b)
  #define vec_sub_psqt_32(a,b) _mm_sub_epi32(a,b)
  #define vec_zero_psqt() _mm_setzero_si128()
  #define NumRegistersSIMD (Is64Bit ? 16 : 8)

  #elif USE_MMX
  typedef __m64 vec_t;
  typedef __m64 psqt_vec_t;
  #define vec_load(a) (*(a))
  #define vec_store(a,b) *(a)=(b)
  #define vec_add_16(a,b) _mm_add_pi16(a,b)
  #define vec_sub_16(a,b) _mm_sub_pi16(a,b)
  #define vec_load_psqt(a) (*(a))
  #define vec_store_psqt(a,b) *(a)=(b)
  #define vec_add_psqt_32(a,b) _mm_add_pi32(a,b)
  #define vec_sub_psqt_32(a,b) _mm_sub_pi32(a,b)
  #define vec_zero_psqt() _mm_setzero_si64()
  #define NumRegistersSIMD 8

  #elif USE_NEON
  typedef int16x8_t vec_t;
  typedef int32x4_t psqt_vec_t;
  #define vec_load(a) (*(a))
  #define vec_store(a,b) *(a)=(b)
  #define vec_add_16(a,b) vaddq_s16(a,b)
  #define vec_sub_16(a,b) vsubq_s16(a,b)
  #define vec_load_psqt(a) (*(a))
  #define vec_store_psqt(a,b) *(a)=(b)
  #define vec_add_psqt_32(a,b) vaddq_s32(a,b)
  #define vec_sub_psqt_32(a,b) vsubq_s32(a,b)
  #define vec_zero_psqt() psqt_vec_t{0}
  #define NumRegistersSIMD 16

  #else
  #undef VECTOR

  #endif


  #ifdef VECTOR

      // Compute optimal SIMD register count for feature transformer accumulation.

      // We use __m* types as template arguments, which causes GCC to emit warnings
      // about losing some attribute information. This is irrelevant to us as we
      // only take their size, so the following pragma are harmless.
      #pragma GCC diagnostic push
      #pragma GCC diagnostic ignored "-Wignored-attributes"

      template <typename SIMDRegisterType,
                typename LaneType,
                int      NumLanes,
                int      MaxRegisters>
      static constexpr int BestRegisterCount()
      {
          #define RegisterSize  sizeof(SIMDRegisterType)
          #define LaneSize      sizeof(LaneType)

          static_assert(RegisterSize >= LaneSize);
          static_assert(MaxRegisters <= NumRegistersSIMD);
          static_assert(MaxRegisters > 0);
          static_assert(NumRegistersSIMD > 0);
          static_assert(RegisterSize % LaneSize == 0);
          static_assert((NumLanes * LaneSize) % RegisterSize == 0);

          const int ideal = (NumLanes * LaneSize) / RegisterSize;
          if (ideal <= MaxRegisters)
            return ideal;

          // Look for the largest divisor of the ideal register count that is smaller than MaxRegisters
          for (int divisor = MaxRegisters; divisor > 1; --divisor)
            if (ideal % divisor == 0)
              return divisor;

          return 1;
      }

      static constexpr int NumRegs     = BestRegisterCount<vec_t, WeightType, TransformedFeatureDimensions, NumRegistersSIMD>();
      static constexpr int NumPsqtRegs = BestRegisterCount<psqt_vec_t, PSQTWeightType, PSQTBuckets, NumRegistersSIMD>();

      #pragma GCC diagnostic pop

  #endif



  // Input feature converter
  class FeatureTransformer {

   private:
    // Number of output dimensions for one side
    static constexpr IndexType HalfDimensions = TransformedFeatureDimensions;

    #ifdef VECTOR
    static constexpr IndexType TileHeight = NumRegs * sizeof(vec_t) / 2;
    static constexpr IndexType PsqtTileHeight = NumPsqtRegs * sizeof(psqt_vec_t) / 4;
    static_assert(HalfDimensions % TileHeight == 0, "TileHeight must divide HalfDimensions");
    static_assert(PSQTBuckets % PsqtTileHeight == 0, "PsqtTileHeight must divide PSQTBuckets");
    #endif

   public:
    // Output type
    using OutputType = TransformedFeatureType;

    // Number of input/output dimensions
    static constexpr IndexType InputDimensions = FeatureSet::Dimensions;
    static constexpr IndexType OutputDimensions = HalfDimensions * 2;

    // Size of forward propagation buffer
    static constexpr std::size_t BufferSize =
        OutputDimensions * sizeof(OutputType);

    // Hash value embedded in the evaluation file (v20 SCReLU QA=255)
    static constexpr std::uint32_t get_hash_value() {
      return FeatureSet::HashValue ^ OutputDimensions ^ ScreluHashSalt;
    }

    // Legacy hash value (v19 CReLU QA=127)
    static constexpr std::uint32_t get_hash_value_v19() {
      return FeatureSet::HashValue ^ OutputDimensions;
    }

    // Read network parameters
    bool read_parameters(std::istream& stream) {

      const std::size_t dims = std::max<std::size_t>(1, FeatureSet::get_dimensions());
      weightsBuf.reset(reinterpret_cast<WeightType*>(aligned_large_pages_alloc(HalfDimensions * dims * sizeof(WeightType))));
      psqtWeightsBuf.reset(reinterpret_cast<PSQTWeightType*>(aligned_large_pages_alloc(PSQTBuckets * dims * sizeof(PSQTWeightType))));
      weights = weightsBuf.get();
      psqtWeights = psqtWeightsBuf.get();

      read_little_endian<BiasType      >(stream, biases     , HalfDimensions                  );
      read_little_endian<WeightType    >(stream, weights    , HalfDimensions * dims);
      read_little_endian<PSQTWeightType>(stream, psqtWeights, PSQTBuckets    * dims);

      if (!stream.fail())
        net_generation().fetch_add(1, std::memory_order_relaxed);

      return !stream.fail();
    }

    // Write network parameters
    bool write_parameters(std::ostream& stream) const {

      write_little_endian<BiasType      >(stream, biases     , HalfDimensions                  );
      write_little_endian<WeightType    >(stream, weights    , HalfDimensions * FeatureSet::get_dimensions());
      write_little_endian<PSQTWeightType>(stream, psqtWeights, PSQTBuckets    * FeatureSet::get_dimensions());

      return !stream.fail();
    }

    // Convert input features (IsScrelu=true: v20 QA=255 SCReLU; IsScrelu=false: v19 QA=127 CReLU)
    template <bool IsScrelu = true>
    std::int32_t transform(const Position& pos, OutputType* output, int bucket) const {
      update_accumulator(pos, WHITE);
      update_accumulator(pos, BLACK);

      const Color perspectives[2] = {pos.side_to_move(), ~pos.side_to_move()};
      const auto& accumulation = pos.state()->accumulator.accumulation;
      const auto& psqtAccumulation = pos.state()->accumulator.psqtAccumulation;

      const auto psqt = (
            psqtAccumulation[perspectives[0]][bucket]
          - psqtAccumulation[perspectives[1]][bucket]
        ) / 2;


  #if defined(USE_AVX512)

      constexpr IndexType NumChunks = HalfDimensions / (SimdWidth * 2);
      static_assert(HalfDimensions % (SimdWidth * 2) == 0);
      const __m512i Control = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
      const __m512i Zero = _mm512_setzero_si512();
      [[maybe_unused]] const __m512i One = _mm512_set1_epi16(InputQA);

      for (IndexType p = 0; p < 2; ++p)
      {
          const IndexType offset = HalfDimensions * p;
          auto out = reinterpret_cast<__m512i*>(&output[offset]);
          for (IndexType j = 0; j < NumChunks; ++j)
          {
              __m512i sum0 = _mm512_load_si512(&reinterpret_cast<const __m512i*>
                                              (accumulation[perspectives[p]])[j * 2 + 0]);
              __m512i sum1 = _mm512_load_si512(&reinterpret_cast<const __m512i*>
                                              (accumulation[perspectives[p]])[j * 2 + 1]);
              if constexpr (IsScrelu)
              {
                  sum0 = _mm512_min_epi16(_mm512_max_epi16(sum0, Zero), One);
                  sum1 = _mm512_min_epi16(_mm512_max_epi16(sum1, Zero), One);
                  sum0 = _mm512_srli_epi16(_mm512_mullo_epi16(sum0, sum0), 9);
                  sum1 = _mm512_srli_epi16(_mm512_mullo_epi16(sum1, sum1), 9);
                  _mm512_store_si512(&out[j], _mm512_permutexvar_epi64(Control,
                                     _mm512_packus_epi16(sum0, sum1)));
              }
              else
              {
                  _mm512_store_si512(&out[j], _mm512_permutexvar_epi64(Control,
                                     _mm512_max_epi8(_mm512_packs_epi16(sum0, sum1), Zero)));
              }
          }
      }
      return psqt;

  #elif defined(USE_AVX2)

      // Zero-permute AVX2 output: AffineTransformSparseInput<..., PrePermuteAvx2=true>
      // pre-permutes L1 weights at load time, saving 32 cross-lane permute4x64 instructions per eval!
      constexpr IndexType NumChunks = HalfDimensions / SimdWidth;
      const __m256i Zero = _mm256_setzero_si256();
      [[maybe_unused]] const __m256i One = _mm256_set1_epi16(InputQA);

      for (IndexType p = 0; p < 2; ++p)
      {
          const IndexType offset = HalfDimensions * p;
          auto out = reinterpret_cast<__m256i*>(&output[offset]);
          for (IndexType j = 0; j < NumChunks; ++j)
          {
              __m256i sum0 = _mm256_load_si256(&reinterpret_cast<const __m256i*>
                                              (accumulation[perspectives[p]])[j * 2 + 0]);
              __m256i sum1 = _mm256_load_si256(&reinterpret_cast<const __m256i*>
                                              (accumulation[perspectives[p]])[j * 2 + 1]);

              if constexpr (IsScrelu)
              {
                  sum0 = _mm256_min_epi16(_mm256_max_epi16(sum0, Zero), One);
                  sum1 = _mm256_min_epi16(_mm256_max_epi16(sum1, Zero), One);
                  sum0 = _mm256_srli_epi16(_mm256_mullo_epi16(sum0, sum0), 9);
                  sum1 = _mm256_srli_epi16(_mm256_mullo_epi16(sum1, sum1), 9);
                  _mm256_store_si256(&out[j], _mm256_packus_epi16(sum0, sum1));
              }
              else
              {
                  _mm256_store_si256(&out[j], _mm256_max_epi8(_mm256_packs_epi16(sum0, sum1), Zero));
              }
          }
      }
      return psqt;

  #elif defined(USE_SSE2)

      constexpr IndexType NumChunks = HalfDimensions / SimdWidth;
      const __m128i Zero = _mm_setzero_si128();
      [[maybe_unused]] const __m128i One = _mm_set1_epi16(InputQA);
      [[maybe_unused]] const __m128i k0x80s = _mm_set1_epi8(-128);

      for (IndexType p = 0; p < 2; ++p)
      {
          const IndexType offset = HalfDimensions * p;
          auto out = reinterpret_cast<__m128i*>(&output[offset]);
          for (IndexType j = 0; j < NumChunks; ++j)
          {
              __m128i sum0 = _mm_load_si128(&reinterpret_cast<const __m128i*>
                                           (accumulation[perspectives[p]])[j * 2 + 0]);
              __m128i sum1 = _mm_load_si128(&reinterpret_cast<const __m128i*>
                                           (accumulation[perspectives[p]])[j * 2 + 1]);

              if constexpr (IsScrelu)
              {
                  sum0 = _mm_min_epi16(_mm_max_epi16(sum0, Zero), One);
                  sum1 = _mm_min_epi16(_mm_max_epi16(sum1, Zero), One);
                  sum0 = _mm_srli_epi16(_mm_mullo_epi16(sum0, sum0), 9);
                  sum1 = _mm_srli_epi16(_mm_mullo_epi16(sum1, sum1), 9);
                  _mm_store_si128(&out[j], _mm_packus_epi16(sum0, sum1));
              }
              else
              {
                  const __m128i packedbytes = _mm_packs_epi16(sum0, sum1);
                  #ifdef USE_SSE41
                  _mm_store_si128(&out[j], _mm_max_epi8(packedbytes, Zero));
                  #else
                  _mm_store_si128(&out[j], _mm_subs_epi8(_mm_adds_epi8(packedbytes, k0x80s), k0x80s));
                  #endif
              }
          }
      }
      return psqt;

  #else

      for (IndexType p = 0; p < 2; ++p)
      {
          const IndexType offset = HalfDimensions * p;
          for (IndexType j = 0; j < HalfDimensions; ++j)
          {
              if constexpr (IsScrelu)
              {
                  const int clamped = std::max<int>(0, std::min<int>(InputQA, accumulation[perspectives[p]][j]));
                  output[offset + j] = static_cast<OutputType>((clamped * clamped) >> 9);
              }
              else
              {
                  const int sum = accumulation[perspectives[p]][j];
                  output[offset + j] = static_cast<OutputType>(std::max<int>(0, std::min<int>(127, sum)));
              }
          }
      }
      return psqt;

  #endif

   } // end of function transform()



   private:
    void update_accumulator(const Position& pos, const Color perspective) const {

      // The size must be enough to contain the largest possible update.
      // That might depend on the feature set and generally relies on the
      // feature set's update cost calculation to be correct and never
      // allow updates with more added/removed features than MaxActiveDimensions.
      using IndexList = ValueList<IndexType, FeatureSet::MaxActiveDimensions>;

  #ifdef VECTOR
      // Gcc-10.2 unnecessarily spills AVX2 registers if this array
      // is defined in the VECTOR code below, once in each branch
      vec_t acc[NumRegs];
      psqt_vec_t psqt[NumPsqtRegs];
  #endif

      // Look for a usable accumulator of an earlier position. We keep track
      // of the estimated gain in terms of features to be added/subtracted.
      StateInfo *st = pos.state(), *next = nullptr;
      int gain = FeatureSet::refresh_cost(pos);
      while (st->previous && !st->accumulator.computed[perspective])
      {
        // This governs when a full feature refresh is needed and how many
        // updates are better than just one full refresh.
        if (   FeatureSet::requires_refresh(st, perspective, pos)
            || (gain -= FeatureSet::update_cost(st) + 1) < 0)
          break;
        next = st;
        st = st->previous;
      }

      if (st->accumulator.computed[perspective])
      {
        if (next == nullptr)
          return;

        // Update incrementally in two steps. First, we update the "next"
        // accumulator. Then, we update the current accumulator (pos.state()).

        // Gather all features to be updated.
        const Square ksq = pos.nnue_king_square(perspective);
        IndexList removed[2], added[2];
        FeatureSet::append_changed_indices(
          ksq, next, perspective, removed[0], added[0], pos);
        for (StateInfo *st2 = pos.state(); st2 != next; st2 = st2->previous)
          FeatureSet::append_changed_indices(
            ksq, st2, perspective, removed[1], added[1], pos);

        // Mark the accumulators as computed.
        next->accumulator.computed[perspective] = true;
        pos.state()->accumulator.computed[perspective] = true;

  #ifdef VECTOR
        if (next == pos.state())
        {
          constexpr IndexType NumVecs = HalfDimensions * sizeof(BiasType) / sizeof(vec_t);
          constexpr IndexType NumPsqtVecs = PSQTBuckets * sizeof(PSQTWeightType) / sizeof(psqt_vec_t);
          const auto* srcAcc  = reinterpret_cast<const vec_t*>(st->accumulator.accumulation[perspective]);
          auto*       dstAcc  = reinterpret_cast<vec_t*>(next->accumulator.accumulation[perspective]);
          const auto* srcPsqt = reinterpret_cast<const psqt_vec_t*>(st->accumulator.psqtAccumulation[perspective]);
          auto*       dstPsqt = reinterpret_cast<psqt_vec_t*>(next->accumulator.psqtAccumulation[perspective]);

          const std::size_t nRem = removed[0].size();
          const std::size_t nAdd = added[0].size();

          if (nRem == 0 && nAdd == 0)
          {
            std::memcpy(dstAcc, srcAcc, sizeof(st->accumulator.accumulation[perspective]));
            std::memcpy(dstPsqt, srcPsqt, sizeof(st->accumulator.psqtAccumulation[perspective]));
            return;
          }
          if (nRem == 1 && nAdd == 1)
          {
            const IndexType r0 = removed[0][0], a0 = added[0][0];
            const auto* wRem0 = reinterpret_cast<const vec_t*>(&weights[HalfDimensions * r0]);
            const auto* wAdd0 = reinterpret_cast<const vec_t*>(&weights[HalfDimensions * a0]);
            for (IndexType k = 0; k < NumVecs; ++k)
              vec_store(&dstAcc[k], vec_add_16(vec_sub_16(vec_load(&srcAcc[k]), wRem0[k]), wAdd0[k]));

            const auto* pRem0 = reinterpret_cast<const psqt_vec_t*>(&psqtWeights[PSQTBuckets * r0]);
            const auto* pAdd0 = reinterpret_cast<const psqt_vec_t*>(&psqtWeights[PSQTBuckets * a0]);
            for (IndexType k = 0; k < NumPsqtVecs; ++k)
              vec_store_psqt(&dstPsqt[k], vec_add_psqt_32(vec_sub_psqt_32(vec_load_psqt(&srcPsqt[k]), pRem0[k]), pAdd0[k]));
            return;
          }
          if (nRem == 2 && nAdd == 1)
          {
            const IndexType r0 = removed[0][0], r1 = removed[0][1], a0 = added[0][0];
            const auto* wRem0 = reinterpret_cast<const vec_t*>(&weights[HalfDimensions * r0]);
            const auto* wRem1 = reinterpret_cast<const vec_t*>(&weights[HalfDimensions * r1]);
            const auto* wAdd0 = reinterpret_cast<const vec_t*>(&weights[HalfDimensions * a0]);
            for (IndexType k = 0; k < NumVecs; ++k)
              vec_store(&dstAcc[k], vec_add_16(vec_sub_16(vec_sub_16(vec_load(&srcAcc[k]), wRem0[k]), wRem1[k]), wAdd0[k]));

            const auto* pRem0 = reinterpret_cast<const psqt_vec_t*>(&psqtWeights[PSQTBuckets * r0]);
            const auto* pRem1 = reinterpret_cast<const psqt_vec_t*>(&psqtWeights[PSQTBuckets * r1]);
            const auto* pAdd0 = reinterpret_cast<const psqt_vec_t*>(&psqtWeights[PSQTBuckets * a0]);
            for (IndexType k = 0; k < NumPsqtVecs; ++k)
              vec_store_psqt(&dstPsqt[k], vec_add_psqt_32(vec_sub_psqt_32(vec_sub_psqt_32(vec_load_psqt(&srcPsqt[k]), pRem0[k]), pRem1[k]), pAdd0[k]));
            return;
          }
        }
  #endif

        // Now update the accumulators listed in states_to_update[], where the last element is a sentinel.
        StateInfo *states_to_update[3] =
          { next, next == pos.state() ? nullptr : pos.state(), nullptr };
  #ifdef VECTOR
        for (IndexType j = 0; j < HalfDimensions / TileHeight; ++j)
        {
          // Load accumulator
          auto accTile = reinterpret_cast<vec_t*>(
            &st->accumulator.accumulation[perspective][j * TileHeight]);
          for (IndexType k = 0; k < NumRegs; ++k)
            acc[k] = vec_load(&accTile[k]);

          for (IndexType i = 0; states_to_update[i]; ++i)
          {
            // Difference calculation for the deactivated features
            for (const auto index : removed[i])
            {
              const IndexType offset = HalfDimensions * index + j * TileHeight;
              auto column = reinterpret_cast<const vec_t*>(&weights[offset]);
              for (IndexType k = 0; k < NumRegs; ++k)
                acc[k] = vec_sub_16(acc[k], column[k]);
            }

            // Difference calculation for the activated features
            for (const auto index : added[i])
            {
              const IndexType offset = HalfDimensions * index + j * TileHeight;
              auto column = reinterpret_cast<const vec_t*>(&weights[offset]);
              for (IndexType k = 0; k < NumRegs; ++k)
                acc[k] = vec_add_16(acc[k], column[k]);
            }

            // Store accumulator
            accTile = reinterpret_cast<vec_t*>(
              &states_to_update[i]->accumulator.accumulation[perspective][j * TileHeight]);
            for (IndexType k = 0; k < NumRegs; ++k)
              vec_store(&accTile[k], acc[k]);
          }
        }

        for (IndexType j = 0; j < PSQTBuckets / PsqtTileHeight; ++j)
        {
          // Load accumulator
          auto accTilePsqt = reinterpret_cast<psqt_vec_t*>(
            &st->accumulator.psqtAccumulation[perspective][j * PsqtTileHeight]);
          for (std::size_t k = 0; k < NumPsqtRegs; ++k)
            psqt[k] = vec_load_psqt(&accTilePsqt[k]);

          for (IndexType i = 0; states_to_update[i]; ++i)
          {
            // Difference calculation for the deactivated features
            for (const auto index : removed[i])
            {
              const IndexType offset = PSQTBuckets * index + j * PsqtTileHeight;
              auto columnPsqt = reinterpret_cast<const psqt_vec_t*>(&psqtWeights[offset]);
              for (std::size_t k = 0; k < NumPsqtRegs; ++k)
                psqt[k] = vec_sub_psqt_32(psqt[k], columnPsqt[k]);
            }

            // Difference calculation for the activated features
            for (const auto index : added[i])
            {
              const IndexType offset = PSQTBuckets * index + j * PsqtTileHeight;
              auto columnPsqt = reinterpret_cast<const psqt_vec_t*>(&psqtWeights[offset]);
              for (std::size_t k = 0; k < NumPsqtRegs; ++k)
                psqt[k] = vec_add_psqt_32(psqt[k], columnPsqt[k]);
            }

            // Store accumulator
            accTilePsqt = reinterpret_cast<psqt_vec_t*>(
              &states_to_update[i]->accumulator.psqtAccumulation[perspective][j * PsqtTileHeight]);
            for (std::size_t k = 0; k < NumPsqtRegs; ++k)
              vec_store_psqt(&accTilePsqt[k], psqt[k]);
          }
        }

  #else
        for (IndexType i = 0; states_to_update[i]; ++i)
        {
          std::memcpy(states_to_update[i]->accumulator.accumulation[perspective],
              st->accumulator.accumulation[perspective],
              HalfDimensions * sizeof(BiasType));

          for (std::size_t k = 0; k < PSQTBuckets; ++k)
            states_to_update[i]->accumulator.psqtAccumulation[perspective][k] = st->accumulator.psqtAccumulation[perspective][k];

          st = states_to_update[i];

          // Difference calculation for the deactivated features
          for (const auto index : removed[i])
          {
            const IndexType offset = HalfDimensions * index;

            for (IndexType j = 0; j < HalfDimensions; ++j)
              st->accumulator.accumulation[perspective][j] -= weights[offset + j];

            for (std::size_t k = 0; k < PSQTBuckets; ++k)
              st->accumulator.psqtAccumulation[perspective][k] -= psqtWeights[index * PSQTBuckets + k];
          }

          // Difference calculation for the activated features
          for (const auto index : added[i])
          {
            const IndexType offset = HalfDimensions * index;

            for (IndexType j = 0; j < HalfDimensions; ++j)
              st->accumulator.accumulation[perspective][j] += weights[offset + j];

            for (std::size_t k = 0; k < PSQTBuckets; ++k)
              st->accumulator.psqtAccumulation[perspective][k] += psqtWeights[index * PSQTBuckets + k];
          }
        }
  #endif
      }
      else
      {
        // Refresh the accumulator (Thread-embedded 9-square palace FinnyTable — ZERO thread_local)
        auto& accumulator = pos.state()->accumulator;
        accumulator.computed[perspective] = true;

        Thread* th = pos.this_thread();
        if (th && th->finnyTable && !pos.nnue_use_pockets() && !pos.flip_enclosed_pieces())
        {
          const Square finnyKsq = pos.nnue_king_square(perspective);
          const int slot = (finnyKsq == SQ_NONE) ? 0 : (((rank_of(finnyKsq) & 3) << 2) | (file_of(finnyKsq) & 3));
          FinnyEntry& entry = th->finnyTable->entries[perspective][slot];
          const std::uint64_t curGen = net_generation().load(std::memory_order_relaxed);
          const Bitboard currOccupied = pos.pieces(WHITE) | pos.pieces(BLACK);

          if (entry.netGen == curGen && entry.variant == pos.variant() && entry.ksq == finnyKsq)
          {
            IndexList removed, added;
            FeatureSet::append_diff_indices(pos, perspective, entry.occupied, entry.janggiBB, entry.board, removed, added);
            entry.occupied = currOccupied;

            if (!removed.size() && !added.size())
            {
              std::memcpy(accumulator.accumulation[perspective], entry.accumulation, sizeof(entry.accumulation));
              std::memcpy(accumulator.psqtAccumulation[perspective], entry.psqtAccumulation, sizeof(entry.psqtAccumulation));
            }
            else
            {
  #ifdef VECTOR
              for (IndexType j = 0; j < HalfDimensions / TileHeight; ++j)
              {
                auto entryTile = reinterpret_cast<vec_t*>(&entry.accumulation[j * TileHeight]);
                for (IndexType k = 0; k < NumRegs; ++k)
                  acc[k] = vec_load(&entryTile[k]);

                for (const auto index : removed)
                {
                  const IndexType offset = HalfDimensions * index + j * TileHeight;
                  auto column = reinterpret_cast<const vec_t*>(&weights[offset]);
                  for (IndexType k = 0; k < NumRegs; ++k)
                    acc[k] = vec_sub_16(acc[k], column[k]);
                }
                for (const auto index : added)
                {
                  const IndexType offset = HalfDimensions * index + j * TileHeight;
                  auto column = reinterpret_cast<const vec_t*>(&weights[offset]);
                  for (IndexType k = 0; k < NumRegs; ++k)
                    acc[k] = vec_add_16(acc[k], column[k]);
                }

                auto accTile = reinterpret_cast<vec_t*>(&accumulator.accumulation[perspective][j * TileHeight]);
                for (IndexType k = 0; k < NumRegs; ++k)
                {
                  vec_store(&entryTile[k], acc[k]);
                  vec_store(&accTile[k], acc[k]);
                }
              }

              for (IndexType j = 0; j < PSQTBuckets / PsqtTileHeight; ++j)
              {
                auto entryPsqt = reinterpret_cast<psqt_vec_t*>(&entry.psqtAccumulation[j * PsqtTileHeight]);
                for (std::size_t k = 0; k < NumPsqtRegs; ++k)
                  psqt[k] = vec_load_psqt(&entryPsqt[k]);

                for (const auto index : removed)
                {
                  const IndexType offset = PSQTBuckets * index + j * PsqtTileHeight;
                  auto colPsqt = reinterpret_cast<const psqt_vec_t*>(&psqtWeights[offset]);
                  for (std::size_t k = 0; k < NumPsqtRegs; ++k)
                    psqt[k] = vec_sub_psqt_32(psqt[k], colPsqt[k]);
                }
                for (const auto index : added)
                {
                  const IndexType offset = PSQTBuckets * index + j * PsqtTileHeight;
                  auto colPsqt = reinterpret_cast<const psqt_vec_t*>(&psqtWeights[offset]);
                  for (std::size_t k = 0; k < NumPsqtRegs; ++k)
                    psqt[k] = vec_add_psqt_32(psqt[k], colPsqt[k]);
                }

                auto accPsqt = reinterpret_cast<psqt_vec_t*>(&accumulator.psqtAccumulation[perspective][j * PsqtTileHeight]);
                for (std::size_t k = 0; k < NumPsqtRegs; ++k)
                {
                  vec_store_psqt(&entryPsqt[k], psqt[k]);
                  vec_store_psqt(&accPsqt[k], psqt[k]);
                }
              }
  #else
              for (const auto index : removed)
              {
                const IndexType offset = HalfDimensions * index;
                for (IndexType j = 0; j < HalfDimensions; ++j)
                  entry.accumulation[j] -= weights[offset + j];
                for (std::size_t k = 0; k < PSQTBuckets; ++k)
                  entry.psqtAccumulation[k] -= psqtWeights[index * PSQTBuckets + k];
              }
              for (const auto index : added)
              {
                const IndexType offset = HalfDimensions * index;
                for (IndexType j = 0; j < HalfDimensions; ++j)
                  entry.accumulation[j] += weights[offset + j];
                for (std::size_t k = 0; k < PSQTBuckets; ++k)
                  entry.psqtAccumulation[k] += psqtWeights[index * PSQTBuckets + k];
              }
              std::memcpy(accumulator.accumulation[perspective], entry.accumulation, sizeof(entry.accumulation));
              std::memcpy(accumulator.psqtAccumulation[perspective], entry.psqtAccumulation, sizeof(entry.psqtAccumulation));
  #endif
            }
            return;
          }
          else
          {
            IndexList active;
            FeatureSet::append_active_indices(pos, perspective, active);
  #ifdef VECTOR
            for (IndexType j = 0; j < HalfDimensions / TileHeight; ++j)
            {
              auto biasesTile = reinterpret_cast<const vec_t*>(&biases[j * TileHeight]);
              for (IndexType k = 0; k < NumRegs; ++k)
                acc[k] = biasesTile[k];
              for (const auto index : active)
              {
                const IndexType offset = HalfDimensions * index + j * TileHeight;
                auto column = reinterpret_cast<const vec_t*>(&weights[offset]);
                for (unsigned k = 0; k < NumRegs; ++k)
                  acc[k] = vec_add_16(acc[k], column[k]);
              }
              auto entryTile = reinterpret_cast<vec_t*>(&entry.accumulation[j * TileHeight]);
              auto accTile = reinterpret_cast<vec_t*>(&accumulator.accumulation[perspective][j * TileHeight]);
              for (unsigned k = 0; k < NumRegs; ++k)
              {
                vec_store(&entryTile[k], acc[k]);
                vec_store(&accTile[k], acc[k]);
              }
            }
            for (IndexType j = 0; j < PSQTBuckets / PsqtTileHeight; ++j)
            {
              for (std::size_t k = 0; k < NumPsqtRegs; ++k)
                psqt[k] = vec_zero_psqt();
              for (const auto index : active)
              {
                const IndexType offset = PSQTBuckets * index + j * PsqtTileHeight;
                auto columnPsqt = reinterpret_cast<const psqt_vec_t*>(&psqtWeights[offset]);
                for (std::size_t k = 0; k < NumPsqtRegs; ++k)
                  psqt[k] = vec_add_psqt_32(psqt[k], columnPsqt[k]);
              }
              auto entryPsqt = reinterpret_cast<psqt_vec_t*>(&entry.psqtAccumulation[j * PsqtTileHeight]);
              auto accTilePsqt = reinterpret_cast<psqt_vec_t*>(&accumulator.psqtAccumulation[perspective][j * PsqtTileHeight]);
              for (std::size_t k = 0; k < NumPsqtRegs; ++k)
              {
                vec_store_psqt(&entryPsqt[k], psqt[k]);
                vec_store_psqt(&accTilePsqt[k], psqt[k]);
              }
            }
  #else
            std::memcpy(entry.accumulation, biases, HalfDimensions * sizeof(BiasType));
            std::memset(entry.psqtAccumulation, 0, sizeof(entry.psqtAccumulation));
            for (const auto index : active)
            {
              const IndexType offset = HalfDimensions * index;
              for (IndexType j = 0; j < HalfDimensions; ++j)
                entry.accumulation[j] += weights[offset + j];
              for (std::size_t k = 0; k < PSQTBuckets; ++k)
                entry.psqtAccumulation[k] += psqtWeights[index * PSQTBuckets + k];
            }
            std::memcpy(accumulator.accumulation[perspective], entry.accumulation, sizeof(entry.accumulation));
            std::memcpy(accumulator.psqtAccumulation[perspective], entry.psqtAccumulation, sizeof(entry.psqtAccumulation));
  #endif
            entry.occupied = currOccupied;
            if (pos.pure_janggi())
            {
              entry.janggiBB[0] = pos.pieces(WHITE);
              entry.janggiBB[1] = pos.pieces(BLACK);
              entry.janggiBB[2] = pos.pieces(ROOK);
              entry.janggiBB[3] = pos.pieces(JANGGI_CANNON);
              entry.janggiBB[4] = pos.pieces(SOLDIER);
              entry.janggiBB[5] = pos.pieces(HORSE);
              entry.janggiBB[6] = pos.pieces(JANGGI_ELEPHANT);
              entry.janggiBB[7] = pos.pieces(WAZIR);
            }
            Bitboard bb = currOccupied;
            while (bb)
            {
              Square s = pop_lsb(bb);
              entry.board[s] = static_cast<std::uint8_t>(pos.piece_on(s));
            }
            entry.ksq = finnyKsq;
            entry.variant = pos.variant();
            entry.netGen = curGen;
            return;
          }
        }

        IndexList active;
        FeatureSet::append_active_indices(pos, perspective, active);

  #ifdef VECTOR
        for (IndexType j = 0; j < HalfDimensions / TileHeight; ++j)
        {
          auto biasesTile = reinterpret_cast<const vec_t*>(
              &biases[j * TileHeight]);
          for (IndexType k = 0; k < NumRegs; ++k)
            acc[k] = biasesTile[k];

          for (const auto index : active)
          {
            const IndexType offset = HalfDimensions * index + j * TileHeight;
            auto column = reinterpret_cast<const vec_t*>(&weights[offset]);

            for (unsigned k = 0; k < NumRegs; ++k)
              acc[k] = vec_add_16(acc[k], column[k]);
          }

          auto accTile = reinterpret_cast<vec_t*>(
              &accumulator.accumulation[perspective][j * TileHeight]);
          for (unsigned k = 0; k < NumRegs; k++)
            vec_store(&accTile[k], acc[k]);
        }

        for (IndexType j = 0; j < PSQTBuckets / PsqtTileHeight; ++j)
        {
          for (std::size_t k = 0; k < NumPsqtRegs; ++k)
            psqt[k] = vec_zero_psqt();

          for (const auto index : active)
          {
            const IndexType offset = PSQTBuckets * index + j * PsqtTileHeight;
            auto columnPsqt = reinterpret_cast<const psqt_vec_t*>(&psqtWeights[offset]);

            for (std::size_t k = 0; k < NumPsqtRegs; ++k)
              psqt[k] = vec_add_psqt_32(psqt[k], columnPsqt[k]);
          }

          auto accTilePsqt = reinterpret_cast<psqt_vec_t*>(
            &accumulator.psqtAccumulation[perspective][j * PsqtTileHeight]);
          for (std::size_t k = 0; k < NumPsqtRegs; ++k)
            vec_store_psqt(&accTilePsqt[k], psqt[k]);
        }

  #else
        std::memcpy(accumulator.accumulation[perspective], biases,
            HalfDimensions * sizeof(BiasType));

        for (std::size_t k = 0; k < PSQTBuckets; ++k)
          accumulator.psqtAccumulation[perspective][k] = 0;

        for (const auto index : active)
        {
          const IndexType offset = HalfDimensions * index;

          for (IndexType j = 0; j < HalfDimensions; ++j)
            accumulator.accumulation[perspective][j] += weights[offset + j];

          for (std::size_t k = 0; k < PSQTBuckets; ++k)
            accumulator.psqtAccumulation[perspective][k] += psqtWeights[index * PSQTBuckets + k];
        }
  #endif
      }

  #if defined(USE_MMX)
      _mm_empty();
  #endif
    }

    static std::atomic<std::uint64_t>& net_generation() {
      static std::atomic<std::uint64_t> gen{1};
      return gen;
    }

    struct LargePageDeleter {
      void operator()(void* ptr) const { aligned_large_pages_free(ptr); }
    };
    alignas(CacheLineSize) BiasType biases[HalfDimensions] = {};
    std::unique_ptr<WeightType, LargePageDeleter> weightsBuf;
    std::unique_ptr<PSQTWeightType, LargePageDeleter> psqtWeightsBuf;
    WeightType* weights = nullptr;
    PSQTWeightType* psqtWeights = nullptr;
  };

}  // namespace Stockfish::Eval::NNUE

#endif // #ifndef NNUE_FEATURE_TRANSFORMER_H_INCLUDED
