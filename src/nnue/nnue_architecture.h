/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2022 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
*/

// Input features and network structure used in NNUE evaluation function

#ifndef NNUE_ARCHITECTURE_H_INCLUDED
#define NNUE_ARCHITECTURE_H_INCLUDED

#include "nnue_common.h"

#include "features/half_ka_v2_variants.h"

#include "layers/input_slice.h"
#include "layers/affine_transform.h"
#include "layers/affine_transform_sparse_input.h"
#include "layers/clipped_relu.h"

namespace Stockfish::Eval::NNUE {

  // Input features used in evaluation function
  using FeatureSet = Features::HalfKAv2Variants;

  // Number of input feature dimensions after conversion
  constexpr IndexType TransformedFeatureDimensions = 512;
  constexpr IndexType PSQTBuckets = 8;
  constexpr IndexType LayerStacks = 8;

  namespace Layers {

    // Shared input slice (512 * 2 = 1024)
    using InputLayer = InputSlice<TransformedFeatureDimensions * 2>;

    // Primary v20 network structure: 512x2 SCReLU(QA=255) -> 32 Sparse -> 32 -> 1
    using HiddenLayer1 = ClippedReLU<AffineTransformSparseInput<InputLayer, 32, true>>;
    using HiddenLayer2 = ClippedReLU<AffineTransform<HiddenLayer1, 32>>;
    using OutputLayer = AffineTransform<HiddenLayer2, 1>;

    // Legacy v19 network structure (for dual-net fair comparison in the exact same binary):
    // 512x2 CReLU(QA=127) -> 16 Sparse -> 32 -> 1
    using HiddenLayer1V19 = ClippedReLU<AffineTransformSparseInput<InputLayer, 16, true>>;
    using HiddenLayer2V19 = ClippedReLU<AffineTransform<HiddenLayer1V19, 32>>;
    using OutputLayerV19 = AffineTransform<HiddenLayer2V19, 1>;

  }  // namespace Layers

  using Network = Layers::OutputLayer;
  using NetworkV19 = Layers::OutputLayerV19;

  static_assert(TransformedFeatureDimensions % MaxSimdWidth == 0, "");
  static_assert(Network::OutputDimensions == 1, "");
  static_assert(std::is_same<Network::OutputType, std::int32_t>::value, "");
  static_assert(NetworkV19::OutputDimensions == 1, "");
  static_assert(std::is_same<NetworkV19::OutputType, std::int32_t>::value, "");

}  // namespace Stockfish::Eval::NNUE

#endif // #ifndef NNUE_ARCHITECTURE_H_INCLUDED
