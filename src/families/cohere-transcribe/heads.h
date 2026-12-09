#pragma once

#include <cstdint>
#include <vector>

#include "ggml.h"
#include "graph.h"
#include "model-file.h"

namespace cohere_transcribe {

/** The logits of the alignment heads in a graph. */
struct HeadLogits {
    /** The CTC head's [classes, encoder frames]. */
    ggml_tensor * ctc = nullptr;
    /** The word boundary head's word-start and word-end logits, [2, feature frames]. */
    ggml_tensor * boundary = nullptr;
};

/**
 * CohereAsrV2AlignmentHead of transformers' cohere_asr_v2, on one chunk: the word timestamp (CTC) head, a linear layer on
 * the output of the encoder block alignment.word_timestamp_layer, before the final norm; and the word boundary head on
 * the output of block alignment.word_boundary_layer and the log-mel features. The boundary head projects the block's
 * frames to its width, repeats each over the encoder's subsampling factor of feature frames with an embedding of its
 * place among them, adds the features' convolution of width 5, then runs residual blocks of a GroupNorm of one group, a
 * convolution of alignment.kernel_size with each block's dilation, a GELU (erf) and a pointwise convolution, and a
 * pointwise convolution to the two logits.
 *
 * The official head masks the GroupNorms' statistics and their output to a chunk's frames, and pads the features past
 * them with zeros: a chunk alone on its frames gives the same values within them.
 */
class AlignmentHeads {
public:
    explicit AlignmentHeads(const ModelFile & m);

    /**
     * The heads on `ctc_layer` and `boundary_layer`, [d_model, encoder frames] each, and `features`, [frames, mels]
     * row-major, built in `g`.
     */
    HeadLogits build(Graph & g, ggml_tensor * ctc_layer, ggml_tensor * boundary_layer, const std::vector<float> & features, int64_t frames) const;

    int timestamp_layer() const { return timestamp_layer_; }
    int boundary_layer() const { return boundary_layer_; }

private:
    const ModelFile & m_;
    int timestamp_layer_, boundary_layer_, mels_, factor_, kernel_;
    std::vector<int32_t> dilations_;
    float eps_;
};

}  // namespace cohere_transcribe
