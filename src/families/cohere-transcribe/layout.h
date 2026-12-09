#pragma once

#include "model-file.h"

namespace cohere_transcribe {

/**
 * Layout 1 of a Cohere Transcribe 2.0 model file, which reference/cohere-transcribe/convert.py writes: the frontend's
 * window and mel filterbank, the encoder's subsampling and conformer layers, the bridge to the decoder, the decoder
 * with its tokenizer and prompt, and the alignment heads with their tokenizer, every key of cohere-transcribe.* and
 * speech.* that the family reads, and the tensors the keys call for.
 */
extern const Layout layout;

}  // namespace cohere_transcribe
