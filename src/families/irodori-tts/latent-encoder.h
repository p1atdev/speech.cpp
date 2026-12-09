#pragma once

#include <string>
#include <vector>

#include "graph.h"
#include "model-file.h"

namespace irodori {

/**
 * A latent encoder: a pre-norm transformer over a codec latent in patches of a few frames, its output normed. The
 * speaker encoder ("speaker") reads a reference and the prefix encoder ("prefix") the audio a continuation follows.
 * v4's official code leaves out the frames after the last whole patch; v5's pads the last patch with zeros
 * (irodori-tts.pad_last_patch), so that every frame reaches the encoder.
 */
class LatentEncoder {
public:
    LatentEncoder(const ModelFile & m, const std::string & name);

    /** The patches the encoder makes of `frames` frames. */
    int64_t patches(int64_t frames) const;

    /**
     * The normed states [dim, patches] of a latent, row-major [frames, latent_dim]. When `encoded` is given it receives
     * the transformer's output before the norm. A latent of no patch throws an Error of the input.
     */
    ggml_tensor * build(Graph & g, const std::vector<float> & latent, ggml_tensor ** encoded = nullptr) const;

    /**
     * The speaker condition of the speaker encoder's states [dim, patches]: their mean prepended, a summary the duration
     * predictor reads, [dim, 1 + patches].
     */
    static ggml_tensor * with_summary(Graph & g, ggml_tensor * states);

    int dim() const { return dim_; }
    int patch_size() const { return patch_; }

private:
    const ModelFile & m_;
    std::string name_;
    int dim_, heads_, layers_, patch_, latent_dim_;
    bool pad_;
    float eps_, theta_;
};

}  // namespace irodori
