#pragma once

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "json-reader.h"
#include "model-file.h"
#include "npy.h"

/** A dump of reference/cohere-transcribe/dump.py: its request, its chunks and its text, from meta.json. */
struct CohereDump {
    struct Chunk {
        int64_t begin = 0, end = 0, feature_frames = 0, encoded_frames = 0;
        std::vector<int32_t> prompt;
        std::string text;
    };
    std::filesystem::path dir;
    std::optional<std::string> language;
    std::string transcript_mode, text;
    std::vector<int> layers;
    std::vector<Chunk> chunks;

    Npy npy(const std::string & name) const { return read_npy((dir / (name + ".npy")).u8string()); }
};

/** The meta.json of the dump in `dir`. */
inline JsonValue read_cohere_meta(const std::filesystem::path & dir) {
    std::ifstream f(dir / "meta.json", std::ios::binary);
    std::stringstream text;
    text << f.rdbuf();
    return parse_json(text.str());
}

inline CohereDump read_cohere_dump(const std::filesystem::path & dir) {
    const JsonValue meta = read_cohere_meta(dir);
    CohereDump d;
    d.dir = dir;
    if (meta.member("language")->kind == JsonValue::Kind::String) d.language = meta.member("language")->text;
    d.transcript_mode = meta.member("transcript_mode")->text;
    d.text = meta.member("text")->text;
    for (const JsonValue & l : meta.member("layers")->items) d.layers.push_back(std::stoi(l.text));
    for (const JsonValue & c : meta.member("chunks")->items) {
        CohereDump::Chunk chunk;
        chunk.begin = std::stoll(c.member("samples")->items[0].text);
        chunk.end = std::stoll(c.member("samples")->items[1].text);
        chunk.feature_frames = std::stoll(c.member("feature_frames")->text);
        chunk.encoded_frames = std::stoll(c.member("encoded_frames")->text);
        for (const JsonValue & id : c.member("prompt")->items) chunk.prompt.push_back(std::stoi(id.text));
        chunk.text = c.member("text")->text;
        d.chunks.push_back(chunk);
    }
    return d;
}

/** The folders of the dumps of the model of `model` under `root`: those of <root>/<general.name>/ that hold meta.json, sorted. */
inline std::vector<std::filesystem::path> cohere_dumps(const std::string & root, const ModelFile & model) {
    const std::filesystem::path dir = std::filesystem::u8path(root) / std::filesystem::u8path(model.str("general.name"));
    std::vector<std::filesystem::path> dumps;
    if (std::filesystem::is_directory(dir)) {
        for (const auto & e : std::filesystem::directory_iterator(dir)) {
            if (std::filesystem::is_regular_file(e.path() / "meta.json")) dumps.push_back(e.path());
        }
    }
    std::sort(dumps.begin(), dumps.end());
    if (dumps.empty()) throw std::runtime_error("no dump of reference/cohere-transcribe/dump.py is under " + dir.u8string());
    return dumps;
}
