#include "snncuda/declarative/Connectome.h"
#include "snncuda/declarative/DeclarativeLoader.h"
#include "snncuda/runtime/NetworkPropagator.h"

#if SNNCUDA_HAS_CUDA
#include "snncuda/backends/CudaBackend.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::size_t kImageRows = 28;
constexpr std::size_t kImageCols = 28;
constexpr std::size_t kInputCount = kImageRows * kImageCols;
constexpr std::size_t kClassCount = 26;

struct Options {
    std::filesystem::path data_dir{SNNCUDA_EMNIST_DEFAULT_DATA_DIR};
    std::filesystem::path network_path{SNNCUDA_EMNIST_DEFAULT_NETWORK};
    std::size_t train_limit{0};
    std::size_t test_limit{0};
    std::size_t spike_test_limit{260};
    std::size_t active_pixels{224};
    std::size_t active_features{256};
    std::size_t feature_fanout{16};
    std::size_t cuda_batch_size{4096};
    float weight_scale{1.0F};
    float feedback_weight_scale{0.05F};
    float recurrent_feedback_decay{0.25F};
    std::uint32_t recurrent_iterations{1};
    std::uint32_t recurrent_top_k_feedback_readouts{1};
    std::uint32_t recurrent_top_k_hidden{256};
    bool emnist_orientation_correction{true};
    bool use_hidden_features{true};
    bool use_cuda_runtime{false};
    bool use_recurrent_feedforward{false};
    bool verbose{false};
};

struct ImageSet {
    std::size_t rows{0};
    std::size_t cols{0};
    std::vector<std::vector<std::uint8_t>> images;
    std::vector<std::uint8_t> labels;
};

struct ActivePixel {
    std::size_t index{0};
    float value{0.0F};
};

struct FeatureLink {
    std::size_t feature{0};
    float weight{1.0F};
};

struct FeatureProjector {
    std::size_t feature_count{0};
    std::size_t fanout{0};
    std::vector<std::vector<FeatureLink>> pixel_links;

    [[nodiscard]] bool enabled() const noexcept {
        return feature_count != 0 && fanout != 0 && !pixel_links.empty();
    }

    [[nodiscard]] std::vector<ActivePixel> project(
        const std::vector<ActivePixel>& pixels,
        std::size_t active_features) const;
};

struct Evaluation {
    std::size_t correct{0};
    std::size_t total{0};
    std::array<std::array<std::size_t, kClassCount>, kClassCount> confusion{};

    [[nodiscard]] double accuracy() const noexcept {
        return total == 0 ? 0.0 : static_cast<double>(correct) / static_cast<double>(total);
    }
};

struct SpikeEvaluation {
    Evaluation metrics;
    std::size_t no_spike_fallbacks{0};
    std::uint64_t delivered_spikes{0};
    std::uint64_t fired_spikes{0};
    double cuda_elapsed_seconds{0.0};
};

struct TrainedNetwork {
    snncuda::declarative::Connectome connectome;
    std::vector<std::vector<float>> class_weights;
    std::vector<float> class_norms;
    std::vector<snncuda::core::NeuronId> source_neurons;
    FeatureProjector projector;
};

[[noreturn]] void fail(std::string_view message) {
    throw std::runtime_error(std::string(message));
}

std::uint32_t mix_u32(std::uint32_t value) {
    value ^= value >> 16U;
    value *= 0x7feb352dU;
    value ^= value >> 15U;
    value *= 0x846ca68bU;
    value ^= value >> 16U;
    return value;
}

FeatureProjector make_feature_projector(std::size_t feature_count, std::size_t fanout) {
    FeatureProjector projector;
    projector.feature_count = feature_count;
    projector.fanout = fanout;
    projector.pixel_links.resize(kInputCount);

    for (std::size_t pixel = 0; pixel < kInputCount; ++pixel) {
        auto& links = projector.pixel_links[pixel];
        links.reserve(fanout);
        for (std::size_t slot = 0; slot < fanout; ++slot) {
            const auto hash = mix_u32(
                static_cast<std::uint32_t>(pixel * 0x9e3779b1ULL + slot * 0x85ebca6bULL));
            links.push_back({
                .feature = static_cast<std::size_t>(hash) % feature_count,
                .weight = 0.5F + static_cast<float>((hash >> 16U) & 1023U) / 2046.0F,
            });
        }
    }

    return projector;
}

std::vector<ActivePixel> FeatureProjector::project(
    const std::vector<ActivePixel>& pixels,
    std::size_t active_features) const {
    if (!enabled()) {
        return pixels;
    }

    std::vector<float> scores(feature_count, 0.0F);
    std::vector<std::size_t> touched;
    touched.reserve(std::min(feature_count, pixels.size() * fanout));

    for (const auto pixel : pixels) {
        if (pixel.index >= pixel_links.size()) {
            continue;
        }
        for (const auto link : pixel_links[pixel.index]) {
            if (scores[link.feature] == 0.0F) {
                touched.push_back(link.feature);
            }
            scores[link.feature] += link.weight;
        }
    }

    std::vector<ActivePixel> features;
    features.reserve(touched.size());
    for (const auto feature : touched) {
        features.push_back({.index = feature, .value = scores[feature]});
    }

    std::sort(features.begin(), features.end(), [](const ActivePixel& left, const ActivePixel& right) {
        if (left.value == right.value) {
            return left.index < right.index;
        }
        return left.value > right.value;
    });

    if (features.size() > active_features) {
        features.resize(active_features);
    }

    for (auto& feature : features) {
        feature.value = 1.0F;
    }
    std::sort(features.begin(), features.end(), [](const ActivePixel& left, const ActivePixel& right) {
        return left.index < right.index;
    });
    return features;
}

std::uint32_t read_be_u32(std::ifstream& input) {
    std::array<unsigned char, 4> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        fail("unexpected end of IDX file");
    }
    return (static_cast<std::uint32_t>(bytes[0]) << 24U)
        | (static_cast<std::uint32_t>(bytes[1]) << 16U)
        | (static_cast<std::uint32_t>(bytes[2]) << 8U)
        | static_cast<std::uint32_t>(bytes[3]);
}

std::vector<std::vector<std::uint8_t>> read_idx_images(
    const std::filesystem::path& path,
    std::size_t* rows,
    std::size_t* cols) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("unable to open image file: " + path.string());
    }

    const auto magic = read_be_u32(input);
    if (magic != 2051U) {
        throw std::runtime_error("invalid image IDX magic in " + path.string());
    }

    const auto count = read_be_u32(input);
    *rows = read_be_u32(input);
    *cols = read_be_u32(input);
    const auto image_size = *rows * *cols;

    std::vector<std::vector<std::uint8_t>> images(count, std::vector<std::uint8_t>(image_size));
    for (auto& image : images) {
        input.read(reinterpret_cast<char*>(image.data()), static_cast<std::streamsize>(image.size()));
        if (!input) {
            throw std::runtime_error("truncated image IDX file: " + path.string());
        }
    }
    return images;
}

std::vector<std::uint8_t> read_idx_labels(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("unable to open label file: " + path.string());
    }

    const auto magic = read_be_u32(input);
    if (magic != 2049U) {
        throw std::runtime_error("invalid label IDX magic in " + path.string());
    }

    const auto count = read_be_u32(input);
    std::vector<std::uint8_t> labels(count);
    input.read(reinterpret_cast<char*>(labels.data()), static_cast<std::streamsize>(labels.size()));
    if (!input) {
        throw std::runtime_error("truncated label IDX file: " + path.string());
    }
    return labels;
}

ImageSet load_emnist_letters_split(
    const std::filesystem::path& data_dir,
    std::string_view split) {
    ImageSet set;
    const auto prefix = std::string("emnist-letters-") + std::string(split);
    set.images = read_idx_images(data_dir / (prefix + "-images-idx3-ubyte"), &set.rows, &set.cols);
    set.labels = read_idx_labels(data_dir / (prefix + "-labels-idx1-ubyte"));

    if (set.images.size() != set.labels.size()) {
        throw std::runtime_error("image/label count mismatch for " + std::string(split));
    }
    if (set.rows != kImageRows || set.cols != kImageCols) {
        throw std::runtime_error("expected 28x28 EMNIST images in " + std::string(split));
    }
    return set;
}

std::size_t corrected_pixel_index(std::size_t index, bool correct_orientation) {
    if (!correct_orientation) {
        return index;
    }

    const auto row = index / kImageCols;
    const auto col = index % kImageCols;
    const auto corrected_row = col;
    const auto corrected_col = kImageCols - 1U - row;
    return corrected_row * kImageCols + corrected_col;
}

std::vector<ActivePixel> encode_active_pixels(
    const std::vector<std::uint8_t>& image,
    std::size_t active_pixels,
    bool correct_orientation) {
    std::vector<ActivePixel> pixels;
    pixels.reserve(image.size());
    for (std::size_t i = 0; i < image.size(); ++i) {
        if (image[i] == 0) {
            continue;
        }
        pixels.push_back({
            .index = corrected_pixel_index(i, correct_orientation),
            .value = static_cast<float>(image[i]) / 255.0F,
        });
    }

    std::sort(pixels.begin(), pixels.end(), [](const ActivePixel& left, const ActivePixel& right) {
        if (left.value == right.value) {
            return left.index < right.index;
        }
        return left.value > right.value;
    });

    if (pixels.size() > active_pixels) {
        pixels.resize(active_pixels);
    }

    std::sort(pixels.begin(), pixels.end(), [](const ActivePixel& left, const ActivePixel& right) {
        return left.index < right.index;
    });
    return pixels;
}

std::vector<ActivePixel> encode_source_activity(
    const std::vector<std::uint8_t>& image,
    const Options& options,
    const FeatureProjector& projector) {
    const auto pixels = encode_active_pixels(
        image,
        options.active_pixels,
        options.emnist_orientation_correction);
    if (!options.use_hidden_features) {
        return pixels;
    }
    return projector.project(pixels, options.active_features);
}

std::optional<std::size_t> emnist_letter_label(std::uint8_t raw_label) {
    if (raw_label < 1 || raw_label > kClassCount) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(raw_label - 1U);
}

std::vector<std::size_t> select_balanced_indices(
    const std::vector<std::uint8_t>& labels,
    std::size_t requested) {
    std::array<std::vector<std::size_t>, kClassCount> by_class;
    for (std::size_t index = 0; index < labels.size(); ++index) {
        const auto label = emnist_letter_label(labels[index]);
        if (label.has_value()) {
            by_class[*label].push_back(index);
        }
    }

    const auto valid_count = std::accumulate(
        by_class.begin(),
        by_class.end(),
        std::size_t{0},
        [](std::size_t total, const auto& indices) {
            return total + indices.size();
        });

    if (requested == 0 || requested >= valid_count) {
        std::vector<std::size_t> all;
        all.reserve(valid_count);
        for (std::size_t index = 0; index < labels.size(); ++index) {
            if (emnist_letter_label(labels[index]).has_value()) {
                all.push_back(index);
            }
        }
        return all;
    }

    std::vector<std::size_t> selected;
    selected.reserve(requested);
    for (std::size_t offset = 0; selected.size() < requested; ++offset) {
        bool added = false;
        for (const auto& indices : by_class) {
            if (offset >= indices.size()) {
                continue;
            }
            selected.push_back(indices[offset]);
            added = true;
            if (selected.size() == requested) {
                break;
            }
        }
        if (!added) {
            break;
        }
    }

    std::sort(selected.begin(), selected.end());
    return selected;
}

std::string class_name(std::size_t index) {
    if (index >= kClassCount) {
        return "?";
    }
    return std::string(1, static_cast<char>('A' + static_cast<int>(index)));
}

snncuda::declarative::Connectome load_connectome(const std::filesystem::path& network_path) {
    const snncuda::declarative::DeclarativeLoader loader;
    const auto ir = loader.parse_only(network_path);
    auto connectome = snncuda::declarative::ConnectomeBuilder{}.build(ir);

    if (connectome.populations.find("pixels") == connectome.populations.end()) {
        fail("SONATA network must define a pixels population");
    }
    if (connectome.populations.find("letters") == connectome.populations.end()) {
        fail("SONATA network must define a letters population");
    }
    if (connectome.populations.at("pixels").size() != kInputCount) {
        fail("pixels population must contain 784 neurons");
    }
    if (connectome.populations.at("letters").size() != kClassCount) {
        fail("letters population must contain 26 neurons");
    }
    if (connectome.populations.find("features") != connectome.populations.end()
        && connectome.populations.at("features").empty()) {
        fail("features population must not be empty when defined");
    }

    return connectome;
}

std::vector<std::vector<float>> train_class_prototypes(
    const ImageSet& train,
    const std::vector<std::size_t>& train_indices,
    std::size_t source_count,
    const FeatureProjector& projector,
    const Options& options) {
    std::vector<std::vector<double>> sums(kClassCount, std::vector<double>(source_count, 0.0));
    std::array<std::size_t, kClassCount> class_counts{};

    for (const auto sample : train_indices) {
        const auto label = emnist_letter_label(train.labels[sample]);
        if (!label.has_value()) {
            continue;
        }

        ++class_counts[*label];
        const auto active = encode_source_activity(train.images[sample], options, projector);
        for (const auto source : active) {
            if (source.index < source_count) {
                sums[*label][source.index] += 1.0;
            }
        }
    }

    std::vector<std::vector<float>> weights(kClassCount, std::vector<float>(source_count, 0.0F));
    for (std::size_t klass = 0; klass < kClassCount; ++klass) {
        if (class_counts[klass] == 0) {
            continue;
        }
        const auto denom = static_cast<double>(class_counts[klass]);
        for (std::size_t source = 0; source < source_count; ++source) {
            weights[klass][source] = static_cast<float>(
                std::clamp(sums[klass][source] / denom, 0.0, 1.0));
        }
    }
    return weights;
}

std::vector<float> class_norms(const std::vector<std::vector<float>>& class_weights) {
    std::vector<float> norms(class_weights.size(), 0.0F);
    for (std::size_t klass = 0; klass < class_weights.size(); ++klass) {
        double sum_squares = 0.0;
        for (const auto weight : class_weights[klass]) {
            sum_squares += static_cast<double>(weight) * static_cast<double>(weight);
        }
        norms[klass] = static_cast<float>(std::sqrt(sum_squares));
    }
    return norms;
}

TrainedNetwork train_network(
    snncuda::declarative::Connectome connectome,
    const ImageSet& train,
    const std::vector<std::size_t>& train_indices,
    const Options& options) {
    const auto use_features = options.use_hidden_features
        && connectome.populations.find("features") != connectome.populations.end();
    const auto& source_ids = use_features
        ? connectome.populations.at("features")
        : connectome.populations.at("pixels");
    auto projector = use_features
        ? make_feature_projector(source_ids.size(), options.feature_fanout)
        : FeatureProjector{};
    auto weights = train_class_prototypes(
        train,
        train_indices,
        source_ids.size(),
        projector,
        options);
    auto norms = class_norms(weights);
    const auto& letter_ids = connectome.populations.at("letters");

    std::vector<std::size_t> source_by_neuron(connectome.neurons.size() + 1U, std::numeric_limits<std::size_t>::max());
    std::vector<std::size_t> class_by_neuron(connectome.neurons.size() + 1U, std::numeric_limits<std::size_t>::max());

    for (std::size_t i = 0; i < source_ids.size(); ++i) {
        if (source_ids[i] < source_by_neuron.size()) {
            source_by_neuron[source_ids[i]] = i;
        }
    }
    for (std::size_t i = 0; i < letter_ids.size(); ++i) {
        if (letter_ids[i] < class_by_neuron.size()) {
            class_by_neuron[letter_ids[i]] = i;
        }
    }

    for (auto& synapse : connectome.synapses) {
        if (synapse.source < source_by_neuron.size() && synapse.target < class_by_neuron.size()) {
            const auto source = source_by_neuron[synapse.source];
            const auto klass = class_by_neuron[synapse.target];
            if (source != std::numeric_limits<std::size_t>::max()
                && klass != std::numeric_limits<std::size_t>::max()) {
                const auto norm = norms[klass] == 0.0F ? 1.0F : norms[klass];
                synapse.weight = std::clamp(
                    (weights[klass][source] / norm) * options.weight_scale,
                    0.0F,
                    1.0F);
                synapse.max_weight = 1.0F;
                synapse.plasticity_enabled = false;
                continue;
            }
        }

        if (synapse.source < class_by_neuron.size() && synapse.target < source_by_neuron.size()) {
            const auto klass = class_by_neuron[synapse.source];
            const auto source = source_by_neuron[synapse.target];
            if (klass != std::numeric_limits<std::size_t>::max()
                && source != std::numeric_limits<std::size_t>::max()) {
                const auto norm = norms[klass] == 0.0F ? 1.0F : norms[klass];
                synapse.weight = std::clamp(
                    (weights[klass][source] / norm) * options.feedback_weight_scale,
                    0.0F,
                    1.0F);
                synapse.max_weight = std::max(synapse.max_weight, synapse.weight);
                synapse.plasticity_enabled = false;
            }
        }
    }

    auto source_id_copy = source_ids;
    return {
        .connectome = std::move(connectome),
        .class_weights = std::move(weights),
        .class_norms = std::move(norms),
        .source_neurons = std::move(source_id_copy),
        .projector = std::move(projector),
    };
}

std::size_t predict_by_score(
    const std::vector<std::vector<float>>& class_weights,
    const std::vector<float>& class_norms,
    const std::vector<ActivePixel>& active) {
    std::size_t best_class = 0;
    double best_score = -std::numeric_limits<double>::infinity();

    for (std::size_t klass = 0; klass < kClassCount; ++klass) {
        const auto norm = class_norms[klass] == 0.0F ? 1.0F : class_norms[klass];
        double score = 0.0;
        for (const auto pixel : active) {
            score += static_cast<double>(class_weights[klass][pixel.index] / norm);
        }

        if (score > best_score) {
            best_score = score;
            best_class = klass;
        }
    }

    return best_class;
}

Evaluation evaluate_scores(
    const TrainedNetwork& network,
    const ImageSet& test,
    const std::vector<std::size_t>& test_indices,
    const Options& options) {
    Evaluation evaluation;

    for (const auto sample : test_indices) {
        const auto expected = emnist_letter_label(test.labels[sample]);
        if (!expected.has_value()) {
            continue;
        }

        const auto active = encode_source_activity(test.images[sample], options, network.projector);
        const auto predicted = predict_by_score(network.class_weights, network.class_norms, active);
        ++evaluation.total;
        ++evaluation.confusion[*expected][predicted];
        if (predicted == *expected) {
            ++evaluation.correct;
        }
    }

    return evaluation;
}

std::size_t predict_by_spikes(
    const TrainedNetwork& network,
    const std::vector<ActivePixel>& active,
    std::size_t fallback_prediction,
    std::uint64_t* delivered_spikes,
    std::uint64_t* fired_spikes,
    bool* used_fallback) {
    snncuda::runtime::MemoryNeuronStateStore store;
    snncuda::runtime::NetworkPropagator propagator(network.connectome, store, 4096, 4096);
    const auto& letters = network.connectome.populations.at("letters");

    for (const auto source : active) {
        propagator.inject(network.source_neurons.at(source.index), 0, source.value);
    }

    propagator.run_until(1);

    std::size_t best_class = 0;
    std::uint64_t best_spikes = 0;
    bool tie = false;
    for (std::size_t klass = 0; klass < letters.size(); ++klass) {
        const auto spikes = propagator.spike_count(letters[klass]);
        if (spikes > best_spikes) {
            best_spikes = spikes;
            best_class = klass;
            tie = false;
        } else if (spikes == best_spikes && spikes != 0) {
            tie = true;
        }
    }

    *delivered_spikes += propagator.delivered_spike_count();
    *fired_spikes += propagator.fired_spike_count();

    if (best_spikes == 0 || tie) {
        *used_fallback = true;
        return fallback_prediction;
    }

    *used_fallback = false;
    return best_class;
}

#if SNNCUDA_HAS_CUDA
std::vector<snncuda::backends::CudaWeightedInput> cuda_inputs(
    const TrainedNetwork& network,
    const std::vector<ActivePixel>& active) {
    std::vector<snncuda::backends::CudaWeightedInput> inputs;
    inputs.reserve(active.size());
    for (const auto source : active) {
        inputs.push_back({
            .neuron = network.source_neurons.at(source.index),
            .weight = 1.0F,
            .tick = 0,
        });
    }
    return inputs;
}
#endif

SpikeEvaluation evaluate_spikes(
    const TrainedNetwork& network,
    const ImageSet& test,
    const std::vector<std::size_t>& spike_indices,
    const Options& options) {
    SpikeEvaluation result;
#if SNNCUDA_HAS_CUDA
    if (options.use_cuda_runtime) {
        snncuda::backends::CudaInferenceSession session(network.connectome);
        if (!session.available()) {
            throw std::runtime_error("CUDA runtime requested but no CUDA device is available");
        }

        snncuda::backends::CudaInferenceOptions inference_options;
        inference_options.max_steps = 1;
        inference_options.reset_state_between_samples = true;
        inference_options.readout_neurons = network.connectome.populations.at("letters");

        std::vector<snncuda::backends::CudaInferenceSample> batch_samples;
        std::vector<std::size_t> batch_expected;
        std::vector<std::size_t> batch_fallback_predictions;
        const auto batch_size = std::max<std::size_t>(1, options.cuda_batch_size);
        batch_samples.reserve(batch_size);
        batch_expected.reserve(batch_size);
        batch_fallback_predictions.reserve(batch_size);

        auto flush_batch = [&]() {
            if (batch_samples.empty()) {
                return;
            }

            snncuda::backends::CudaInferenceBatchResult batch;
            if (options.use_recurrent_feedforward) {
                snncuda::backends::CudaRecurrentFeedforwardOptions recurrent_options;
                recurrent_options.iterations = options.recurrent_iterations;
                recurrent_options.readout_neurons = network.connectome.populations.at("letters");
                recurrent_options.hidden_neurons = network.source_neurons;
                recurrent_options.feedback_decay = options.recurrent_feedback_decay;
                recurrent_options.top_k_feedback_readouts = options.recurrent_top_k_feedback_readouts;
                recurrent_options.top_k_hidden = options.recurrent_top_k_hidden;
                recurrent_options.use_scores_not_spikes = true;
                batch = session.run_recurrent_feedforward_batch(batch_samples, recurrent_options);
            } else {
                batch = session.run_feedforward_batch(batch_samples, inference_options);
            }
            if (!batch.executed) {
                throw std::runtime_error("CUDA inference batch did not execute");
            }
            if (batch.samples.size() != batch_samples.size()) {
                throw std::runtime_error("CUDA inference batch returned an unexpected sample count");
            }

            result.cuda_elapsed_seconds += batch.elapsed_seconds;
            for (std::size_t i = 0; i < batch.samples.size(); ++i) {
                const auto& sample = batch.samples[i];
                result.delivered_spikes += sample.delivered_spikes;
                result.fired_spikes += sample.fired_spikes;

                std::size_t predicted = batch_fallback_predictions[i];
                float best_score = -std::numeric_limits<float>::infinity();
                bool tie = false;
                for (std::size_t klass = 0; klass < sample.readout_scores.size(); ++klass) {
                    const auto score = sample.readout_scores[klass];
                    if (score > best_score) {
                        best_score = score;
                        predicted = klass;
                        tie = false;
                    } else if (score == best_score && std::isfinite(score)) {
                        tie = true;
                    }
                }

                if (!std::isfinite(best_score) || tie) {
                    predicted = batch_fallback_predictions[i];
                    ++result.no_spike_fallbacks;
                }

                ++result.metrics.total;
                ++result.metrics.confusion[batch_expected[i]][predicted];
                if (predicted == batch_expected[i]) {
                    ++result.metrics.correct;
                }
            }

            batch_samples.clear();
            batch_expected.clear();
            batch_fallback_predictions.clear();
        };

        for (const auto sample : spike_indices) {
            const auto expected = emnist_letter_label(test.labels[sample]);
            if (!expected.has_value()) {
                continue;
            }

            const auto active = encode_source_activity(test.images[sample], options, network.projector);
            batch_fallback_predictions.push_back(
                predict_by_score(network.class_weights, network.class_norms, active));
            batch_expected.push_back(*expected);
            batch_samples.push_back({.inputs = cuda_inputs(network, active)});

            if (batch_samples.size() >= batch_size) {
                flush_batch();
            }
        }
        flush_batch();
        return result;
    }

#else
    if (options.use_cuda_runtime) {
        throw std::runtime_error("CUDA runtime requested but SNNCuda was built without CUDA support");
    }
#endif

    for (const auto sample : spike_indices) {
        const auto expected = emnist_letter_label(test.labels[sample]);
        if (!expected.has_value()) {
            continue;
        }

        const auto active = encode_source_activity(test.images[sample], options, network.projector);
        const auto score_prediction = predict_by_score(network.class_weights, network.class_norms, active);

        bool used_fallback = false;
        const auto predicted = predict_by_spikes(
            network,
            active,
            score_prediction,
            &result.delivered_spikes,
            &result.fired_spikes,
            &used_fallback);
        if (used_fallback) {
            ++result.no_spike_fallbacks;
        }

        ++result.metrics.total;
        ++result.metrics.confusion[*expected][predicted];
        if (predicted == *expected) {
            ++result.metrics.correct;
        }
    }

    return result;
}

void print_confusion(const Evaluation& evaluation) {
    std::cout << "confusion_matrix_rows=expected_cols=predicted\n";
    std::cout << "label";
    for (std::size_t klass = 0; klass < kClassCount; ++klass) {
        std::cout << ',' << class_name(klass);
    }
    std::cout << '\n';

    for (std::size_t row = 0; row < kClassCount; ++row) {
        std::cout << class_name(row);
        for (std::size_t col = 0; col < kClassCount; ++col) {
            std::cout << ',' << evaluation.confusion[row][col];
        }
        std::cout << '\n';
    }
}

void print_usage(const char* program) {
    std::cout
        << "Usage: " << program << " [options]\n\n"
        << "Options:\n"
        << "  --data-dir PATH          EMNIST directory containing IDX files\n"
        << "  --network PATH           SONATA JSON network file\n"
        << "  --train-limit N          Balanced training samples, 0 means all (default 0)\n"
        << "  --test-limit N           Balanced test samples, 0 means all (default 0)\n"
        << "  --spike-test-limit N     Balanced samples for runtime/CUDA readout evaluation (default 260)\n"
        << "  --active-pixels N        Brightest pixels encoded as spikes per image (default 224)\n"
        << "  --active-features N      Hidden sparse features retained per image (default 256)\n"
        << "  --feature-fanout N       Hidden feature projections per active pixel (default 16)\n"
        << "  --cuda-batch-size N      Samples per persistent CUDA batch (default 4096)\n"
        << "  --weight-scale X         Scale normalized runtime synapse weights (default 1.0)\n"
        << "  --feedback-weight-scale X Scale learned letter-to-feature feedback weights (default 0.05)\n"
        << "  --cuda                   Evaluate readout with SNNCuda CUDA feedforward mode\n"
        << "  --recurrent-feedforward  Use CUDA recurrent feedforward settling instead of direct feedforward\n"
        << "  --recurrent-iterations N Recurrent feedforward settling iterations (default 1)\n"
        << "  --feedback-decay X       Feedback contribution per recurrent iteration (default 0.25)\n"
        << "  --top-k-feedback N       Readout classes allowed to feed back, 0 means all (default 1)\n"
        << "  --top-k-hidden N         Hidden features retained after feedback, 0 means all (default 256)\n"
        << "  --direct-pixels          Disable hidden features and classify from pixels\n"
        << "  --no-orientation-fix     Do not apply EMNIST letter orientation correction\n"
        << "  --verbose                Print confusion matrices\n"
        << "  --help                   Show this help\n";
}

std::size_t parse_size(std::string_view text, std::string_view option) {
    std::size_t parsed = 0;
    std::size_t pos = 0;
    const auto value = std::string(text);
    parsed = std::stoull(value, &pos);
    if (pos != value.size()) {
        throw std::runtime_error("invalid integer for " + std::string(option) + ": " + value);
    }
    return parsed;
}

float parse_float(std::string_view text, std::string_view option) {
    std::size_t pos = 0;
    const auto value = std::string(text);
    const auto parsed = std::stof(value, &pos);
    if (pos != value.size()) {
        throw std::runtime_error("invalid float for " + std::string(option) + ": " + value);
    }
    return parsed;
}

std::string_view require_value(int argc, char** argv, int* index, std::string_view option) {
    if (*index + 1 >= argc) {
        throw std::runtime_error("missing value for " + std::string(option));
    }
    ++(*index);
    return argv[*index];
}

Options parse_args(int argc, char** argv) {
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        }
        if (arg == "--data-dir") {
            options.data_dir = std::filesystem::path(require_value(argc, argv, &i, arg));
        } else if (arg == "--network") {
            options.network_path = std::filesystem::path(require_value(argc, argv, &i, arg));
        } else if (arg == "--train-limit") {
            options.train_limit = parse_size(require_value(argc, argv, &i, arg), arg);
        } else if (arg == "--test-limit") {
            options.test_limit = parse_size(require_value(argc, argv, &i, arg), arg);
        } else if (arg == "--spike-test-limit") {
            options.spike_test_limit = parse_size(require_value(argc, argv, &i, arg), arg);
        } else if (arg == "--active-pixels") {
            options.active_pixels = parse_size(require_value(argc, argv, &i, arg), arg);
        } else if (arg == "--active-features") {
            options.active_features = parse_size(require_value(argc, argv, &i, arg), arg);
        } else if (arg == "--feature-fanout") {
            options.feature_fanout = parse_size(require_value(argc, argv, &i, arg), arg);
        } else if (arg == "--cuda-batch-size") {
            options.cuda_batch_size = parse_size(require_value(argc, argv, &i, arg), arg);
        } else if (arg == "--weight-scale") {
            options.weight_scale = parse_float(require_value(argc, argv, &i, arg), arg);
        } else if (arg == "--feedback-weight-scale") {
            options.feedback_weight_scale = parse_float(require_value(argc, argv, &i, arg), arg);
        } else if (arg == "--cuda") {
            options.use_cuda_runtime = true;
        } else if (arg == "--recurrent-feedforward") {
            options.use_cuda_runtime = true;
            options.use_recurrent_feedforward = true;
        } else if (arg == "--recurrent-iterations") {
            options.recurrent_iterations = static_cast<std::uint32_t>(
                parse_size(require_value(argc, argv, &i, arg), arg));
        } else if (arg == "--feedback-decay") {
            options.recurrent_feedback_decay = parse_float(require_value(argc, argv, &i, arg), arg);
        } else if (arg == "--top-k-feedback") {
            options.recurrent_top_k_feedback_readouts = static_cast<std::uint32_t>(
                parse_size(require_value(argc, argv, &i, arg), arg));
        } else if (arg == "--top-k-hidden") {
            options.recurrent_top_k_hidden = static_cast<std::uint32_t>(
                parse_size(require_value(argc, argv, &i, arg), arg));
        } else if (arg == "--direct-pixels") {
            options.use_hidden_features = false;
        } else if (arg == "--no-orientation-fix") {
            options.emnist_orientation_correction = false;
        } else if (arg == "--verbose") {
            options.verbose = true;
        } else {
            throw std::runtime_error("unknown option: " + std::string(arg));
        }
    }

    if (options.active_pixels == 0 || options.active_pixels > kInputCount) {
        fail("--active-pixels must be between 1 and 784");
    }
    if (options.active_features == 0) {
        fail("--active-features must be at least 1");
    }
    if (options.feature_fanout == 0) {
        fail("--feature-fanout must be at least 1");
    }
    if (options.weight_scale <= 0.0F || !std::isfinite(options.weight_scale)) {
        fail("--weight-scale must be positive");
    }
    if (options.feedback_weight_scale < 0.0F || !std::isfinite(options.feedback_weight_scale)) {
        fail("--feedback-weight-scale must be finite and non-negative");
    }
    if (!std::isfinite(options.recurrent_feedback_decay) || options.recurrent_feedback_decay < 0.0F) {
        fail("--feedback-decay must be finite and non-negative");
    }
    if (options.use_recurrent_feedforward && options.recurrent_iterations == 0) {
        fail("--recurrent-iterations must be at least 1 with --recurrent-feedforward");
    }
    if (options.cuda_batch_size == 0) {
        fail("--cuda-batch-size must be at least 1");
    }
    return options;
}

void print_evaluation(std::string_view prefix, const Evaluation& evaluation) {
    std::cout << prefix << "_samples=" << evaluation.total << '\n';
    std::cout << prefix << "_correct=" << evaluation.correct << '\n';
    std::cout << prefix << "_accuracy=" << evaluation.accuracy() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse_args(argc, argv);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "network=" << options.network_path << '\n';
        std::cout << "data_dir=" << options.data_dir << '\n';

        auto connectome = load_connectome(options.network_path);
        const auto train = load_emnist_letters_split(options.data_dir, "train");
        const auto test = load_emnist_letters_split(options.data_dir, "test");

        const auto train_indices = select_balanced_indices(train.labels, options.train_limit);
        const auto test_indices = select_balanced_indices(test.labels, options.test_limit);
        const auto spike_limit = options.spike_test_limit == 0
            ? std::size_t{0}
            : std::min(options.spike_test_limit, test_indices.size());
        const auto spike_indices = spike_limit == 0
            ? std::vector<std::size_t>{}
            : select_balanced_indices(test.labels, spike_limit);

        std::cout << "train_samples=" << train_indices.size() << '\n';
        std::cout << "test_samples=" << test_indices.size() << '\n';
        std::cout << "active_pixels=" << options.active_pixels << '\n';
        std::cout << "hidden_features=" << (options.use_hidden_features ? "enabled" : "disabled") << '\n';
        if (options.use_hidden_features) {
            std::cout << "active_features=" << options.active_features << '\n';
            std::cout << "feature_fanout=" << options.feature_fanout << '\n';
        }
        std::cout << "spike_runtime_backend=" << (options.use_cuda_runtime ? "cuda" : "cpu") << '\n';
        if (options.use_cuda_runtime) {
            std::cout << "cuda_readout_mode="
                      << (options.use_recurrent_feedforward ? "recurrent_feedforward" : "feedforward")
                      << '\n';
        }
        if (options.use_recurrent_feedforward) {
            std::cout << "recurrent_iterations=" << options.recurrent_iterations << '\n';
            std::cout << "recurrent_feedback_decay=" << options.recurrent_feedback_decay << '\n';
            std::cout << "recurrent_top_k_feedback=" << options.recurrent_top_k_feedback_readouts << '\n';
            std::cout << "recurrent_top_k_hidden=" << options.recurrent_top_k_hidden << '\n';
            std::cout << "feedback_weight_scale=" << options.feedback_weight_scale << '\n';
        }
        std::cout << "connectome_neurons=" << connectome.neurons.size() << '\n';
        std::cout << "connectome_synapses=" << connectome.synapses.size() << '\n';

        const auto network = train_network(std::move(connectome), train, train_indices, options);
        const auto score_eval = evaluate_scores(network, test, test_indices, options);
        const auto spike_eval = evaluate_spikes(network, test, spike_indices, options);

        print_evaluation("score_readout", score_eval);
        print_evaluation("spike_runtime", spike_eval.metrics);
        std::cout << "spike_runtime_fallbacks=" << spike_eval.no_spike_fallbacks << '\n';
        std::cout << "spike_runtime_delivered_spikes=" << spike_eval.delivered_spikes << '\n';
        std::cout << "spike_runtime_fired_spikes=" << spike_eval.fired_spikes << '\n';
        if (options.use_cuda_runtime) {
            std::cout << "spike_runtime_cuda_elapsed_seconds="
                      << spike_eval.cuda_elapsed_seconds << '\n';
        }

        if (options.verbose) {
            std::cout << "score_readout_confusion\n";
            print_confusion(score_eval);
            std::cout << "spike_runtime_confusion\n";
            print_confusion(spike_eval.metrics);
        }
    } catch (const std::exception& error) {
        std::cerr << "snncuda_emnist failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
