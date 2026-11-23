#pragma once

#include <stdexcept>
#include <string>

#include "model_preparation_data.hpp"

namespace model::planner {

inline const std::string kTailPreparationRecipe =
    ModelPreparationRegistry().at("recipes").at("tail").get<std::string>();

// Only these exact derived graphs may use references from the original model.
inline std::string ReferenceModelSha256(const nlohmann::json &metadata) {
  const auto actual = metadata.at("model_sha256").get<std::string>();
  if (!metadata.contains("model_preparation")) return actual;
  const auto &preparation = metadata.at("model_preparation");
  const auto  source      = preparation.at("source_sha256").get<std::string>();
  const auto  recipe      = preparation.at("recipe").get<std::string>();
  const auto &registry    = ModelPreparationRegistry();
  for (const auto &model : registry.at("models")) {
    if (model.at("source_sha256") != source) continue;
    for (const auto &entry : registry.at("recipes").items()) {
      if (entry.value() != recipe || model.at("outputs").at(entry.key()) != actual) continue;
      if (preparation.at("output_sha256") == actual &&
          preparation.at("arithmetic_order_changed") == false &&
          preparation.at("replacement_count") == model.at("replacement_count")) {
        return source;
      }
    }
  }
  throw std::runtime_error("unrecognized prepared model or invalid provenance");
}

}  // namespace model::planner
