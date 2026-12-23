#include <iostream>

#include "model_preparation.hpp"

int main() {
  using model::planner::ReferenceModelSha256;
  try {
    const nlohmann::json original{{"model_sha256", "original"}};
    if (ReferenceModelSha256(original) != "original") throw std::runtime_error("original hash lost");
    const auto reject = [](const nlohmann::json &metadata) {
      try {
        ReferenceModelSha256(metadata);
      } catch (const std::exception &) {
        return;
      }
      throw std::runtime_error("invalid provenance accepted");
    };
    const auto &registry = model::planner::ModelPreparationRegistry();
    for (const auto &model : registry.at("models")) {
      for (const auto &recipe : registry.at("recipes").items()) {
        const auto           hash = model.at("outputs").at(recipe.key());
        const nlohmann::json valid{
            {"model_sha256", hash}, {"model_preparation", {{"recipe", recipe.value()}, {"source_sha256", model.at("source_sha256")}, {"output_sha256", hash}, {"replacement_count", model.at("replacement_count")}, {"arithmetic_order_changed", false}}}};
        if (ReferenceModelSha256(valid) != model.at("source_sha256"))
          throw std::runtime_error("valid provenance rejected");
        for (const auto *field : {"recipe", "source_sha256", "output_sha256", "replacement_count", "arithmetic_order_changed"}) {
          auto changed = valid;
          changed["model_preparation"].erase(field);
          reject(changed);
        }
        const nlohmann::json replacements{
            {"recipe", "unknown"}, {"source_sha256", "unknown"}, {"output_sha256", "altered"}, {"replacement_count", 0}, {"arithmetic_order_changed", true}};
        for (const auto &replacement : replacements.items()) {
          auto changed                                    = valid;
          changed["model_preparation"][replacement.key()] = replacement.value();
          reject(changed);
        }
        auto changed            = valid;
        changed["model_sha256"] = "altered graph";
        reject(changed);
        changed                                = valid;
        changed["model_preparation"]["recipe"] = registry.at("recipes").at(recipe.key() == "tail" ? "rotary" : "tail");
        reject(changed);
        changed                                       = valid;
        const bool front                              = model.at("source_sha256") == registry.at("models").at("camfront").at("source_sha256");
        changed["model_preparation"]["source_sha256"] = registry.at("models").at(front ? "camfront3" : "camfront").at("source_sha256");
        reject(changed);
      }
    }
    std::cout << "PASS: all prepared models accepted; altered and incomplete provenance rejected\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
