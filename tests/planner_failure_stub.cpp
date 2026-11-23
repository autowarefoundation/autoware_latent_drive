#include "engine_builder.hpp"
#include "planner.hpp"

namespace model::planner {

// Exercise production CLI failure handling without an accelerator SDK.
class FailurePlanner final : public Planner {
  std::vector<float> video_ = std::vector<float>(kVideoNumel, 0.f);
  int                fail_after_, calls_ = 0;

 public:
  explicit FailurePlanner(int fail_after) : fail_after_(fail_after) {}
  common::Trajectory Forward(const float *, const std::vector<float> &status) override {
    return ForwardPrepared(status);
  }
  float             *VideoInput() override { return video_.data(); }
  common::Trajectory ForwardPrepared(const std::vector<float> &) override {
    if (fail_after_ >= 0 && calls_++ >= fail_after_) return {};
    return common::Trajectory(40);
  }
  int         NumWaypoints() const override { return 40; }
  int         NumViews() const override { return 1; }
  std::size_t VideoNumel() const override { return video_.size(); }
  int         StatusDim() const override { return 16; }
  int         NumRoutePoints() const override { return 6; }
};

std::shared_ptr<Planner> CreatePlanner(const std::string &path) {
  return std::make_shared<FailurePlanner>(path == "fail-warmup" ? 0 : path == "fail-sample" ? 10
                                                                                            : -1);
}

bool      BuildEngine(const BuildParams &) { return false; }
Precision GetPrecision(const std::string &precision) { return precision == "fp32" ? kFP32 : kFP16; }

}  // namespace model::planner
