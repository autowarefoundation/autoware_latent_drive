"""A node that only holds the parameters it is given, as demo_nodes_cpp's parameter_blackboard does.

The diffusion planner's launch starts parameter_blackboard as /planning/scenario_planning/velocity_smoother so
that the nodes reading that node's max_velocity find it without the rule-based velocity smoother; the
Autoware images do not ship demo_nodes_cpp.
"""

import rclpy
from rclpy.node import Node


def main() -> None:
    rclpy.init()
    node = Node("param_holder", allow_undeclared_parameters=True,
                automatically_declare_parameters_from_overrides=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
