"""Optional ROS 2 wrapper. Each message on /grip_intent runs one grasp trial."""
import json
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String
from sim import run_trial

class GraspNode(Node):
    def __init__(self):
        super().__init__("shared_grasp")
        self.declare_parameter("object", "box")
        self.declare_parameter("mode", "vision_touch")
        self.declare_parameter("mass", 0.25)
        self.pub = self.create_publisher(String, "grasp_result", 10)
        self.create_subscription(Float32, "grip_intent", self.on_intent, 10)

    def on_intent(self, msg):
        value = lambda n: self.get_parameter(n).value
        force = float(msg.data)
        result = run_trial(value("object"), value("mode"), value("mass"), lambda t: force)
        self.pub.publish(String(data=json.dumps(result)))

def main():
    rclpy.init()
    rclpy.spin(GraspNode())

if __name__ == "__main__":
    main()
