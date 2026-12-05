"""Named, stamped model poses compatible with ros_gz_bridge's TFMessage conversion."""

GROUND_TRUTH_TOPIC = "/sim/ground_truth"


def pose_publisher_sdf() -> str:
    """Attach to each top-level dynamic model; positions are relative to the world.

    SceneBroadcaster puts names in Pose.name, which the Jazzy TF bridge does not use.
    PosePublisher also fills each pose's frame_id, child_frame_id and timestamp header.
    """
    return f"""<plugin filename="gz-sim-pose-publisher-system"
      name="gz::sim::systems::PosePublisher">
      <publish_model_pose>true</publish_model_pose>
      <publish_nested_model_pose>false</publish_nested_model_pose>
      <publish_link_pose>false</publish_link_pose>
      <publish_visual_pose>false</publish_visual_pose>
      <publish_collision_pose>false</publish_collision_pose>
      <publish_sensor_pose>false</publish_sensor_pose>
      <use_pose_vector_msg>true</use_pose_vector_msg>
      <update_frequency>30</update_frequency>
      <topic>{GROUND_TRUTH_TOPIC}</topic>
    </plugin>"""
