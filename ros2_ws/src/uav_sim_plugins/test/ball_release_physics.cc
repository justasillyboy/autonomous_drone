// Real Gazebo physics, no ROS, renderer, network, or learning model required.
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/Server.hh>
#include <gz/sim/ServerConfig.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>

class Probe : public gz::sim::System,
              public gz::sim::ISystemPreUpdate,
              public gz::sim::ISystemPostUpdate
{
public:
  explicit Probe(bool rotate) : rotating(rotate) {}
  bool rotating;
  bool sampled{false};
  gz::math::Vector3d actual;
  void PreUpdate(const gz::sim::UpdateInfo &info,
                 gz::sim::EntityComponentManager &ecm) override
  {
    auto id = ecm.EntityByComponents(gz::sim::components::Model(),
                                    gz::sim::components::Name("source"));
    if (id == gz::sim::kNullEntity) return;
    gz::sim::Link source(gz::sim::Model(id).CanonicalLink(ecm));
    // The parent changes course after release: the ball must not follow it.
    bool initial = info.simTime < std::chrono::milliseconds(50);
    auto worldVelocity = initial ? gz::math::Vector3d(1, -0.4, 0.2)
                                 : gz::math::Vector3d(-3, 2, -1);
    auto rotation = gz::sim::worldPose(source.Entity(), ecm).Rot();
    source.SetLinearVelocity(ecm, rotation.RotateVectorReverse(worldVelocity));
    source.SetAngularVelocity(ecm, gz::math::Vector3d(0, 0, rotating && initial ? 1 : 0));
  }
  void PostUpdate(const gz::sim::UpdateInfo &info,
                  const gz::sim::EntityComponentManager &ecm) override
  {
    if (info.simTime < std::chrono::milliseconds(600)) return;
    auto id = ecm.EntityByComponents(gz::sim::components::Model(),
                                    gz::sim::components::Name("ball"));
    if (id == gz::sim::kNullEntity) return;
    actual = gz::sim::worldPose(id, ecm).Pos();
    sampled = true;
  }
};

int main(int argc, char **argv)
{
  bool rotating = argc > 1 && std::string(argv[1]) == "1";
  gz::sim::ServerConfig config;
  config.SetSdfString(R"(
<sdf version='1.9'><world name='release_test'>
  <gravity>0 0 -9.81</gravity>
  <physics name='step' type='ignored'><max_step_size>0.001</max_step_size>
    <real_time_factor>0</real_time_factor></physics>
  <plugin filename='gz-sim-physics-system' name='gz::sim::systems::Physics'/>
  <model name='source'><pose>0 0 3.65 0 0 0.7</pose><link name='base_link'>
    <gravity>false</gravity><inertial><mass>1</mass><inertia>
      <ixx>1</ixx><iyy>1</iyy><izz>1</izz></inertia></inertial></link></model>
  <model name='ball'><pose>2 3 3.5 0.2 -0.3 1.1</pose><link name='link'>
    <inertial><mass>0.057</mass><inertia><ixx>0.0000256</ixx>
      <iyy>0.0000256</iyy><izz>0.0000256</izz></inertia></inertial>
    <collision name='sphere'><geometry><sphere><radius>0.0335</radius></sphere>
      </geometry></collision></link>
    <plugin filename='uav-ball-release-system' name='uav_sim::BallRelease'>
      <source_model>source</source_model></plugin>
  </model>
</world></sdf>)");
  gz::sim::Server server(config);
  auto probe = std::make_shared<Probe>(rotating);
  server.AddSystem(probe);
  if (!server.Run(true, 600, false) || !probe->sampled) return 2;
  const double t = 0.6;
  // omega cross (ball-origin minus source-origin) = (-3, 2, 0).
  gz::math::Vector3d velocity = rotating ? gz::math::Vector3d(-2, 1.6, 0.2)
                                        : gz::math::Vector3d(1, -0.4, 0.2);
  auto expected = gz::math::Vector3d(2, 3, 3.5) + velocity * t
                  + gz::math::Vector3d(0, 0, -0.5 * 9.81 * t * t);
  auto error = probe->actual.Distance(expected);
  std::cout << "rotating=" << rotating << " actual=" << probe->actual
            << " expected=" << expected << " error_m=" << error << std::endl;
  return std::isfinite(error) && error < 0.02 ? 0 : 1;
}
