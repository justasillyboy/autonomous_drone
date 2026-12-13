// Test-only native trajectory exporter. Python supplies the production ball SDF.
#include <chrono>
#include <fstream>
#include <iomanip>
#include <memory>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/Server.hh>
#include <gz/sim/ServerConfig.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>

class ContactProbe : public gz::sim::System,
                     public gz::sim::ISystemPreUpdate,
                     public gz::sim::ISystemPostUpdate
{
public:
  explicit ContactProbe(const char *path) : output(path) {
    output << "stamp_s,x,y,z\n" << std::setprecision(15);
  }
  std::ofstream output;
  unsigned samples{0};
  void PreUpdate(const gz::sim::UpdateInfo &,
                 gz::sim::EntityComponentManager &ecm) override
  {
    auto id = ecm.EntityByComponents(gz::sim::components::Model(),
                                    gz::sim::components::Name("source"));
    if (id == gz::sim::kNullEntity) return;
    gz::sim::Link source(gz::sim::Model(id).CanonicalLink(ecm));
    auto rotation = gz::sim::worldPose(source.Entity(), ecm).Rot();
    source.SetLinearVelocity(ecm, rotation.RotateVectorReverse(gz::math::Vector3d(0.01, 0, 0)));
    source.SetAngularVelocity(ecm, gz::math::Vector3d(0, -2 * GZ_PI / 180, 0));
  }
  void PostUpdate(const gz::sim::UpdateInfo &info,
                  const gz::sim::EntityComponentManager &ecm) override
  {
    auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(info.simTime).count();
    if (millis % 34 != 0) return;
    auto id = ecm.EntityByComponents(gz::sim::components::Model(),
                                    gz::sim::components::Name("ball"));
    if (id == gz::sim::kNullEntity) return;
    auto p = gz::sim::worldPose(id, ecm).Pos();
    output << std::chrono::duration<double>(info.simTime).count() << ','
           << p.X() << ',' << p.Y() << ',' << p.Z() << '\n';
    ++samples;
  }
};

int main(int argc, char **argv)
{
  if (argc != 3) return 2;
  gz::sim::ServerConfig config;
  config.SetSdfFile(argv[1]);
  gz::sim::Server server(config);
  auto probe = std::make_shared<ContactProbe>(argv[2]);
  server.AddSystem(probe);
  if (!server.Run(true, 30000, false) || !probe->output || probe->samples < 800) return 1;
  return 0;
}
