// Apply the releasing body's velocity once; subsequent motion belongs to physics.
#include <memory>
#include <string>
#include <gz/common/Console.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/LinearVelocityCmd.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <sdf/Element.hh>

namespace uav_sim
{
class BallRelease : public gz::sim::System,
                    public gz::sim::ISystemConfigure,
                    public gz::sim::ISystemPreUpdate
{
  enum class Stage { FindSource, ReadVelocity, RemoveCommand, Done };
  Stage stage{Stage::FindSource};
  gz::sim::Link ball;
  gz::sim::Link source;
  std::string sourceName;
  bool missingReported{false};

public:
  void Configure(const gz::sim::Entity &entity,
                 const std::shared_ptr<const sdf::Element> &sdf,
                 gz::sim::EntityComponentManager &ecm,
                 gz::sim::EventManager &) override
  {
    ball = gz::sim::Link(gz::sim::Model(entity).CanonicalLink(ecm));
    if (!ball.Valid(ecm) || !sdf->HasElement("source_model"))
    {
      gzerr << "BallRelease requires a ball model and source_model" << std::endl;
      stage = Stage::Done;
      return;
    }
    sourceName = sdf->Get<std::string>("source_model");
  }

  void PreUpdate(const gz::sim::UpdateInfo &info,
                 gz::sim::EntityComponentManager &ecm) override
  {
    if (info.paused || stage == Stage::Done) return;
    if (stage == Stage::RemoveCommand)
    {
      // Physics zeros but retains LinearVelocityCmd after consuming it. Leaving
      // it present would command zero every step and cancel ballistic motion.
      ecm.RemoveComponent<gz::sim::components::LinearVelocityCmd>(ball.Entity());
      stage = Stage::Done;
      return;
    }
    if (stage == Stage::FindSource)
    {
      auto id = ecm.EntityByComponents(gz::sim::components::Model(),
                                      gz::sim::components::Name(sourceName));
      if (id == gz::sim::kNullEntity)
      {
        if (!missingReported)
          gzerr << "BallRelease source model not found: " << sourceName << std::endl;
        missingReported = true;
        return;
      }
      source = gz::sim::Link(gz::sim::Model(id).CanonicalLink(ecm));
      if (!source.Valid(ecm)) return;
      source.EnableVelocityChecks(ecm);
      // Allow physics to populate actual link velocities before sampling them.
      stage = Stage::ReadVelocity;
      return;
    }
    auto sourcePose = gz::sim::worldPose(source.Entity(), ecm);
    auto ballPose = gz::sim::worldPose(ball.Entity(), ecm);
    auto offset = sourcePose.Rot().RotateVectorReverse(ballPose.Pos() - sourcePose.Pos());
    auto worldVelocity = source.WorldLinearVelocity(ecm, offset);
    if (!worldVelocity) return;
    ball.SetLinearVelocity(ecm, ballPose.Rot().RotateVectorReverse(*worldVelocity));
    stage = Stage::RemoveCommand;
    gzmsg << "BallRelease inherited world velocity " << *worldVelocity << std::endl;
  }
};
}  // namespace uav_sim

GZ_ADD_PLUGIN(uav_sim::BallRelease, gz::sim::System,
              uav_sim::BallRelease::ISystemConfigure,
              uav_sim::BallRelease::ISystemPreUpdate)
