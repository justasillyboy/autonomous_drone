# Release stability on unknown surfaces

The owner requested project completion and clarified on 6 November that the floor may be any material. The corrected ball plant exposes inherited horizontal UAV motion. Two retained development missions score50/200; the full Pi flight-stack mission completes all five releases and the helipad landing, but its balls keep rolling. Recorded releases also show commanded and actual velocity with opposite signs during manoeuvres. The existing impact calculation uses PID output, and raw camera centring ignores attitude.

The correction will settle the UAV before releasing at stationary targets, using fresh measured velocity and synchronized attitude. This follows the existing approved mission architecture; execute inline on the current branch as the continuation does. Defaults retain the legacy golden path. Spatial mission mode enables the corrected stationary-target path, unless explicitly overridden in YAML. Moving finals F2 keeps its existing predictive path and remains a separate acceptance item.

## Approach and limits

Changing floor friction to make recorded misses disappear would assume a material the owner has not supplied. Changing the referee to score a crossing instead of rest would change the metric. Instead, reduce motion at release, correct camera rays into the level heading frame, brake while aligned and require continuously observed stability. Keep the inherited-velocity plant, contact parameters, referee and failed attempts intact. The builder chooses the numerical bounds below as declared engineering assumptions; they are not measured physical-flight tolerances.

Initial bounds: horizontal measured speed0.01m/s, vertical0.05m/s, angular-rate norm2deg/s, stability0.5s and sensor/sample age0.2s. The horizontal/angular bounds reduce initial motion at the release point rather than relying on rolling resistance. Validate the existing0.6 ball restitution on flat surfaces spanning friction0/0.2/1 and restitution0/0.5/1. This is a bounded sensitivity study, not a guarantee for every real material, slope, irregular surface, wind condition or ball.

## Data and geometry

Retain stamped three-axis FC body velocity, plus the actual IMU sample timestamp and yaw rate. Select the most recent velocity at or before the camera stamp; use the nearest IMU sample only within the declared age bound. Reject missing, stale, future velocity and nonfinite data for the corrected release path.

All coordinate conversions stay in `uav_core.frames`: camera ray in FRD is `(-dy/f, dx/f, 1)`, transformed to the level heading frame by pitch/roll. Intersect with the horizontal target plane. Convert the resulting ground point to virtual level-camera pixels before the tracking EMA/PID. Transform the measured velocity to the same level frame. Predicted impact uses actual velocity and ballistic fall time, with the forward/image-y sign derived from this frame conversion. Keep raw detection coordinates for association and the existing scored-exclusion bookkeeping.

Aligned stationary targets command zero horizontal velocity while settling. Release requires safe altitude, valid unclipped geometry, the existing attitude/radial/cooldown gates, fresh measurements and continuous stability. Loss of a target/data, target switch or a sampling gap longer than0.2s clears the stability timer. Missing measurements hold without fabricating zero velocity. Timers use capture seconds, not frame counts.

## Acceptance

Tests must first expose incorrect release behaviour, then verify frame signs, attitude projection, stamped sensor selection, fail-closed data handling, braking and continuous stability/reset. Legacy goldens and moving-F2 behaviour stay unchanged. Run full Python/lint/import checks, actual ROS tests and native contact sensitivity cases. Review the correction independently, deploy an isolated Pi overlay and run separate development missions before declaring a new fixed HIL/MC cohort. No training on laptop/Pi, physical actuation, host package/service changes, publication or push is authorized by this correction.
