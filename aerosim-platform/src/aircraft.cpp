#include "asp/aircraft.hpp"

#include <FGFDMExec.h>
#include <initialization/FGInitialCondition.h>
#include <models/FGAtmosphere.h>
#include <models/FGAuxiliary.h>
#include <models/FGPropagate.h>
#include <models/FGPropulsion.h>
#include <models/atmosphere/FGWinds.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <vector>

#include "asp/log.hpp"

namespace asp {

namespace {
constexpr double kFoot = 0.3048;                    // m
constexpr double kSlugPerFt3 = 515.378818393;       // kg/m3
constexpr double kPsf = 47.88025898;                // Pa
constexpr double kRankine = 1.0 / 1.8;              // K
constexpr double kKnot = 1852.0 / 3600.0;           // m/s
#ifdef _WIN32
constexpr const char* kNowhere = "NUL";
#else
constexpr const char* kNowhere = "/dev/null";
#endif
constexpr double kGroundMargin = 2.0;               // m

// Loading writes JSBSim's one global, the debug level, so aircraft are loaded one at a time.
std::mutex& loading() {
  static std::mutex m;
  return m;
}

// Without this, JSBSim prints a banner for every aircraft, from its constructor.
struct Quiet : JSBSim::FGJSBBase {
  static void set() { debug_lvl = 0; }
};

void need(bool ok, const std::string& what) {
  if (!ok) throw Error(what);
}
}  // namespace

struct Aircraft::Impl {
  JSBSim::FGFDMExec fdm;
  Controls trim;      // where the controls ended up after trimming
  Controls commanded;
  bool grounded = false;

  double get(const char* property) { return fdm.GetPropertyValue(property); }
  void set(const char* property, double value) { fdm.SetPropertyValue(property, value); }
};

Aircraft::Aircraft(const AircraftSpec& spec, const std::string& data) : spec_(spec) {
  const std::lock_guard lock(loading());
  Quiet::set();
  impl_ = std::make_unique<Impl>();
  JSBSim::FGFDMExec& f = impl_->fdm;
  f.SetRootDir(SGPath(data));
  f.SetAircraftPath(SGPath("aircraft"));
  f.SetEnginePath(SGPath("engine"));
  f.SetSystemsPath(SGPath("systems"));
  need(std::filesystem::exists(std::filesystem::path(data) / "aircraft" / spec.model / (spec.model + ".xml")),
       "no aircraft called \"" + spec.model + "\" in " + data);
  need(f.LoadModel(spec.model), "JSBSim could not load the aircraft \"" + spec.model + "\"");
  // Aircraft files can ask for output files of their own. JSBSim creates those even with output disabled, so they go nowhere.
  f.DisableOutput();
  for (int i = 0; f.SetOutputFileName(i, kNowhere); ++i) {
  }
  f.Setdt(1.0 / spec.rate_hz);
  impl_->set("simulation/randomseed", spec.seed);

  const auto ic = f.GetIC();
  ic->SetGeodLatitudeDegIC(spec.lat_deg);
  ic->SetLongitudeDegIC(spec.lon_deg);
  ic->SetAltitudeASLFtIC(spec.alt_m / kFoot);
  ic->SetPsiDegIC(spec.heading_deg);
  ic->SetVtrueKtsIC(spec.airspeed_mps / kKnot);
  impl_->set("fcs/mixture-cmd-norm", 1.0);
  need(f.RunIC(), "JSBSim rejected the starting conditions");
  f.GetPropulsion()->InitRunning(-1);
  try {
    f.DoTrim(1);  // all six axes
  } catch (const std::exception&) {
    throw Error("no steady level flight exists at this height and airspeed");
  }
  impl_->trim = {impl_->get("fcs/elevator-cmd-norm"), impl_->get("fcs/aileron-cmd-norm"), impl_->get("fcs/rudder-cmd-norm"),
                 impl_->get("fcs/throttle-cmd-norm")};
  // Flight in a steady wind is flight in calm air, carried along. So trim in calm air, then move the air and the aircraft together.
  // JSBSim's own SetWindNEDFpsIC is not used: before a speed is set it takes the wind for the airflow, and its sign is the opposite of FGWinds'.
  const JSBSim::FGColumnVector3 wind(spec.wind_mps[0] / kFoot, spec.wind_mps[1] / kFoot, spec.wind_mps[2] / kFoot);
  const auto pose = f.GetPropagate();
  pose->SetInertialVelocity(pose->GetInertialVelocity() + pose->GetTl2i() * wind);
  f.GetWinds()->SetWindNED(wind);
  if (spec.turbulence > 0) {  // also after trimming
    impl_->set("atmosphere/turbulence/milspec/windspeed_at_20ft_AGL-fps", 25.0 * spec.turbulence);
    impl_->set("atmosphere/turbulence/milspec/severity", spec.turbulence);
    f.GetWinds()->SetTurbType(JSBSim::FGWinds::ttMilspec);
  }
  set_controls({});
}

Aircraft::~Aircraft() = default;

void Aircraft::set_controls(const Controls& offsets) {
  const auto put = [this](const char* property, double trim, double offset, double low) {
    const double value = std::clamp(trim + offset, low, 1.0);
    impl_->set(property, value);
    return value;
  };
  const Controls& t = impl_->trim;
  impl_->commanded = {put("fcs/elevator-cmd-norm", t.elevator, offsets.elevator, -1.0),
                      put("fcs/aileron-cmd-norm", t.aileron, offsets.aileron, -1.0),
                      put("fcs/rudder-cmd-norm", t.rudder, offsets.rudder, -1.0),
                      put("fcs/throttle-cmd-norm", t.throttle, offsets.throttle, 0.0)};
}

void Aircraft::step() {
  const double t = static_cast<double>(steps_) / spec_.rate_hz;
  while (next_input_ < spec_.inputs.size() && spec_.inputs[next_input_].t <= t + 1e-9) {
    set_controls(spec_.inputs[next_input_++].controls);
  }
  if (!impl_->fdm.Run()) throw Error("JSBSim stopped the aircraft");
  ++steps_;
  impl_->grounded = impl_->fdm.GetPropagate()->GetDistanceAGL() * kFoot < kGroundMargin;
}

bool Aircraft::ended() const { return impl_->grounded; }

VehicleState Aircraft::state() const {
  JSBSim::FGFDMExec& f = impl_->fdm;
  const auto& pose = *f.GetPropagate();
  const auto& air = *f.GetAuxiliary();
  const auto& sky = *f.GetAtmosphere();
  VehicleState s;
  s.t = static_cast<double>(steps_) / spec_.rate_hz;
  s.lat = pose.GetGeodLatitudeRad();
  s.lon = pose.GetLongitude();
  s.alt = pose.GetGeodeticAltitude() * kFoot;
  s.rx = pose.GetInertialPosition(1) * kFoot;
  s.ry = pose.GetInertialPosition(2) * kFoot;
  s.rz = pose.GetInertialPosition(3) * kFoot;
  s.vx = pose.GetInertialVelocity(1) * kFoot;
  s.vy = pose.GetInertialVelocity(2) * kFoot;
  s.vz = pose.GetInertialVelocity(3) * kFoot;
  const JSBSim::FGQuaternion q = pose.GetQuaternionECI();
  const double sign = q(1) < 0.0 ? -1.0 : 1.0;
  s.qw = sign * q(1);
  s.qx = sign * q(2);
  s.qy = sign * q(3);
  s.qz = sign * q(4);
  s.roll = pose.GetEuler(1);
  s.pitch = pose.GetEuler(2);
  s.yaw = pose.GetEuler(3);
  s.p = pose.GetPQRi(1);
  s.q = pose.GetPQRi(2);
  s.r = pose.GetPQRi(3);
  s.tas = air.GetVt() * kFoot;
  s.mach = air.GetMach();
  s.alpha = air.Getalpha();
  s.beta = air.Getbeta();
  s.rho = sky.GetDensity() * kSlugPerFt3;
  s.pressure = sky.GetPressure() * kPsf;
  s.temperature = sky.GetTemperature() * kRankine;
  const auto& wind = f.GetWinds()->GetTotalWindNED();
  s.wind_n = wind(1) * kFoot;
  s.wind_e = wind(2) * kFoot;
  s.wind_d = wind(3) * kFoot;
  s.elevator = impl_->commanded.elevator;
  s.aileron = impl_->commanded.aileron;
  s.rudder = impl_->commanded.rudder;
  s.throttle = impl_->commanded.throttle;
  s.elevator_pos = impl_->get("fcs/elevator-pos-rad");
  s.aileron_pos = impl_->get("fcs/left-aileron-pos-rad");
  s.rudder_pos = impl_->get("fcs/rudder-pos-rad");
  return s;
}

std::uint64_t aircraft_hash(const std::string& data, const std::string& model) {
  namespace fs = std::filesystem;
  std::vector<fs::path> files;
  for (const char* folder : {"aircraft", "engine", "systems"}) {
    const fs::path where = std::string(folder) == "aircraft" ? fs::path(data) / folder / model : fs::path(data) / folder;
    std::error_code ec;
    for (const auto& f : fs::directory_iterator(where, ec)) {
      if (f.path().extension() == ".xml") files.push_back(f.path());
    }
  }
  std::sort(files.begin(), files.end());
  Fnv hash;
  for (const fs::path& p : files) {
    std::ifstream in(p, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    const std::string name = p.filename().string();
    hash.add({reinterpret_cast<const std::uint8_t*>(name.data()), name.size()});
    hash.add({reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
  }
  return hash.value();
}

}  // namespace asp
