#pragma once
// Scene: the static world (ground, arena, obstacles, gates) as oriented boxes.
// Used for collision detection, the headless camera / depth renderer and as the
// "scene hierarchy" the Unreal front-end mirrors into actors.
#include <memory>
#include <string>
#include <vector>

#include "environment.hpp"
#include "math.hpp"
#include "terrain.hpp"

namespace aerosim {

struct SceneObject {
  int id = -1;
  std::string name;
  std::string group;                   // hierarchy path, e.g. "arena/walls" or "track/gate_03"
  std::string kind = "box";            // box | gate_bar | light | marker
  Vec3 center = Vec3::Zero();          // NED
  Vec3 half_extents = Vec3::Constant(0.5);
  Quat q = Quat::Identity();
  Vec3 color = Vec3(0.6, 0.6, 0.6);    // linear RGB 0..1
  double emissive = 0.0;               // 0..; light-emitting (gate LEDs, arena lights)
  bool collidable = true;
  // cached
  Mat3 rot_t = Mat3::Identity();
  double bound_radius = 0.0;
  void update_cache() { rot_t = q.toRotationMatrix().transpose(); bound_radius = half_extents.norm(); }
};

/// Paint on the ground: a flat polygon (north, east) with a colour, drawn on the ground plane or
/// terrain without any thickness, e.g. road asphalt, lane lines, crosswalks, sidewalks. Where
/// paints overlap the higher layer shows. A ray that hits paint reports object id -10 - kind, so
/// segmentation and lidar can tell lane lines from asphalt.
struct GroundPaint {
  std::vector<Eigen::Vector2d> poly;   // vertices in order (north, east)
  Vec3 color = Vec3(0.2, 0.2, 0.2);    // linear RGB
  int kind = 0;                        // 0..89, free for the world to define
  int layer = 0;
  Eigen::Vector2d lo = Eigen::Vector2d::Zero(), hi = Eigen::Vector2d::Zero();
};

inline int paint_object_id(int kind) { return -10 - kind; }

struct RayHit {
  double t = 0.0;
  int paint = -1;                      // index into Scene::paints when the ray hit painted ground
  int object = -1;                     // object id; -1 = ground, -2 = sky, -3 = trees, -4 = water, <= -10 paint
  Surface surface = Surface::Grass;    // terrain surface when object < 0
  Vec3 normal = Vec3::Zero();
  Vec3 point = Vec3::Zero();
};

struct BoxOptions {
  double yaw = 0.0;
  double emissive = 0.0;
  bool collidable = true;
  std::string kind = "box";
};

class Scene {
 public:
  int add_box(const std::string& name, const std::string& group, const Vec3& center, const Vec3& size,
              const Vec3& color, const BoxOptions& opt = {});
  int add_object(SceneObject o);
  void clear() { objects.clear(); }
  /// Sphere (vehicle) against all collidable objects; returns the first hit id or -1.
  int sphere_collision(const Vec3& c, double r) const;
  bool raycast(const Vec3& origin, const Vec3& dir, double max_t, RayHit& hit) const;
  std::vector<std::string> groups() const;
  /// Replace the ground paint (and index it on a grid of `cell` metres).
  void set_paint(std::vector<GroundPaint> paint, double cell = 4.0);
  /// Index of the top paint at a ground point, or -1.
  int paint_at(double north, double east) const;

  std::vector<SceneObject> objects;
  std::vector<GroundPaint> paints;
  bool has_ground = true;                        // flat ground plane at z = 0 (when there is no terrain)
  std::shared_ptr<const Terrain> terrain;        // open-world ground; replaces the plane when set
  Vec3 ground_color = Vec3(0.28, 0.42, 0.22);
  Vec3 ground_color2 = Vec3(0.25, 0.38, 0.20);   // checker tile
  double ground_tile = 2.0;

 private:
  double paint_cell_ = 4.0;
  Eigen::Vector2d paint_lo_ = Eigen::Vector2d::Zero();
  int paint_nx_ = 0, paint_ny_ = 0;
  std::vector<std::vector<int>> paint_grid_;
};

// ----------------------------------------------------------------------------- camera
struct CameraSpec {
  int width = 320, height = 240;
  double hfov_deg = 100.0;
  Vec3 mount_position = Vec3(0.1, 0.0, -0.03);   // body FRD
  double uptilt_deg = 20.0;                     // FPV camera tilt (nose-up positive)
  double max_depth = 100.0;                     // m
  bool cinematic = false;                       // spectator lighting, RGB only
};

struct CameraImage {
  int width = 0, height = 0;
  std::vector<uint8_t> rgb;     // row-major, 3 bytes per pixel
  std::vector<float> depth;     // metres along the optical axis (max_depth where nothing hit)
  std::vector<int> object_id;   // segmentation: object id, -1 ground, -2 sky, -3 trees, -4 water
};

/// CPU ray-caster: an RGB, depth and segmentation camera that needs no GPU, so
/// perception experiments run headless.  Unreal renders the same camera
/// properly in the GUI; this is the reference used by tests and Python.
void render_camera(const Scene& scene, const Weather& weather, const Vec3& body_pos, const Quat& body_q,
                   const CameraSpec& cam, CameraImage& out);
/// Threads the renderer uses for an image this many rows tall (env AEROSIM_RENDER_THREADS, default: cores, max 8).
int render_threads(int rows);

}  // namespace aerosim
