# Ground effect

A rotor close to a surface makes more thrust at the same speed: the surface slows
the wake, so less of the rotor's work goes into pushing air down. Hovering low,
landing, taking off and flying over a pad, a box or a crop canopy all feel it.

## Model

Each physics step the lab casts a ray straight down from every rotor hub
against everything under it: terrain (including slopes and water), the flat
ground of indoor arenas, landing pads and any other scene box. That gives each
rotor its own clear height z, so a drone half over a hay bale, or on a hillside,
has rotors in different amounts of ground effect, which also rolls or pitches it.

Thrust at the same rotor speed is multiplied by a ratio T_IGE / T_OGE:

* `cheeseman_bennett` (default), per rotor, from Cheeseman & Bennett, "The Effect
  of the Ground on a Helicopter Rotor in Forward Flight", ARC R&M 3021 (1955),
  at hover:

  T_IGE / T_OGE = 1 / (1 - (R / 4z)^2)

* `sanchez_cuevas`, the multirotor model of Sanchez-Cuevas, Heredia and Ollero,
  "Characterization of the Aerodynamic Ground Effect and Its Influence in
  Multirotor Control", International Journal of Aerospace Engineering (2017),
  equation 4, which adds the other rotors' and the body's contribution
  (d = spacing to another rotor, b = span to the opposite rotor, K_b about 2 in
  their tests):

  T_IGE / T_OGE = 1 / (1 - (R / 4z)^2 - R^2 z / (d^2 + 4z^2)^1.5 - (R^2 / 2) z / (2d^2 + 4z^2)^1.5 - 2 K_b R^2 z / (b^2 + 4z^2)^1.5)

  The paper writes it for a quadrotor. The lab applies it to any layout by
  giving every other rotor a weight of 1/2 at its own distance, which reproduces
  the quadrotor equation exactly. It reads the subtracted terms as part of the
  denominator, which makes the multirotor ratio larger than the single-rotor one,
  as the paper's measurements show; check the paper before relying on the exact
  numbers from this option.

Settings per vehicle (`"ground_effect"` in its JSON, or `sim.set_ground_effect`
from Python):

| Key | Default | Meaning |
|---|---|---|
| `enabled` | true | `false`, or `"ground_effect": false`, turns it off |
| `model` | `cheeseman_bennett` | or `sanchez_cuevas` |
| `body_coeff` | 2.0 | K_b for `sanchez_cuevas` |
| `gear_height` | rotor radius | m added to the measured clearance. The lab rests a vehicle with its origin on the ground, so this puts the rotors where the real landing gear holds them |
| `min_height_ratio` | 0.5 | z is never taken below this many rotor radii (both models blow up at z = R/4) |
| `max_ratio` | 1.6 | upper limit on the ratio |

Gear heights in the shipped vehicles are estimates: X500 0.20 m, AIGP Archer
0.05 m, racer5 0.04 m, ag sprayer 0.55 m. `sim.ground_effect(i)` returns each
rotor's clearance and ratio.

Range: rays look 4 rotor diameters down; beyond that the ratio is within 0.1 % of 1.

## What it does to flight

* Hovering 0.25 m off the floor, the AIGP drone needs about 0.4 % less rotor speed
  than at 5 m (ratio 1.008). With its rotors half a rotor radius off a surface a
  drone gets 33 % more thrust, which is why landing drones float.
* Controllers have to wind their thrust down to land. The lab's position controller
  does; a learned policy has to learn it.

## Limits

* Hover-based: no forward-speed correction (the effect fades as the drone moves
  faster than about twice the induced velocity). A forward-flight term like
  Cheeseman-Bennett's full form is not included.
* Thrust only: rotor torque and power are left as they are at the same speed, so
  battery draw does not drop in ground effect.
* Straight-down rays: a tilted drone still measures to the surface directly below
  each hub, not along its rotor axis.
* Every surface counts as solid, including the farm's leaf canopy and gate bars,
  which in reality give a weaker, porous effect.
* No ceiling effect and no wall effect, both of which pull a drone toward the surface.
* Not checked against flight logs. The flightsim comparison tests run with
  ground effect off.
