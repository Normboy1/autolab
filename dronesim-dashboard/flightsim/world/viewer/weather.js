// Visual weather for Alpine Range. All motion is driven by the simulation clock.
// No wind, visibility or vehicle state is sent back to the simulation.
import * as T from "three";

const presets = {
  dusk: { fog:0x273a50, density:.0039, haze:0, tint:0xffffff, sun:0xff4326, power:1.7 },
  rain: { fog:0x394e67, density:.009, haze:.33, tint:0xa8cbff, sun:0xff6050, power:.92 },
  fog:  { fog:0x78889d, density:.028, haze:.96, tint:0xf0f3ff, sun:0xffb994, power:.51 },
  night:{ fog:0x101d35, density:.0048, haze:.12, tint:0x3859a0, sun:0x73b8ff, power:.86 },
};

// Both endpoints of a drop wrap together in a camera-centred volume. The
// positions stay fixed in the world as the camera moves through the rain.
function rainfall() {
  const seeds = new Float32Array(17500 * 6);
  for (let i=0; i<seeds.length; i+=6) {
    for (let axis=0; axis<3; axis++) seeds[i+axis] = seeds[i+axis+3] = Math.random() * 16;
  }
  const geom = new T.BufferGeometry();
  geom.setAttribute("position", new T.BufferAttribute(seeds,3));
  const material = new T.ShaderMaterial({
    transparent:true, depthWrite:false, blending:T.AdditiveBlending,
    uniforms:{ drift:{ value:new T.Vector3() }, velocity:{ value:new T.Vector3() } },
    vertexShader:`
      #include <common>
      #include <logdepthbuf_pars_vertex>
      uniform vec3 drift, velocity;
      varying float strength;
      void main() {
        vec3 delta = mod(position + drift - cameraPosition + 8., 16.) - 8.;
        float d = length(delta);
        float end = float(gl_VertexID % 2);
        vec3 p = cameraPosition + delta + velocity * end * (.005 + position.x * .00055);
        strength = (.13 + .2 * end) * smoothstep(.5,2.,d) * (1.-smoothstep(3.,8.,d));
        strength *= smoothstep(.0,.05,p.y);
        gl_Position = projectionMatrix * viewMatrix * vec4(p,1.);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader:`
      #include <logdepthbuf_pars_fragment>
      varying float strength;
      void main() {
        #include <logdepthbuf_fragment>
        gl_FragColor = vec4(.64,.8,1.,strength);
      }`
  });
  const drops = new T.LineSegments(geom, material);
  drops.frustumCulled = false;
  return drops;
}

// A thin layer of standing water over the apron. Sample the same panorama as
// the sky dome using the reflected view direction. Fade ripples at a distance.
function puddles(sky) {
  const material = new T.ShaderMaterial({
    uniforms:{ sky:{ value:sky }, time:{ value:0 } },
    transparent:true, depthWrite:false,
    vertexShader:`
      #include <common>
      #include <logdepthbuf_pars_vertex>
      varying vec3 point;
      void main() {
        point = (modelMatrix * vec4(position,1.)).xyz;
        gl_Position = projectionMatrix * viewMatrix * vec4(point,1.);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader:`
      #include <logdepthbuf_pars_fragment>
      uniform float time;
      uniform sampler2D sky;
      varying vec3 point;
      float hash(vec2 p) {
        vec3 q = fract(p.xyx * vec3(.1031,.103,.0973));
        q += dot(q, q.yzx + 33.33);
        return fract((q.x + q.y) * q.z);
      }
      void main() {
        #include <logdepthbuf_fragment>
        vec3 eye = point - cameraPosition;
        vec3 d = normalize(eye);
        vec2 cell = point.xz * 7.;
        float seed = hash(floor(cell));
        float age = fract(time * 2.3 + seed * 9.);
        vec2 uv = fract(cell) - .5 + .28*(vec2(seed,fract(seed*74.))-.5);
        float ring = length(uv) - age * .26;
        float ripple = (1.-smoothstep(.008,.025,abs(ring))) * (1.-age);
        ripple *= (1.-smoothstep(1.,4.,length(eye))) * step(.48,seed);
        float grain = hash(floor(point.xz*220.))-.5;
        vec2 st = vec2(atan(d.z,-d.x)/3.141593+.074, .90-asin(-d.y)/.88);
        vec3 reflected = texture2D(sky, st + grain*.042 + ripple*uv).rgb;
        float fresnel = pow(1.-abs(d.y),3.);
        vec3 water = reflected*vec3(.5,.7,1.) + ripple*.19 + vec3(.005,.009,.014);
        gl_FragColor = vec4(water,(.22+.42*fresnel+grain*.18+ripple*.15)*(1.-smoothstep(12.,48.,length(eye))));
        #include <colorspace_fragment>
      }`
  });
  const sheet = new T.Mesh(new T.PlaneGeometry(84,78),material);
  sheet.rotation.x = -Math.PI/2;
  sheet.position.set(0,.027,-15);
  return sheet;
}

export function alpineWeather(scene, dome, sun, key, rim, initial) {
  const haze = { value:0 };
  dome.material.onBeforeCompile = shader => {
    shader.uniforms.haze = haze;
    shader.uniforms.mist = { value:scene.fog.color };
    shader.fragmentShader = "uniform float haze; uniform vec3 mist;\n" + shader.fragmentShader.replace(
      "#include <color_fragment>", `#include <color_fragment>
      diffuseColor.rgb = mix(diffuseColor.rgb, mist, haze * (1. - .85 * smoothstep(.1,1.,vMapUv.y)));`);
  };
  const selector = document.getElementById("weather");
  selector.parentElement.classList.remove("hidden");
  selector.value = Object.hasOwn(presets,initial) ? initial : "dusk";
  let drops, water, lastTime;
  function apply() {
    const mode = selector.value, p = presets[mode];
    const button = selector.parentElement;
    button.title = "Visual weather · " + selector.selectedOptions[0].text;
    button.classList.toggle("active",mode !== "dusk");
    if (mode === "rain" && !drops) {
      drops = rainfall();
      water = puddles(dome.material.map);
      scene.add(drops,water);
    }
    scene.fog.color.setHex(p.fog);
    dome.material.color.setHex(p.tint);
    haze.value = p.haze;
    sun.color.setHex(p.sun);
    sun.intensity = p.power;
    key.intensity = mode === "night" ? .54 : 1.45;
    rim.intensity = mode === "night" ? 1.35 : .75;
    scene.environmentIntensity = mode === "night" ? .17 : .32;
  }
  selector.onchange = apply;
  apply();
  return (state, map) => {
    const mode = selector.value;
    // Keep map picking legible at any zoom.
    scene.fog.density = map ? 0 : presets[mode].density;
    if (!drops || !state) return;
    drops.visible = water.visible = !map && mode === "rain";
    const {t,wind} = state;
    const {drift,velocity} = drops.material.uniforms;
    velocity.value.set(wind[1], -8, -wind[0]);
    drift.value.addScaledVector(velocity.value,t-(lastTime ?? t));
    for (const axis of ["x","y","z"]) drift.value[axis] %= 16;
    lastTime = t;
    water.material.uniforms.time.value = t;
  };
}
