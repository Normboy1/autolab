// World coordinates in Three.js are east, up, south. Telemetry is north, east, down.
function createFlightView(T, canvas, data, redraw) {
  const V=(...v)=>new T.Vector3(...v);
  const ned=([n,e,d])=>V(e,-d,-n);
  const attitude=([w,x,y,z])=>new T.Quaternion(y,-z,-x,w);
  const {terrain:g,frames}=data;
  const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false});
  renderer.setPixelRatio(Math.min(1.65,window.devicePixelRatio));
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(48,1,.18,18000);
  scene.fog=new T.FogExp2(0xb0c5d4,.00043);
  const sun=new T.DirectionalLight(0xffdaaa,2.75);
  sun.position.set(-2400,1250,-2350);
  scene.add(sun,new T.HemisphereLight(0xd5ecff,0x727882,1.55));
  const sunDir=sun.position.clone().normalize();
  const sky=new T.Mesh(new T.SphereGeometry(11500,40,20),new T.ShaderMaterial({
    side:T.BackSide,depthWrite:false,uniforms:{sun:{value:sunDir}},
    vertexShader:'varying vec3 ray;void main(){ray=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader:`
      uniform vec3 sun;
      varying vec3 ray;
      float hash(vec2 p){return fract(sin(dot(p,vec2(41.7,289.1)))*43758.5453);}
      float noise(vec2 p){
        vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
        return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
      }
      void main(){
        vec3 v=normalize(ray);float a=max(v.y,0.);
        float glow=max(0.,dot(v,sun));
        vec3 sky=mix(vec3(.50,.62,.70),vec3(.028,.13,.29),1.-exp(-3.7*a));
        sky+=vec3(1.,.51,.17)*(.26*pow(glow,5.)+1.5*pow(glow,160.)+6.*pow(glow,1900.));
        vec2 p=v.xz*2.8/(a+.12);
        float n=.58*noise(p)+.26*noise(2.2*p)+.11*noise(4.8*p)+.05*noise(11.*p);
        sky=mix(sky,vec3(.85,.78,.73)*(.71+.27*glow),smoothstep(.48,.77,n)*smoothstep(0.,.17,a));
        gl_FragColor=vec4(sky,1.);
        #include <colorspace_fragment>
      }`
  }));
  scene.add(sky);
  let seed=788;
  const rand=()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296;};
  const n=g.count, cell=g.size/(n-1);
  const palette=[0x739554,0xb1ab65,0x315d49,0x786b61,0xcdced5,0x26526e,0xb6a26a,0x575a5d,0x606a70,0x575d5c,0x80583e];
  const field=[0x8c9754,0xd0ba75,0x64834b,0x926541,0x97a647];
  const positions=[],colors=[],indices=[],trees=[];
  for(let i=0;i<g.elevation.length;i++){
    const row=Math.floor(i/n),col=i%n,x=col*cell-g.size/2,z=g.size/2-row*cell;
    const type=g.surface[i],height=g.elevation[i];
    positions.push(x,height,z);
    const color=new T.Color(type===1?field[g.variant[i]%5]:palette[type]);
    color.multiplyScalar(.65+.32*rand()+.12*Math.sin(row*.093)*Math.cos(col*.071));
    colors.push(color.r,color.g,color.b);
    if(row<n-1&&col<n-1){
      indices.push(i,i+1,i+n,i+n,i+1,i+n+1);
      if(type===2)trees.push([x+cell*rand(),height-3,z-cell*rand(),9+rand()*13]);
    }
  }
  const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.Float32BufferAttribute(positions,3));
  geo.setAttribute('color',new T.Float32BufferAttribute(colors,3));
  geo.setIndex(indices);geo.computeVertexNormals();
  // A tileable ground texture adds small-scale detail between terrain samples.
  const texels=new Uint8Array(512*512*4);
  for(let i=0;i<texels.length;i+=4){
    const k=196+rand()*59;
    texels.set([k,k,k,255],i);
  }
  const soil=new T.DataTexture(texels,512,512);
  soil.wrapS=soil.wrapT=T.RepeatWrapping;
  soil.generateMipmaps=true;soil.minFilter=T.LinearMipMapLinearFilter;
  soil.magFilter=T.LinearFilter;soil.needsUpdate=true;
  const coords=[];
  for(let i=0;i<positions.length;i+=3)coords.push(positions[i]/214,positions[i+2]/214);
  geo.setAttribute('uv',new T.Float32BufferAttribute(coords,2));
  scene.add(new T.Mesh(geo,new T.MeshLambertMaterial({vertexColors:true,map:soil})));
  // Distant scenery outside the physics grid gives the valley a continuous skyline.
  const backdrop=[],faces=[];
  const edge=(i,k)=>{
    const a=2*Math.PI*i/256;
    const radius=g.size*.5/Math.max(Math.abs(Math.cos(a)),Math.abs(Math.sin(a)));
    const j=Math.min(n-1,Math.max(0,Math.round((radius*Math.cos(a)+g.size*.5)/cell)));
    const l=Math.min(n-1,Math.max(0,Math.round((radius*Math.sin(a)+g.size*.5)/cell)));
    const peak=380+155*Math.sin(a*12+k*.4)+73*Math.sin(a*26)+34*Math.cos(a*55);
    const alt=k===0?g.elevation[l*n+j]-6:peak*(k===1?.27:k===2?1:1.4);
    return [(radius+870*k)*Math.cos(a),alt,-(radius+870*k)*Math.sin(a)];
  };
  for(let k=0;k<=3;k++)for(let i=0;i<=256;i++){
    backdrop.push(...edge(i,k));
    const a=k*257+i;
    if(k<3&&i<256)faces.push(a,a+257,a+1,a+257,a+258,a+1);
  }
  const distant=new T.BufferGeometry();
  distant.setAttribute('position',new T.Float32BufferAttribute(backdrop,3));distant.setIndex(faces);
  distant.computeVertexNormals();
  scene.add(new T.Mesh(distant,new T.MeshLambertMaterial({color:0x475e6d,side:T.DoubleSide,flatShading:true})));
  const matrix=new T.Matrix4(), identity=new T.Quaternion();
  const forest=new T.InstancedMesh(new T.ConeGeometry(1,1,5),new T.MeshLambertMaterial(),trees.length);
  trees.forEach(([x,y,z,h],i)=>{
    forest.setMatrixAt(i,matrix.compose(V(x,y+h*.5,z),identity,V(h*.44,h,h*.44)));
    forest.setColorAt(i,new T.Color(0x315941).multiplyScalar(.46+rand()*.74));
  });
  scene.add(forest);
  const structures=new T.InstancedMesh(new T.BoxGeometry(1,1,1),new T.MeshLambertMaterial(),data.structures.length);
  data.structures.forEach((o,i)=>{
    const [l,w,h]=o.size;
    structures.setMatrixAt(i,matrix.compose(ned(o.center),attitude(o.q),V(w,h,l)));
    structures.setColorAt(i,new T.Color(...o.rgb).multiplyScalar(.67));
  });
  scene.add(structures);
  const lake=new T.Mesh(new T.PlaneGeometry(g.size,g.size),new T.MeshPhongMaterial({
    color:0x185474,shininess:96,specular:0xffdfbd,emissive:0x061929,
    onBeforeCompile:shader=>{
      shader.fragmentShader=shader.fragmentShader.replace('#include <normal_fragment_maps>',
        'normal=normalize(normal+0.032*vec3(sin(vViewPosition.x*.65+sin(vViewPosition.z)),cos(vViewPosition.x+vViewPosition.z*.72),0.));');
    }
  }));
  lake.rotation.x=-Math.PI*.5;lake.position.y=g.water;scene.add(lake);

  // Original display mesh. The body stations and planform are illustrative,
  // independent of both the collision hull and the Aerosonde coefficients.
  const ship=new T.Group();scene.add(ship);
  const finish=(color,metal=.29,rough=.54)=>new T.MeshStandardMaterial({
    color,metalness:metal,roughness:rough,side:T.DoubleSide,flatShading:true
  });
  const gunmetal=finish(0x48596c),shell=finish(0x778596),wing=finish(0x5a697a),trim=finish(0x213043);
  const line=finish(0xa1aeb3),dark=finish(0x0e1723),black=finish(0x070d18,.05,.82);
  const amber=finish(0xe9903a), redTip=new T.MeshBasicMaterial({color:0xff5642}),greenTip=new T.MeshBasicMaterial({color:0x48ffbe});
  function mesh(geometry,mat){
    const part=new T.Mesh(geometry,mat);ship.add(part);return part;
  }
  function polygon(points,mat){
    const vertices=[];
    for(let i=1;i<points.length-1;i++)vertices.push(...points[0],...points[i],...points[i+1]);
    const face=new T.BufferGeometry();
    face.setAttribute('position',new T.Float32BufferAttribute(vertices,3));face.computeVertexNormals();mesh(face,mat);
  }
  function beam(a,b,width,mat){
    const from=V(...a),to=V(...b),dir=to.clone().sub(from);
    const part=mesh(new T.CylinderGeometry(width,width,dir.length(),5),mat);
    part.position.copy(from).lerp(to,.5);part.quaternion.setFromUnitVectors(V(0,1,0),dir.normalize());
  }
  const loft=[
    [-6.5,.05,.06,.04],[-5.3,.47,.36,.23],[-3.5,.81,.61,.48],
    [-2.05,1.06,.84,.65],[-.3,1.17,.94,.77],[1.6,1.04,.76,.7],[3.55,.76,.56,.55],[4.62,.52,.46,.44]
  ];
  function section([z,w,u,d]){
    return [[0,u,z],[w*.59,u*.82,z],[w,u*.14,z],[w*.84,-d*.73,z],[w*.39,-d,z],
            [-w*.39,-d,z],[-w*.84,-d*.73,z],[-w,u*.14,z],[-w*.59,u*.82,z]];
  }
  const rings=loft.map(section);
  for(let i=1;i<rings.length;i++)for(let j=0;j<9;j++){
    const k=(j+1)%9;
    polygon([rings[i-1][j],rings[i-1][k],rings[i][k],rings[i][j]],
      [0,8].includes(j)?shell:[1,7].includes(j)?wing:gunmetal);
  }
  polygon(rings.at(-1),trim);polygon(rings[0],dark);
  for(const s of [-1,1]){
    const poly=(p,m)=>polygon(p.map(([x,y,z])=>[s*x,y,z]),m);
    const leading=[.55,.21,-3.26],tip=[5.72,.14,1.05],end=[5.65,.135,1.89],root=[.61,.12,3.42];
    const fold=[1.47,.39,.22];
    poly([leading,tip,fold],shell);poly([fold,tip,end,root],wing);
    poly([leading,fold,root],gunmetal);
    poly([leading,tip,[5.72,.04,1.05],[.62,-.09,-3.18]],trim);
    poly([root,end,[5.65,.02,1.89],[.64,-.14,3.42]],dark);
    poly([[.62,-.09,-3.18],[5.72,.04,1.05],[5.65,.02,1.89],[.64,-.14,3.42]],gunmetal);
    poly([[1.64,.22,2.54],[5.2,.18,1.43],[5.2,.17,2.0],[1.6,.18,3.1]],gunmetal);
    poly([[5.16,.211,.64],[5.46,.195,.88],[5.42,.19,1.95],[5.13,.21,2.035]],trim);
    poly([[5.34,.216,.816],[5.41,.214,.877],[5.37,.212,1.951],[5.3,.214,1.98]],amber);
    beam([s*5.7,.143,1.05],[s*5.66,.138,1.61],.045,s<0?redTip:greenTip);
    beam([s*1.58,.275,2.51],[s*5.12,.198,1.436],.018,trim);
    // Paired inlets, canted tail fins and elevons.
    poly([[.79,.09,-3.12],[1.37,.06,-2.08],[1.27,-.49,-2.16],[.68,-.46,-2.97]],black);
    poly([[1.37,.06,-2.08],[1.52,.01,.92],[1.15,-.51,1.76],[1.27,-.49,-2.16]],trim);
    poly([[.79,.09,-3.12],[1.37,.06,-2.08],[1.81,.28,-.5],[.79,.49,-1.27]],shell);
    poly([[.67,.32,1.44],[1.77,2.24,3.62],[1.82,2.23,4.48],[1.04,.27,4.35]],wing);
    poly([[1.59,1.91,3.27],[1.77,2.25,3.62],[1.82,2.24,4.51],[1.7,1.91,4.48]],trim);
    beam([s*.67,.32,1.44],[s*1.77,2.24,3.62],.025,line);
    beam([s*1.77,2.24,3.62],[s*1.82,2.23,4.48],.046,amber);
    poly([[.79,.09,2.25],[2.71,.06,4.27],[2.55,.07,4.81],[.59,.11,4.21]],gunmetal);
    poly([[.55,.47,3.1],[.73,.243,4.4],[1.09,.22,4.13],[1.23,.18,2.7]],trim);
    for(let j=0;j<5;j++){
      const z=.4+j*.17;
      beam([s*.21,.913-j*.018,z],[s*.51,.809-j*.018,z+.09],.028,dark);
    }
    for(let j=0;j<3;j++){
      const x=3.1+j*.21;
      poly([[x,.336,.29+j*.08],[x+.087,.334,.35+j*.08],[x+.28,.334,.89+j*.08],[x+.188,.334,.83+j*.08]],line);
    }
  }
  const dorsal=mesh(new T.SphereGeometry(1,10,7),trim);
  dorsal.scale.set(.41,.236,1.35);dorsal.position.set(0,.688,-2.19);dorsal.rotation.x=-.15;
  // Access-panel seams and pale recognition bars on the tail and inner wings.
  for(const s of [-1,1]){
    for(const [z,w,h] of [[-2.04,1.06,.84],[-.3,1.17,.94],[1.6,1.04,.76]]){
      beam([0,h+.009,z],[s*w*.59,h*.82+.009,z],.012,trim);
      beam([s*w*.59,h*.82+.009,z],[s*w,h*.14+.009,z],.012,trim);
    }
    beam([s*1.04,.33,3.8],[s*1.73,2.01,4.15],.034,gunmetal);
    beam([s*1.495,1.655,3.196],[s*1.654,1.802,4.431],.027,line);
    beam([s*.6,.47,3.51],[s*.68,.22,4.22],.025,trim);
    beam([s*1.68,.344,.08],[s*3.74,.247,1.62],.016,trim);
    beam([s*3.74,.247,1.62],[s*5.15,.182,1.21],.016,trim);
  }
  const outlet=mesh(new T.CylinderGeometry(.48,.61,1.18,16),dark);
  outlet.rotation.x=Math.PI/2;outlet.position.z=4.64;
  const lip=mesh(new T.TorusGeometry(.475,.052,6,16),gunmetal);lip.position.z=5.225;
  const turbine=mesh(new T.CircleGeometry(.425,16),black);turbine.position.z=5.24;
  for(let i=0;i<16;i++){
    const a=i*Math.PI/8;
    beam([.562*Math.sin(a),.562*Math.cos(a),4.69],[.483*Math.sin(a),.483*Math.cos(a),5.22],.019,gunmetal);
  }
  const core=mesh(new T.TorusGeometry(.26,.024,5,16),new T.MeshBasicMaterial({color:0xf2904c}));
  core.position.z=5.25;
  let dx=0,dy=0,zoom=1,drag=null;
  canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener('pointermove',e=>{
    if(!drag)return;
    dx+=(e.clientX-drag[0])*.009;dy=Math.max(-.32,Math.min(.79,dy+(e.clientY-drag[1])*.006));
    drag=[e.clientX,e.clientY];redraw();
  });
  canvas.addEventListener('lostpointercapture',()=>drag=null);
  canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.69,Math.min(3.7,zoom*Math.exp(e.deltaY*.001)));redraw();},{passive:false});
  let width=0,height=0;
  function render(t,view){
    if(!canvas.clientWidth)return;
    if(width!==canvas.clientWidth||height!==canvas.clientHeight){
      width=canvas.clientWidth;height=canvas.clientHeight;
      renderer.setSize(width,height,false);camera.aspect=width/height;camera.updateProjectionMatrix();
    }
    const u=Math.min(frames.length-1,t*5),i=Math.floor(u),a=frames[i],b=frames[Math.min(i+1,frames.length-1)];
    ship.position.copy(ned(a.position_ned_m)).lerp(ned(b.position_ned_m),u-i);
    ship.quaternion.copy(attitude(a.attitude_wxyz)).slerp(attitude(b.attitude_wxyz),u-i);
    const forward=V(0,0,-1).applyQuaternion(ship.quaternion);
    forward.y=0;forward.normalize();
    const angle=Math.atan2(-forward.x,-forward.z)+dx+(view==='wing'?1.43:-.5);
    const el=(view==='map'?1.46:view==='wing'?.165:.242)+dy;
    const radius=(view==='map'?220:view==='wing'?15:16)*zoom;
    const offset=V(Math.sin(angle)*Math.cos(el),Math.sin(el),Math.cos(angle)*Math.cos(el)).multiplyScalar(radius);
    camera.position.copy(ship.position).add(offset);
    camera.lookAt(ship.position.clone().addScaledVector(forward,view==='map'?0:1.25));
    sky.position.copy(camera.position);renderer.render(scene,camera);
  }
  return {render,reset(){dx=dy=0;zoom=1;}};
}
