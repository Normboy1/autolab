// Shared X500 bodywork for the Three.js viewer and standalone WebGL replay.
// All dimensions are in metres in the URDF forward / left / up frame.
export function buildKit({box, cylinder, sphere, facets}) {
  const graphite = 0x26303b, trim = 0x10141b, alloy = 0x687585, rubber = 0x080c11;
  const red = 0xff1529, hot = 0xff7369;
  const nav = [], optics = [];
  function hub(r,h,c,x,y,z,lit=false) {
    cylinder(r,h,32,c,x,y,z,Math.PI/2,0,0,lit);
  }

  // Loft a chamfered enclosure through sections [station, half-width, bottom, top].
  function shell(sections, color, x=0, y=0, z=0, yaw=0) {
    const faces = [], loops = sections.map(([a,b,lo,hi]) => {
      const d = Math.min(b*.34, (hi-lo)*.3);
      return [[a,-b+d,lo],[a,b-d,lo],[a,b,lo+d],[a,b,hi-d],[a,b-d,hi],
              [a,-b+d,hi],[a,-b,hi-d],[a,-b,lo+d]];
    });
    for (let i=0; i<loops.length-1; i++) {
      const a=loops[i], b=loops[i+1];
      for (let j=0; j<8; j++) {
        const k=(j+1)%8;
        faces.push(...a[j],...a[k],...b[k], ...a[j],...b[k],...b[j]);
      }
    }
    const end = loops.at(-1);
    for (let i=1;i<7;i++) {
      faces.push(...loops[0][0],...loops[0][i+1],...loops[0][i], ...end[0],...end[i],...end[i+1]);
    }
    facets(faces,color,x,y,z,0,0,yaw);
  }

  // Carbon belly, faceted cowling, battery and cooling fins.
  shell([[-.135,.043,-.023,.006],[-.091,.079,-.044,.014],[.078,.077,-.04,.014],[.135,.051,-.026,.004]],trim);
  shell([[-.132,.058,-.004,.021],[-.08,.081,-.013,.037],[.052,.082,-.012,.039],[.127,.056,-.005,.024]],graphite);
  shell([[-.128,.047,.016,.039],[-.05,.054,.028,.068],[.044,.052,.027,.074],[.124,.04,.016,.038]],0x3c4855);
  shell([[-.108,.022,.037,.045],[-.05,.031,.057,.071],[.044,.03,.052,.077],[.089,.02,.048,.058]],trim);
  for (let i=0;i<9;i++) {
    box([.004,.046,.004],graphite,-.044+i*.01,0,.071+i*.0006);
  }
  for (const side of [-1,1]) {
    // Recessed light strips and the optics at either end of the airframe.
    const rear = side < 0;
    const x = side*(rear ? .134 : .13);
    for (const sign of [-1,1]) {
      const y = sign*.033;
      box([.009,.055,.019],rubber,x,y,.009,sign*.23);
      box([.01,.046,.006],red,x,y,.009,sign*.23,0,0,true);
      box([.0105,.041,.0018],hot,x,y,.009,sign*.23,0,0,true);
      optics.push([x+side*.008,y,.009]);
      box([.06,.003,.018],trim,side*.031,sign*.081,.011);
      for (let i=0;i<5;i++) box([.004,.004,.018],0x4b5464,side*(.009+.011*i),sign*.082,.012,0,-.4);
    }
    // Battery latch and fasteners.
    box([.061,.005,.019],trim,.012,side*.054,.054);
    for (const x of [-.012,.036]) cylinder(.003,.003,6,alloy,x,side*.057,.054);
    for (let i=0;i<3;i++) box([.004,.002,.01],0xd0d6dc,.005+.007*i,side*.057,.054,0,-.42);
    // Suspension arms, shock mounts and skid collars.
    const legAngle = side*.305;
    box([.023,.018,.16],graphite,0,side*.102,-.115,legAngle);
    for (const z of [-.06,-.073,-.17,-.184]) {
      box([.026,.021,.008],z===-.073 ? 0x9f2431 : trim,0,side*(.066-z*.315),z,legAngle);
    }
    for (const sign of [-1,1]) {
      box([.052,.03,.019],rubber,sign*.091,side*.137,-.218);
      box([.009,.031,.018],0x485668,sign*.077,side*.137,-.216);
      const x = sign*.174, y = side*.174;
      const angle = Math.atan2(y,x);
      shell([[.056,.028,-.017,.028],[.108,.023,-.01,.026],[.19,.016,-.007,.019],[.234,.021,-.008,.015]],0x37424f,0,0,0,angle);
      for (const r of [.123,.134,.202]) {
        box([.006,.044,.035],r===.123 ? 0x972132 : trim,r*Math.cos(angle),r*Math.sin(angle),.007,0,0,angle);
      }
      hub(.031,.03,trim,x,y,.004);
      hub(.032,.005,red,x,y,.017,true);
      hub(.028,.008,alloy,x,y,.024);
      hub(.029,.013,graphite,x,y,.034);
      hub(.026,.003,0xa52c36,x,y,.043);
      hub(.03,.009,red,x,y,-.015,true);
      hub(.0302,.002,hot,x,y,-.015,true);
      hub(.025,.006,trim,x,y,-.022);
      for (let i=0;i<16;i++) {
        const a=i*Math.PI/8;
        box([.002,.003,.016],0x434753,x+.03*Math.cos(a),y+.03*Math.sin(a),.003,0,0,a);
      }
      for (let i=0;i<4;i++) {
        const a = i*Math.PI/2;
        nav.push([x+.03*Math.cos(a),y+.03*Math.sin(a),-.016]);
      }
    }
  }

  // Stabilized optical pod, lens rings and anti-reflection glass.
  box([.11,.077,.018],rubber,-.042,0,-.047);
  for (const side of [-1,1]) {
    box([.055,.014,.063],graphite,-.077,side*.047,-.077);
    cylinder(.021,.013,24,alloy,-.077,side*.051,-.094);
    cylinder(.016,.014,24,trim,-.077,side*.052,-.094);
  }
  shell([[-.124,.034,-.119,-.06],[-.105,.04,-.132,-.056],[-.052,.04,-.132,-.056],[-.036,.027,-.118,-.064]],graphite);
  for (const [x,r,c] of [[-.125,.031,trim],[-.132,.029,alloy],[-.135,.027,rubber],
                         [-.14,.024,0x373c46],[-.143,.022,trim],[-.147,.017,0x203548]]) {
    cylinder(r,.007,36,c,x,0,-.092,0,0,Math.PI/2);
  }
  sphere(.014,24,16,0x0a192f,-.148,0,-.092);
  sphere(.005,16,12,red,-.162,0,-.092,0,0,0,true);
  optics.push([-.164,0,-.092]);

  return {nav,optics};
}
