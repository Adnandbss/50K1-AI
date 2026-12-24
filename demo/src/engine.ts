// The year as a block of cut cards, one per day. Raw WebGL 2, no library. Every pose is a pure function of the scroll
// position, so the scene plays forwards, backwards and stops anywhere. Nothing is drawn while nothing changes.
import type { Book, Day } from "./data";
import { LOOK as L, RISE, SHIFT } from "./look";

export type V3 = [number, number, number];
/** Words printed on the table. turn: false reads along the hours, true along the days. size is the height of a line, in card units. */
export interface Print {
  text: string;
  x: number;
  z: number;
  turn?: boolean;
  size: number;
  align?: number;
  /** the steps of the story it belongs to */ from?: number;
  to?: number;
  /** or the scene of a case */ scene?: string;
  soft?: boolean;
  /** stretched along the table, like a road marking, so that it reads well from a low eye */ tall?: number;
}
export interface Exam {
  rows: string[];
}
const U = 0.25,
  TALL = 3.45,
  THICK = 0.036; // width of an hour, height of the highest hour of a building, thickness of a card
const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (x: number) => {
  x = clamp(x);
  return x * x * x * (x * (6 * x - 15) + 10);
};
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const hex = (h: string): V3 => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255) as V3;

type M = Float32Array;
const mul = (a: M, b: M): M => {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r]! += a[k * 4 + r]! * b[c * 4 + k]!;
  return o;
};
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: V3): V3 => {
  const l = Math.hypot(...a);
  return [a[0] / l, a[1] / l, a[2] / l];
};
function lookAt(eye: V3, to: V3): M {
  const z = unit(sub(eye, to)),
    x = unit(cross([0, 1, 0], z)),
    y = cross(z, x);
  return new Float32Array([
    x[0],
    y[0],
    z[0],
    0,
    x[1],
    y[1],
    z[1],
    0,
    x[2],
    y[2],
    z[2],
    0,
    -dot(x, eye),
    -dot(y, eye),
    -dot(z, eye),
    1,
  ]);
}

const HEAD = `#version 300 es
precision highp float; precision highp int;`;
const POSE = `uniform highp sampler2D poses;
layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec4 bar; layout(location=3) in float sgn;
uniform float FLAT, KH;
out vec3 vN; out vec3 vW; out vec3 vL; out vec4 vC; flat out float vDay;
vec3 place(out vec3 nn){
  vec4 A=texelFetch(poses,ivec2(int(bar.x),0),0), B=texelFetch(poses,ivec2(int(bar.x),1),0);
  float y0=bar.z, y1=bar.w;
  if(sgn<0.) y1=mix(y0,y1,B.z);                       // under the expected line: the missing part grows in
  y0=mix(y0,(sgn==0.||sgn>1.5)?0.:FLAT,B.x); y1=mix(y1,FLAT,B.x);
  vec3 q=vec3((bar.y+p.x-12.)*${U.toFixed(3)}*B.y, mix(y0,y1,p.y)*KH, (p.z-.5)*${THICK.toFixed(3)}*(sgn>1.5?B.x:1.));
  vL=vec3(bar.y+p.x,mix(y0,y1,p.y),B.x);
  float c=cos(A.w), s=sin(A.w);
  q=vec3(q.x,c*q.y-s*q.z,s*q.y+c*q.z); nn=vec3(n.x,c*n.y-s*n.z,s*n.y+c*n.z);
  vC=vec4(sgn>1.5?0.:sgn,B.z,B.w,B.x); vDay=bar.x;
  return q+A.xyz;
}`;
const VERT = `${HEAD}
${POSE}
uniform mat4 vp;
void main(){ vec3 nn; vec3 w=place(nn); vN=nn; vW=w; gl_Position=vp*vec4(w,1.); }`;
const LIT = `precision highp sampler2DShadow;
uniform sampler2DShadow shade; uniform mat4 lvp;
float lit(vec3 w, float b){ vec4 l=lvp*vec4(w,1.); vec3 c=l.xyz*.5+.5; if(any(lessThan(c,vec3(0)))||any(greaterThan(c,vec3(1)))) return 1.;
  float s=0., t=1./float(textureSize(shade,0).x);
  for(int i=-1;i<=1;i++) for(int j=-1;j<=1;j++) s+=texture(shade,vec3(c.xy+vec2(i,j)*t*1.4,c.z-b));
  return s/9.; }`;
const FRAG = `${HEAD}
${LIT}
in vec3 vN; in vec3 vW; in vec3 vL; in vec4 vC; flat in float vDay;
uniform vec3 sun, eye, bg, card, rest, line, over, under, wrong, fog; uniform float dusk, ground, GR;
uniform highp sampler2D poses;
out vec4 o;

float rule(float v, float w){ float d=fwidth(v); float f=abs(fract(v-.5)-.5); return (1.-smoothstep(w*d,(w+1.)*d,f))*(1.-smoothstep(.12,.45,d)); }
void main(){
  float far=smoothstep(fog.x,fog.y,distance(vW,eye));
  if(ground>.5){ float s=lit(vW,.0006); o=vec4(mix(bg*mix(1.-dusk,1.,s),bg,far),1.); return; }
  vec3 N=normalize(vN);
  float kind=texelFetch(poses,ivec2(int(vDay),2),0).x;
  vec3 c=mix(card,rest,kind*(1.-vC.w));
  bool face=abs(normalize(cross(dFdx(vL),dFdy(vL))).x)<2. && abs(vN.y)<.99 && abs(vN.x)<.5;
  if(face && vC.w<.5){ float g=max(rule(vL.x,.2)*.55,rule(vL.y/GR,.5)*.95); c=mix(c,mix(line,c,.35),g); }
  if(vC.x>0.&&vL.x<vC.y*24.01) c=over; else if(vC.x<0.) c=under;  // the red is painted on hour by hour, never pink
  if(vC.x!=0.) c=mix(c,mix(card,rest,kind),smoothstep(fog.x*1.04,fog.x*1.2,distance(vW,eye)));  // far cards lose their red and blue before the haze
  c=mix(c,wrong,vC.z);                                       // a wrong answer: the card falls and loses its light
  float d=max(dot(N,sun),0.), s=lit(vW+N*.012,.0012);
  float sky=.5+.5*N.y;
  vec3 L=c*min(1.06,.60+.12*sky+.52*d*s);
  o=vec4(mix(L,bg,far),1.);
}`;
const PVERT = `${HEAD}
layout(location=0) in vec2 p; uniform vec4 org, uvr; uniform vec3 dim; uniform mat4 vp; out vec2 uv; out vec3 vW; out float along;
void main(){ float a=(p.x-dim.z)*dim.x, b=p.y*dim.y; vec3 w=org.w>.5?vec3(org.x+b,.012,org.z+a):vec3(org.x+a,.012,org.z-b);
  vW=w; along=p.x; uv=vec2(mix(uvr.x,uvr.z,p.x),mix(uvr.w,uvr.y,p.y)); gl_Position=vp*vec4(w,1.); }`;
const PFRAG = `${HEAD}
${LIT}
in vec2 uv; in vec3 vW; in float along; uniform sampler2D ink; uniform vec3 col, eye, fog; uniform float seen, wipe, dusk; out vec4 o;
void main(){ float a=texture(ink,uv).r*seen*(1.-smoothstep(wipe-.12,wipe,along)); o=vec4(col*mix(1.-dusk,1.,lit(vW,.0006)),a*(1.-smoothstep(fog.x,fog.y,distance(vW,eye)))); }`;
const DEPTH = `${HEAD}
void main(){}`;

/** Where the cards of a case lie at one of its checks. k counts from the first day of the period. */
export interface Scene {
  id: string;
  place: (p: Pose, i: number, k: number) => void;
  cam: Cam;
  shift: number;
  rise: number;
  /** the whole year is in view */ year?: boolean;
}
export interface Cam {
  to: V3;
  r: number;
  az: number;
  el: number;
}
export type Hot = { day: number } | { method: number; case: number } | null;
/** Where one card is, and what it shows. */
export interface Pose {
  x: number;
  y: number;
  z: number;
  /** tilt around the foot of the card, in radians: 0 stands, 1.57 lies down */
  rx: number;
  /** 0: cut along the hours; 1: every hour at the same low height */
  flat: number;
  /** width, 1 for a full card */
  w: number;
  /** how much of the red and blue is shown, 0 to 1 */
  q: number;
  /** 1: the dull colour of a wrong answer */
  dim: number;
}

export class Cards {
  // what the graphics card holds
  private gl: WebGL2RenderingContext;
  private prog;
  private depth;
  private printProgram;
  private vao: WebGLVertexArrayObject | null = null;
  private groundVao;
  private printVao;
  private count = 0;
  private bufs: WebGLBuffer[] = [];
  private poseTexture: WebGLTexture | null = null;
  private ink: WebGLTexture | null = null;
  private shadowMap;
  private shadowTarget;

  // the days shown
  private days: Day[] = [];
  private ranks: { work: number; free: number; isFree: boolean }[] = [];
  /** height of one kWh, so that the tallest card is always as tall */
  private kwhHeight = 0.15;
  /** kWh between two lines drawn on the cards */
  private gridKwh = 5;
  n = 0;
  red = 0;

  // the poses of the cards, 8 numbers a card in the order of Pose: now, and at both ends of a change of scene
  private posed = new Float32Array(0);
  private poseFrom = new Float32Array(0);
  private poseTo = new Float32Array(0);
  /** the poses as the graphics card reads them */
  private data = new Float32Array(0);

  // where the story is: its step (0 to 5, with the decimals of the scroll) in the first case, a scene in the others
  private step = 0;
  private stepGoal = 0;
  private scene: Scene | null = null;
  private sceneMs = 0;
  /** how much of the change to this scene is done, 0 to 1 */
  private sceneShare = 1;

  // the camera: target, distance, angles, offsets, where the haze ends, reach of the shadows; the turn given by a drag; the lean that follows the mouse
  private lens: number[] = [];
  private lensFrom: number[] = [];
  private spin = 0;
  private spinGoal = 0;
  private look: [number, number] = [0, 0];
  private lookGoal: [number, number] = [0, 0];
  private vp: M = new Float32Array(16);
  private view: M = new Float32Array(16);
  private eye: V3 = [0, 0, 1];
  private ray: [number, number, number, number] = [1, 1, 0, 0];
  private wide = true;

  // the pointer: the card under it, how far that card is raised, and where the block opens like a card index
  private hot = -1;
  private onExam = false;
  private pointerNow: [number, number] | null = null;
  private pointerLast: [number, number] | null = null;
  private lift = new Float32Array(0);
  private openAt = 0;
  private opened = 0;

  // words printed on the table, and the clock
  private prints: { p: Print; w: number; h: number; uv: number[]; v: number }[] = [];
  private raf = 0;
  private lastFrameAt = 0;
  private startedAt = -1;
  frames = 0;
  onHot: (h: Hot) => void = () => {};

  constructor(
    private canvas: HTMLCanvasElement,
    book: Book,
    private exam: Exam,
    private tip: HTMLElement,
    private still: boolean,
  ) {
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("no webgl2");
    this.gl = gl;
    this.prog = this.program(VERT, FRAG);
    this.depth = this.program(VERT, DEPTH);
    this.groundVao = gl.createVertexArray();
    gl.bindVertexArray(this.groundVao);
    const G = 400;
    this.buffer(
      [-G, 0, -G, 0, 1, 0, G, 0, -G, 0, 1, 0, G, 0, G, 0, 1, 0, -G, 0, -G, 0, 1, 0, G, 0, G, 0, 1, 0, -G, 0, G, 0, 1, 0],
      [
        [0, 3, 0],
        [1, 3, 12],
      ],
      24,
      0,
    );
    this.shadowMap = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.shadowMap);
    const S = 2048;
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, S, S);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    this.shadowTarget = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowTarget);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowMap, 0);
    gl.drawBuffers([gl.NONE]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.DEPTH_TEST);
    this.printProgram = this.program(PVERT, PFRAG);
    this.printVao = gl.createVertexArray();
    gl.bindVertexArray(this.printVao);
    this.buffer([0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1], [[0, 2, 0]], 8, 0);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    this.resize();
    this.load(book);
  }
  /** Takes the year of a building, and stands its cards up. */
  load({ days, red }: Book) {
    const gl = this.gl;
    this.days = days;
    this.n = days.length;
    this.red = red;
    this.lift = new Float32Array(this.n);
    this.ranks = [];
    const max = Math.max(...days.flatMap((d) => d.a.map((v) => v ?? 0)));
    this.kwhHeight = TALL / max;
    this.gridKwh = max > 120 ? 50 : max > 50 ? 25 : 5;
    this.posed = new Float32Array(this.n * 8);
    this.poseFrom = new Float32Array(this.n * 8);
    this.poseTo = new Float32Array(this.n * 8);
    this.hot = -1;
    this.pointerNow = this.pointerLast = null;
    this.onHot(null);
    this.opened = 0;
    this.startedAt = -1;
    this.scene = null;
    for (const b of this.bufs) gl.deleteBuffer(b);
    this.bufs = [];
    gl.deleteVertexArray(this.vao);
    gl.deleteTexture(this.poseTexture);
    // one box without its floor, drawn once per hour and card
    const faces: [V3, V3, V3, V3][] = [
      [
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
      ],
      [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, 0, -1],
      ],
      [
        [0, 1, 1],
        [1, 0, 0],
        [0, 0, -1],
        [0, 1, 0],
      ],
      [
        [1, 0, 1],
        [0, 0, -1],
        [0, 1, 0],
        [1, 0, 0],
      ],
      [
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [-1, 0, 0],
      ],
    ];
    const v: number[] = [];
    for (const [o, a, b, n] of faces)
      for (const [i, j] of [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 0],
        [1, 1],
        [0, 1],
      ] as const)
        v.push(o[0] + a[0] * i + b[0] * j, o[1] + a[1] * i + b[1] * j, o[2] + a[2] * i + b[2] * j, ...n);
    const inst: number[] = [];
    days.forEach((d, i) =>
      d.a.forEach((a, h) => {
        if (a == null) {
          inst.push(i, h, 0, 0, 2);
          return;
        } // no reading: a gap in the card, not a zero; it fills only when the card stands for a case
        const x = a,
          e = d.e[h];
        if (i < this.red || e == null) inst.push(i, h, 0, x, 0);
        else {
          const lo = Math.min(x, e),
            hi = Math.max(x, e);
          inst.push(i, h, 0, lo, 0, i, h, lo, hi, x > e ? 1 : -1);
        }
      }),
    );
    this.count = inst.length / 5;
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    this.bufs = [
      this.buffer(
        v,
        [
          [0, 3, 0],
          [1, 3, 12],
        ],
        24,
        0,
      ),
      this.buffer(
        inst,
        [
          [2, 4, 0],
          [3, 1, 16],
        ],
        20,
        1,
      ),
    ];
    this.data = new Float32Array(this.n * 4 * 3);
    let w = 0,
      f = 0;
    days.forEach((d, i) => {
      const isFree = d.k !== "working_day";
      this.data[(this.n * 2 + i) * 4] = isFree ? 1 : 0;
      this.ranks.push({ isFree, work: i >= this.red && !isFree ? w++ : -1, free: i >= this.red && isFree ? f++ : -1 });
    });
    this.poseTexture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.poseTexture);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, this.n, 3);
    this.wake();
  }
  /** The words are set once in the page's own typeface, kept in one picture, then laid on the table. */
  print(list: Print[], family: string) {
    const gl = this.gl,
      S = 2048,
      c = document.createElement("canvas");
    c.width = c.height = S;
    const g = c.getContext("2d")!;
    g.fillStyle = "#000";
    g.fillRect(0, 0, S, S);
    g.fillStyle = "#fff";
    g.textBaseline = "alphabetic";
    let x = 8,
      y = 8,
      row = 0;
    this.prints = [];
    for (const p of [...list].sort((a, b) => b.size - a.size)) {
      const px = Math.round(clamp(p.size * 110, 90, 250));
      g.font = `${p.size < 1.2 ? 700 : 820} ${px}px ${family}`;
      const w = Math.ceil(g.measureText(p.text).width) + 8,
        h = Math.ceil(px * 1.02);
      if (x + w > S) {
        x = 8;
        y += row + 10;
        row = 0;
      }
      g.fillText(p.text, x + 4, y + px * 0.8);
      this.prints.push({ p, w: (p.size * w) / h, h: p.size * (p.tall ?? 1), uv: [x / S, y / S, (x + w) / S, (y + h) / S], v: 0 });
      x += w + 10;
      row = Math.max(row, h);
    }
    if (y + row > S) console.warn("printed words do not fit");
    this.ink ??= gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.ink);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, c);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    const an = gl.getExtension("EXT_texture_filter_anisotropic");
    if (an)
      gl.texParameterf(
        gl.TEXTURE_2D,
        an.TEXTURE_MAX_ANISOTROPY_EXT,
        Math.min(8, gl.getParameter(an.MAX_TEXTURE_MAX_ANISOTROPY_EXT) as number),
      );
    this.wake();
  }
  private program(vs: string, fs: string) {
    const gl = this.gl,
      p = gl.createProgram();
    for (const [t, s] of [
      [gl.VERTEX_SHADER, vs],
      [gl.FRAGMENT_SHADER, fs],
    ] as const) {
      const h = gl.createShader(t)!;
      gl.shaderSource(h, s);
      gl.compileShader(h);
      if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(h) ?? "shader");
      gl.attachShader(p, h);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) ?? "link");
    const at = new Map<string, WebGLUniformLocation | null>();
    return {
      p,
      u: (n: string) => {
        if (!at.has(n)) at.set(n, gl.getUniformLocation(p, n));
        return at.get(n)!;
      },
    };
  }
  private buffer(v: number[], at: [number, number, number][], stride: number, div: number) {
    const gl = this.gl,
      b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
    for (const [l, n, o] of at) {
      gl.enableVertexAttribArray(l);
      gl.vertexAttribPointer(l, n, gl.FLOAT, false, stride, o);
      gl.vertexAttribDivisor(l, div);
    }
    return b;
  }

  // ---- the poses -------------------------------------------------------------------------------------------------
  private pose(beat: number, i: number): Pose {
    const p: Pose = { x: 0, y: 0, z: (i - this.n + 1) * 0.06, rx: 0, flat: 0, w: 1, q: 0, dim: 0 };
    const r = this.ranks[i]!,
      k = i - this.red,
      inMonth = k >= 0;
    if (beat === 0) return p;
    if (beat >= 5) return this.examPose(i, p);
    if (!inMonth) {
      p.z = (i - this.red) * 0.06 - (beat === 1 ? 5 : 15);
      return p;
    }
    p.q = 1;
    if (beat === 1) {
      p.z = (k - 27) * 0.24 + 1.5;
      return p;
    }
    const gap = this.wide ? 3.9 : 3.4;
    if (!r.isFree) {
      p.x = -gap;
      p.z = (r.work - 19) * 0.3 + 1;
      if (beat >= 3) {
        p.z = (r.work - 19) * 0.06 - (this.wide ? 9 : 14);
        p.x = -gap;
      }
      return p;
    }
    p.x = gap;
    p.z = (r.free - 7) * 0.75 + 1;
    if (beat === 3) {
      p.x = 0;
      p.z = (r.free - 7) * 1.15 + 2;
    }
    if (beat === 4) {
      p.x = 0;
      p.z = (r.free - 7) * 0.1 + 1;
    }
    return p;
  }
  private examPose(i: number, p: Pose): Pose {
    const j = this.n - 1 - i,
      rows = this.exam.rows,
      per = 60,
      cols = 30;
    p.flat = 1;
    p.w = 0.062;
    if (j >= per * 3) {
      p.y = -7;
      p.z = -8 - (j % 40) * 0.3;
      p.x = ((j % 23) - 11) * 0.8;
      return p;
    }
    const m = Math.floor(j / per),
      c = j % per,
      ok = rows[m]![c] === "1",
      line = Math.floor(c / cols);
    p.x = ((c % cols) - (cols - 1) / 2) * 0.5;
    p.z = 4.6 - m * 7.1 - line * 1.95;
    if (!ok) {
      p.rx = Math.PI / 2 - 0.03;
      p.y = 0.03;
      p.dim = 1;
    }
    return p;
  }
  private cams(): Cam[] {
    const w = this.wide;
    return [
      { to: [w ? 0 : -1.6, 0.9, w ? -10.9 : -9.2], r: w ? 34 : 38, az: w ? -1.05 : -0.5, el: w ? 0.2 : 0.46 },
      { to: [0, 0.9, -1.4], r: w ? 25 : 23, az: 0.52, el: 0.42 },
      { to: [0, 0.7, 0.2], r: w ? 33 : 30, az: 0.1, el: 0.5 },
      { to: [1, 0.9, -1.3], r: w ? 25.5 : 29, az: 0.6, el: 0.38 },
      { to: [0, 0.7, 1.9], r: w ? 17 : 17.5, az: -0.03, el: 0.36 },
      { to: [0, 0, -1.9], r: w ? 39 : 41, az: 0.06, el: 0.84 },
    ];
  }

  // ---- outside world ---------------------------------------------------------------------------------------------
  resize() {
    const r = this.canvas.getBoundingClientRect(),
      dpr = Math.min(devicePixelRatio || 1, r.width < 700 ? 2 : 1.75);
    this.canvas.width = Math.max(1, Math.round(r.width * dpr));
    this.canvas.height = Math.max(1, Math.round(r.height * dpr));
    this.wide = innerWidth >= 860;
    this.wake();
  }
  /** Moves every card to its place in a scene, from wherever it is now: a scene can be left halfway. */
  show(scene: Scene, again = false) {
    if (this.scene?.id === scene.id && !again) return;
    const first = !this.scene;
    this.scene = scene;
    this.sceneMs = first ? -1e9 : performance.now();
    this.hold(-1);
    for (let i = 0; i < this.n; i++) {
      const p: Pose = { x: 0, y: 0, z: (i - this.n + 1) * 0.06, rx: 0, flat: 0, w: 1, q: 0, dim: 0 };
      scene.place(p, i, i - this.red);
      this.poseTo.set([p.x, p.y, p.z, p.rx, p.flat, p.w, p.q, p.dim], i * 8);
    }
    this.poseFrom.set(first ? this.poseTo : this.posed);
    this.lensFrom = first ? this.lensOf(scene) : this.lens;
    this.wake();
  }
  private lensOf(c: Scene) {
    return [...c.cam.to, c.cam.r, c.cam.az, c.cam.el, c.shift, c.rise, c.year ? 2.3 : 1.75, c.year ? 15 : 13];
  }
  scrollTo(s: number) {
    this.stepGoal = this.still ? Math.round(s) : s;
    if (this.still) this.step = this.stepGoal;
    this.wake();
  }
  pointer(x: number, y: number) {
    this.pointerNow = this.pointerLast = [x, y];
    this.wake();
  }
  /** The eye follows the mouse by a few degrees, so the block reads as a solid thing. */
  glance(x: number, y: number) {
    if (!this.still) {
      this.lookGoal = [x, y];
      this.wake();
    }
  }
  /** A finger has no hover: a tap keeps the card out until the next tap or scroll. */
  tap(x: number, y: number) {
    this.pointerLast = null;
    this.pointerNow = [x, y];
    this.wake();
  }
  leave() {
    this.pointerNow = this.pointerLast = null;
    this.hold(-1);
  }
  hold(i: number) {
    const late = this.showsExam();
    if (i !== this.hot || late !== this.onExam) {
      this.hot = i;
      this.onExam = late;
      this.onHot(this.hotOf(i));
    }
    this.wake();
  }
  private showsExam() {
    return !this.scene && this.step >= 4.6;
  }
  private hotOf(i: number): Hot {
    if (i < 0) return null;
    if (!this.showsExam()) return { day: i };
    const j = this.n - 1 - i;
    return { method: Math.floor(j / 60), case: j % 60 };
  }
  turn(dx: number) {
    this.spinGoal = clamp(this.spinGoal + dx, -0.7, 0.7);
    this.wake();
  }
  release() {
    this.spinGoal = 0;
    this.wake();
  }
  get at() {
    return this.step;
  }
  wake() {
    if (!this.raf) {
      this.lastFrameAt = performance.now();
      this.raf = requestAnimationFrame(this.tick);
    }
  }
  stop() {
    cancelAnimationFrame(this.raf);
    this.raf = 0;
  }

  private tick = (now: number) => {
    this.raf = 0;
    const dt = clamp((now - this.lastFrameAt) / 1000, 0, 0.05);
    this.lastFrameAt = now;
    if (this.startedAt < 0) this.startedAt = this.still ? now - 1e5 : now;
    const T = (now - this.startedAt) / 1000,
      OPEN = this.scene ? 1.8 : 3.3;
    const ease = (a: number, b: number, k: number) => a + (b - a) * (1 - Math.exp(-k * dt));
    this.step = this.still ? this.stepGoal : ease(this.step, this.stepGoal, 7);
    if (Math.abs(this.step - this.stepGoal) < 0.0004) this.step = this.stepGoal;
    this.sceneShare = this.scene && !this.still ? clamp((now - this.sceneMs) / 1200) : 1;
    this.spin = this.still ? this.spinGoal : ease(this.spin, this.spinGoal, 6);
    if (Math.abs(this.spin - this.spinGoal) < 0.0004) this.spin = this.spinGoal;
    let busy = this.step !== this.stepGoal || this.spin !== this.spinGoal || T < OPEN || this.sceneShare < 1;
    for (const q of [0, 1] as const) {
      const g = this.lookGoal[q],
        v = this.look[q];
      if (Math.abs(g - v) > 0.002) {
        this.look[q] = ease(v, g, 4);
        busy = true;
      } else this.look[q] = g;
    }
    // a thumb runs through the file: the cards part around it, and close again behind
    const auto = !this.scene && this.hot < 0 && T > 1.5 && T < OPEN && this.step < 0.3,
      want = this.hot >= 0 || auto ? 1 : 0;
    const c = this.hot >= 0 ? this.hot : auto ? mix(-20, this.n + 30, (T - 1.5) / (OPEN - 1.5)) : this.openAt;
    if (this.opened < 0.02 || auto || this.still) this.openAt = c;
    else if (Math.abs(this.openAt - c) > 0.02) {
      this.openAt = ease(this.openAt, c, 14);
      busy = true;
    } else this.openAt = c;
    if (Math.abs(this.opened - want) > 0.002) {
      this.opened = this.still ? want : ease(this.opened, want, want ? 11 : 7);
      busy = true;
    } else this.opened = want;
    for (let i = 0; i < this.n; i++) {
      const g = i === this.hot ? 1 : 0,
        l = this.lift[i]!;
      if (Math.abs(l - g) > 0.002) {
        this.lift[i] = this.still ? g : ease(l, g, g ? 16 : 9);
        busy = true;
      } else this.lift[i] = g;
    }
    for (const p of this.prints)
      if (p.p.scene) {
        const on = p.p.scene === this.scene?.id,
          v = this.still ? (on ? 1 : 0) : on ? Math.max(p.v, clamp((this.sceneShare - 0.5) / 0.5)) : Math.max(0, p.v - dt / 0.15);
        if (v !== p.v) {
          p.v = v;
          busy = true;
        }
      }
    this.write(T);
    this.draw();
    this.follow();
    if (this.pointerNow || (this.pointerLast && this.step !== this.stepGoal)) {
      const p = (this.pointerNow ?? this.pointerLast)!;
      this.pointerNow = null;
      this.hold(this.pick(p[0], p[1]));
    }
    this.frames++;
    if (busy) this.wake();
  };

  /** Where each card is now: between two steps of the story, or on its way to a scene. */
  private settle() {
    const n = this.n,
      c = this.posed;
    if (this.scene) {
      const { poseFrom: src, poseTo: dst, sceneShare: rt } = this,
        m = n - this.red;
      for (let i = 0; i < n; i++) {
        const order = i >= this.red ? (n - 1 - i) / m : 0.2 + 0.8 * (1 - i / this.red),
          t = smooth(rt * 1.4 - 0.4 * order),
          o = i * 8;
        for (let j = 0; j < 8; j++) c[o + j] = mix(src[o + j]!, dst[o + j]!, t);
        if (i >= this.red && Math.hypot(src[o]! - dst[o]!, src[o + 2]! - dst[o + 2]!) > 1)
          c[o + 1]! += Math.sin(Math.PI * t) * 0.9;
      }
      return;
    }
    const k = Math.min(4, Math.floor(this.step)),
      f = this.step - k;
    for (let i = 0; i < n; i++) {
      const a = this.pose(k, i),
        b = f > 0 ? this.pose(k + 1, i) : a;
      // who leaves first: the newest day, and the others follow it; for the exam, the cards deal out from left to right
      const order = k === 4 ? ((n - 1 - i) % 60) / 60 : i >= this.red ? (n - 1 - i) / 28 : 0.2 + 0.8 * (1 - i / this.red);
      const S = k === 4 ? 0.45 : 0.4,
        t = smooth(f * (1 + S) - S * order);
      const hop =
        k === 4 ? Math.sin(Math.PI * t) * (i >= n - 180 ? 2.2 : 0) : k >= 1 && i >= this.red ? Math.sin(Math.PI * t) * 0.9 : 0;
      // a wrong answer falls only once its card has landed, and settles with one small rebound
      const v = clamp((f * (1 + S) - S * order - 0.7) / 0.3),
        fall = k !== 4 ? t : v < 0.6 ? (v / 0.6) ** 2 : 1 - 0.09 * Math.sin((Math.PI * (v - 0.6)) / 0.4);
      c.set(
        [
          mix(a.x, b.x, t),
          mix(a.y, b.y, t) + hop,
          mix(a.z, b.z, t),
          mix(a.rx, b.rx, fall),
          mix(a.flat, b.flat, t),
          mix(a.w, b.w, t),
          mix(a.q, b.q, t),
          mix(a.dim, b.dim, k === 4 ? clamp(v * 2) : t),
        ],
        i * 8,
      );
    }
  }
  private write(T: number) {
    this.settle();
    const n = this.n,
      d = this.data,
      c = this.posed,
      near = this.scene ? (this.scene.year ? 1 : 0) : clamp(1 - this.step * 2),
      up1 = this.showsExam() ? 0.45 : near > 0 ? 0.8 : 0.55;
    for (let i = 0; i < n; i++) {
      const o = i * 4,
        q = (n + i) * 4,
        p = i * 8;
      // on arrival the year lies leaning, and stands up day by day
      const up = smooth((T - 0.1 - (i / n) * 1.0) / 0.55),
        u = i - this.openAt;
      const lean = this.opened * near * 0.3 * Math.tanh(u * 1.5) * Math.exp(-Math.abs(u) / 18) + (1 - up) * 1.05;
      d[o] = c[p]!;
      d[o + 1] = c[p + 1]! + this.lift[i]! * up1;
      d[o + 2] = c[p + 2]!;
      d[o + 3] = c[p + 3]! + lean;
      for (let j = 0; j < 4; j++) d[q + j] = c[p + 4 + j]!;
    }
  }

  private draw() {
    const gl = this.gl,
      W = this.canvas.width,
      H = this.canvas.height;
    if (this.scene) {
      const t = smooth(this.sceneShare),
        to = this.lensOf(this.scene);
      this.lens = to.map((v, i) => mix(this.lensFrom[i]!, v, t));
    } else {
      const cams = this.cams(),
        k = Math.min(4, Math.floor(this.step)),
        t = smooth(this.step - k);
      const at = (j: number) => {
          const c = cams[j]!;
          return [...c.to, c.r, c.az, c.el, SHIFT[j]!, RISE[j]!, 0, 0];
        },
        b = at(k + 1);
      this.lens = at(k).map((v, i) => mix(v, b[i]!, t));
      this.lens[8] = this.step > 1.2 && this.step < 4.2 ? 1.75 : 2.3;
      this.lens[9] = this.step > 4 ? mix(16, 19, t) : this.step < 1 ? 15 : 13;
    }
    const l = this.lens as [number, number, number, number, number, number, number, number, number, number],
      to: V3 = [l[0], l[1], l[2]],
      r = l[3],
      az = l[4] + this.spin + this.look[0] * 0.07,
      el = l[5] - this.look[1] * 0.03;
    const eye: V3 = [to[0] + r * Math.sin(az) * Math.cos(el), to[1] + r * Math.sin(el), to[2] + r * Math.cos(az) * Math.cos(el)];
    const F = 1 / Math.tan((26 * Math.PI) / 360),
      asp = W / H,
      near = 1,
      far = 160,
      tall = Math.min(1, asp / (this.wide ? 1.55 : 1.05));
    // on a wide screen the scene sits right of the words: the lens is shifted, not the camera, so nothing is distorted
    const shift = this.wide ? l[6] + clamp(1.6 - asp, 0, 0.4) * 0.2 * (this.scene ? 1 : 1 - clamp(this.step - 4)) : 0,
      up = this.wide ? l[7] : 0;
    const P = new Float32Array([
      (F * tall) / asp,
      0,
      0,
      0,
      0,
      F * tall,
      0,
      0,
      -shift,
      -up,
      (far + near) / (near - far),
      -1,
      0,
      0,
      (2 * far * near) / (near - far),
      0,
    ]);
    this.eye = eye;
    this.view = lookAt(eye, to);
    this.ray = [(F * tall) / asp, F * tall, shift, up];
    this.vp = mul(P, this.view);
    const sun = unit(L.sun),
      R = l[9],
      c = sub(to, [0, 0, 0]);
    const lv = lookAt([c[0] + sun[0] * 40, c[1] + sun[1] * 40, c[2] + sun[2] * 40], c),
      lvp = mul(new Float32Array([1 / R, 0, 0, 0, 0, 1 / R, 0, 0, 0, 0, -1 / 45, 0, 0, 0, -40 / 45, 1]), lv);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.poseTexture);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.n, 3, gl.RGBA, gl.FLOAT, this.data);
    const put = (pr: typeof this.prog, vp: M) => {
      gl.useProgram(pr.p);
      gl.uniform1i(pr.u("poses"), 0);
      gl.uniform1f(pr.u("FLAT"), 1.5 / this.kwhHeight);
      gl.uniform1f(pr.u("KH"), this.kwhHeight);
      gl.uniformMatrix4fv(pr.u("vp"), false, vp);
    };
    gl.bindVertexArray(this.vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowTarget);
    gl.viewport(0, 0, 2048, 2048);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    put(this.depth, lvp);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 30, this.count);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    const bg = hex(L.bg);
    gl.clearColor(...bg, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowMap);
    gl.activeTexture(gl.TEXTURE0);
    const pr = this.prog;
    put(pr, this.vp);
    gl.uniform1i(pr.u("shade"), 1);
    gl.uniformMatrix4fv(pr.u("lvp"), false, lvp);
    gl.uniform3fv(pr.u("sun"), sun);
    gl.uniform3fv(pr.u("eye"), eye);
    gl.uniform1f(pr.u("dusk"), L.dusk);
    const fog: V3 = [r * 1.15, r * l[8], 0];
    gl.uniform3fv(pr.u("fog"), fog);
    for (const [n, v] of [
      ["bg", L.bg],
      ["card", L.card],
      ["rest", L.rest],
      ["line", L.line],
      ["over", L.over],
      ["under", L.under],
      ["wrong", L.wrong],
    ] as const)
      gl.uniform3fv(pr.u(n), hex(v));
    gl.uniform1f(pr.u("GR"), this.gridKwh);
    gl.uniform1f(pr.u("ground"), 0);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 30, this.count);
    // the table: same colour as the page, so that only the shadows show where it is
    gl.bindVertexArray(this.groundVao);
    gl.vertexAttrib4f(2, 0, 11.5, 0, 0);
    gl.uniform1f(pr.u("ground"), 1);
    gl.uniform1i(pr.u("poses"), 0);
    this.groundDraw(lvp, { sun, eye, bg, fog });
    gl.bindVertexArray(this.vao);
    this.words(lvp, r);
  }
  private gp: ReturnType<Cards["program"]> | null = null;
  private groundDraw(lvp: M, v3: Record<"sun" | "eye" | "bg" | "fog", V3>) {
    const gl = this.gl;
    // the ground does not follow a card's pose: it has its own small vertex program, with the same colours
    if (!this.gp)
      this.gp = this.program(
        `${HEAD}
layout(location=0) in vec3 p; out vec3 vN; out vec3 vW; out vec3 vL; out vec4 vC; flat out float vDay; uniform mat4 vp; void main(){ vN=vec3(0,1,0); vW=p; vL=p; vC=vec4(0); vDay=0.; gl_Position=vp*vec4(p,1.); }`,
        FRAG,
      );
    const g = this.gp;
    gl.useProgram(g.p);
    gl.uniformMatrix4fv(g.u("vp"), false, this.vp);
    gl.uniformMatrix4fv(g.u("lvp"), false, lvp);
    for (const m of ["sun", "eye", "bg", "fog"] as const) gl.uniform3fv(g.u(m), v3[m]);
    gl.uniform1f(g.u("dusk"), L.dusk);
    gl.uniform1f(g.u("ground"), 1);
    gl.uniform1i(g.u("shade"), 1);
    gl.uniform1i(g.u("poses"), 0);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }
  private words(lvp: M, r: number) {
    if (!this.ink) return;
    const gl = this.gl,
      g = this.printProgram;
    gl.useProgram(g.p);
    gl.bindVertexArray(this.printVao);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.ink);
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(g.u("ink"), 2);
    gl.uniform1i(g.u("shade"), 1);
    gl.uniformMatrix4fv(g.u("vp"), false, this.vp);
    gl.uniformMatrix4fv(g.u("lvp"), false, lvp);
    gl.uniform3fv(g.u("eye"), this.eye);
    gl.uniform3f(g.u("fog"), r * 1.3, r * 2.3, 0);
    gl.uniform1f(g.u("dusk"), L.dusk * 0.4);
    gl.enable(gl.BLEND);
    gl.depthMask(false);
    for (const { p, w, h, uv, v } of this.prints) {
      const on = p.scene === this.scene?.id,
        from = p.from ?? 0,
        inn = p.scene ? (on ? v : 1) : from === 0 ? 1 : clamp((this.step - from + 0.3) / 0.28),
        out = p.scene ? (on ? 1 : v) : clamp(((p.to ?? 0) + 0.22 - this.step) / 0.14);
      if (inn <= 0 || out <= 0) continue;
      gl.uniform4f(g.u("org"), p.x, 0, p.z, p.turn ? 1 : 0);
      gl.uniform3f(g.u("dim"), w, h, p.align ?? 0);
      gl.uniform4f(g.u("uvr"), uv[0]!, uv[1]!, uv[2]!, uv[3]!);
      gl.uniform3fv(g.u("col"), hex(p.soft ? L.soft : L.ink));
      gl.uniform1f(g.u("seen"), out);
      gl.uniform1f(g.u("wipe"), inn * 1.12);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
    gl.disable(gl.BLEND);
    gl.depthMask(true);
  }
  /** The name of the card under the pointer stays beside its top edge. */
  private follow() {
    if (this.hot < 0) return;
    const d = this.data,
      o = this.hot * 4,
      m = this.vp,
      cw = this.canvas.clientWidth,
      ch = this.canvas.clientHeight,
      late = this.showsExam();
    const top = late
        ? d[o + 3]! > 0.8
          ? 0.2
          : 1.7
        : Math.max(...this.days[this.hot]!.a.map((v) => v ?? 0)) * this.kwhHeight + 0.2,
      x = d[o]!,
      y = d[o + 1]! + top,
      z = d[o + 2]! + (late && d[o + 3]! > 0.8 ? 0.8 : 0);
    const w = m[3]! * x + m[7]! * y + m[11]! * z + m[15]!,
      X = (((m[0]! * x + m[4]! * y + m[8]! * z + m[12]!) / w) * 0.5 + 0.5) * cw,
      Y = (0.5 - ((m[1]! * x + m[5]! * y + m[9]! * z + m[13]!) / w) * 0.5) * ch;
    const tw = this.tip.offsetWidth,
      th = this.tip.offsetHeight;
    this.tip.style.transform = `translate(${clamp(X - tw / 2, 12, cw - tw - 12).toFixed(1)}px,${clamp(Y - th - 6, 60, ch - th).toFixed(1)}px)`;
  }
  /** The card under the pointer: each card is a plane with a cut edge, so the ray is tested against its own hours. */
  private pick(x: number, y: number) {
    const m = this.view,
      r = this.ray,
      a = (2 * x) / this.canvas.clientWidth - 1,
      b = 1 - (2 * y) / this.canvas.clientHeight,
      v: V3 = [(a - r[2]) / r[0], (b - r[3]) / r[1], -1];
    const dir = [0, 1, 2].map((k) => m[k * 4]! * v[0] + m[k * 4 + 1]! * v[1] + m[k * 4 + 2]! * v[2]) as V3,
      d = this.data;
    let best = -1,
      near = 1e9;
    if (this.showsExam()) {
      for (let i = this.n - 180; i < this.n; i++) {
        const o = i * 4,
          down = d[o + 3]! > 0.8,
          t = down ? -this.eye[1] / dir[1] : (d[o + 2]! - this.eye[2]) / dir[2],
          X = this.eye[0] + t * dir[0] - d[o]!,
          Y = this.eye[1] + t * dir[1],
          Z = this.eye[2] + t * dir[2] - d[o + 2]!;
        if (t > 0 && t < near && Math.abs(X) < 0.25 && (down ? Z > -0.1 && Z < 1.6 : Y > 0 && Y < 1.6)) {
          best = i;
          near = t;
        }
      }
      return best;
    }
    for (let i = 0; i < this.n; i++) {
      const t = (d[i * 4 + 2]! - this.eye[2]) / dir[2];
      if (t <= 0 || t >= near || d[i * 4 + 1]! < -2) continue;
      const h = Math.floor((this.eye[0] + t * dir[0] - d[i * 4]!) / U + 12),
        Y = this.eye[1] + t * dir[1];
      if (h < 0 || h > 23 || Y < 0) continue;
      const q = this.days[i]!,
        top = Math.max(q.a[h] ?? 0, i >= this.red && (this.scene ? !this.scene.year : this.step > 0.5) ? (q.e[h] ?? 0) : 0);
      if (Y < top * this.kwhHeight) {
        best = i;
        near = t;
      }
    }
    return best;
  }
}
