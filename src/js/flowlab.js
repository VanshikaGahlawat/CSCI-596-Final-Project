'use strict';
/*
 * FlowLab — wind-tunnel mode, obstacles, validation and scientific visualization
 * ------------------------------------------------------------------------------
 * Extension module for the real-time fluid simulation in script.js, which builds on
 * WebGL-Fluid-Simulation by P. Dobryakov (MIT licence, see LICENSE).
 *
 * What this file adds on top of the original playground solver in script.js:
 *   1. "Wind tunnel" mode: uniform inflow, outflow boundary, free-slip channel walls and
 *      solid obstacles (cylinder, square, flat plate, NACA-0012 aerofoil, or user-painted).
 *   2. A solver for that mode with physical viscosity (explicit diffusion, set by the Reynolds
 *      number), obstacle-aware projection, warm-started pressure, and a choice of
 *      semi-Lagrangian or MacCormack advection.
 *   3. A velocity probe in the wake, live Strouhal-number estimate and an automated Reynolds
 *      sweep that compares St(Re) with Roshko's (1954) experimental correlation.
 *   4. Scientific visualization: vorticity / speed / pressure colour maps with a colour bar,
 *      velocity arrow glyphs and GPU-advected tracer particles (both modes).
 *
 * Grid units: lengths are in cells, time in seconds of simulated time, velocity in cells/s.
 */

const FlowLab = (() => {

    // ------------------------------------------------------------------ state

    const lab = {
        mode: 'playground',       // 'playground' (original) | 'tunnel'
        view: 'dye',              // 'dye' | 'vorticity' | 'speed' | 'pressure'
        arrows: false,
        particles: false,
        rangeExp: 0,              // colour range multiplier = 2^rangeExp
        shape: 'circle',          // see SHAPES
        angleDeg: 0,
        size: 1,                  // obstacle scale factor (D = size * baseD)
        Re: 100,
        scheme: 'maccormack',     // 'semi-lagrangian' | 'maccormack'
        stepsPerFrame: 2,
        res: 192,                 // cells across the channel height
        dt: 1 / 60,               // fixed time step in tunnel mode
        pressureIters: 60,
        // derived geometry (cells), set in initTunnel()
        W: 0, H: 0, D: 16, baseD: 16, U: 48, cx: 0, cy: 0, probe: [0, 0],
        time: 0,
        tChange: 0,               // sim time of the last change to Re / geometry
        samples: [],              // probe samples {t, v} (v normalised by U)
        sweep: null,              // running Reynolds sweep state
        results: [],              // {scheme, Re, St}
        playgroundView: true,
    };

    const SHAPES = { circle: 0, square: 1, plate: 2, airfoil: 3, none: 4, ellipse: 5, triangle: 6, tandem: 7 };
    // Shapes whose orientation matters (the angle slider is shown only for these).
    const ROTATABLE = new Set(['square', 'plate', 'airfoil', 'ellipse', 'triangle', 'tandem']);

    // 5-stop colour maps (piecewise linear), shared by the GLSL shader and the colour bar.
    const CMAPS = {
        viridis:  ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725'],
        diverging: ['#2166ac', '#67a9cf', '#f7f7f7', '#ef8a62', '#b2182b'],
    };

    // Per-view colour-map, range and label. `tunnel` ranges are non-dimensional.
    const VIEWS = {
        vorticity: { cmap: 'diverging', tunnel: [-5, 5],     play: [-200, 200], label: ['Vorticity ωD/U', 'Vorticity ω (1/s)'] },
        speed:     { cmap: 'viridis',   tunnel: [0, 1.6],    play: [0, 600],    label: ['Speed |u|/U', 'Speed |u| (cells/s)'] },
        pressure:  { cmap: 'diverging', tunnel: [-1.5, 1.5], play: [-60, 60],   label: ['Pressure coefficient Cp', 'Pressure (solver units)'] },
    };

    const caps = {
        webgl2: typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext,
        float: false,
        vertexTextures: gl.getParameter(gl.MAX_VERTEX_TEXTURE_IMAGE_UNITS) > 0,
    };
    caps.float = caps.webgl2 && !!ext.supportLinearFiltering &&
        supportRenderTextureFormat(gl, gl.RG32F, gl.RG, gl.FLOAT) &&
        supportRenderTextureFormat(gl, gl.RGBA32F, gl.RGBA, gl.FLOAT);

    // ---------------------------------------------------------------- shaders

    const H_PRECISION = `precision highp float;\nprecision highp sampler2D;\n`;

    // Exact obstacle geometry as a signed distance (in cells; < 0 inside), shared by the solver
    // mask and the display so the drawn outline is exactly the body the flow sees.
    const SHAPE_SDF = `
        uniform vec2 center;      // cells
        uniform float D;          // cells
        uniform float angle;      // radians, nose-up
        uniform int shape;

        float sdBox (vec2 p, vec2 b) {
            vec2 d = abs(p) - b;
            return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
        }

        float nacaHalfThickness (float x) {   // NACA 0012, x = chord fraction
            return 0.6 * (0.2969 * sqrt(x) - 0.1260 * x - 0.3516 * x * x
                          + 0.2843 * x * x * x - 0.1015 * x * x * x * x);
        }

        float shapeSDF (vec2 cell) {
            vec2 p = cell - center;
            float c = cos(angle), s = sin(angle);
            vec2 q = vec2(c * p.x - s * p.y, s * p.x + c * p.y);   // body frame
            if (shape == 0) return length(p) - 0.5 * D;                       // circular cylinder
            if (shape == 1) return sdBox(q, vec2(0.5 * D));                   // square
            if (shape == 2) return sdBox(q, vec2(0.1 * D, 0.5 * D));          // flat plate
            if (shape == 3) {                                                 // NACA 0012, chord 3D
                float chord = 3.0 * D;
                float x = (q.x + 0.5 * chord) / chord;
                float dy = abs(q.y) - chord * nacaHalfThickness(clamp(x, 0.0, 1.0));
                return max(dy, max(-x, x - 1.0) * chord);
            }
            if (shape == 5) {                                                 // ellipse 2D x 0.7D
                vec2 ab = vec2(D, 0.35 * D);
                float k0 = length(q / ab);
                float k1 = length(q / (ab * ab));
                return k1 > 0.0 ? k0 * (k0 - 1.0) / k1 : -0.35 * D;
            }
            if (shape == 6) {                                                 // wedge, apex upstream
                float side = (abs(q.y) - 0.5 * q.x - 0.25 * D) / sqrt(1.25);
                return max(side, abs(q.x) - 0.5 * D);
            }
            if (shape == 7)                                                   // tandem cylinders, 3D apart
                return min(length(q - vec2(-1.5 * D, 0.0)), length(q - vec2(1.5 * D, 0.0))) - 0.5 * D;
            return 1e5;                                                       // none
        }
    `;

    // Rasterise the obstacle (plus any painted walls) into the solver mask (1 = solid).
    const maskShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + SHAPE_SDF + `
        varying vec2 vUv;
        uniform vec2 gridSize;
        uniform sampler2D uPaint;
        void main () {
            float solid = shapeSDF(vUv * gridSize) <= 0.0 ? 1.0 : 0.0;
            solid = max(solid, step(0.5, texture2D(uPaint, vUv).x));
            gl_FragColor = vec4(solid, 0.0, 0.0, 1.0);
        }
    `);

    // Paint / erase a disc in the mask (shift-drag in tunnel mode).
    const maskPaintShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        varying vec2 vUv;
        uniform sampler2D uTarget;
        uniform vec2 pointA;          // stroke segment from the previous to the current mouse position
        uniform vec2 pointB;
        uniform float radius;
        uniform float value;
        uniform float aspectRatio;
        void main () {
            vec2 a = vec2(pointA.x * aspectRatio, pointA.y);
            vec2 b = vec2(pointB.x * aspectRatio, pointB.y);
            vec2 p = vec2(vUv.x * aspectRatio, vUv.y);
            vec2 ab = b - a;
            float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
            float m = texture2D(uTarget, vUv).x;
            if (length(p - (a + t * ab)) < radius) m = value;
            gl_FragColor = vec4(m, 0.0, 0.0, 1.0);
        }
    `);

    // Initial condition: uniform stream outside obstacles.
    const fillShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        varying vec2 vUv;
        uniform sampler2D uMask;
        uniform float U;
        void main () {
            vec2 v = texture2D(uMask, vUv).x > 0.5 ? vec2(0.0) : vec2(U, 0.0);
            gl_FragColor = vec4(v, 0.0, 1.0);
        }
    `);

    // Velocity boundary conditions: no-slip solids, uniform inflow, free-slip walls.
    const boundaryShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        varying vec2 vUv;
        uniform sampler2D uVelocity;
        uniform sampler2D uMask;
        uniform vec2 texelSize;
        uniform float U;
        void main () {
            vec2 v = texture2D(uVelocity, vUv).xy;
            if (texture2D(uMask, vUv).x > 0.5) v = vec2(0.0);
            if (vUv.x < 1.5 * texelSize.x) v = vec2(U, 0.0);
            if (vUv.y < texelSize.y || vUv.y > 1.0 - texelSize.y) v.y = 0.0;
            gl_FragColor = vec4(v, 0.0, 1.0);
        }
    `);

    // Explicit viscous diffusion  u += nu*dt*Laplacian(u)  (ghost value -C at solid walls = no-slip).
    const diffuseShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        varying vec2 vUv;
        varying vec2 vL;
        varying vec2 vR;
        varying vec2 vT;
        varying vec2 vB;
        uniform sampler2D uVelocity;
        uniform sampler2D uMask;
        uniform float nuDt;
        void main () {
            vec2 C = texture2D(uVelocity, vUv).xy;
            vec2 L = texture2D(uMask, vL).x > 0.5 ? -C : texture2D(uVelocity, vL).xy;
            vec2 R = texture2D(uMask, vR).x > 0.5 ? -C : texture2D(uVelocity, vR).xy;
            vec2 T = texture2D(uMask, vT).x > 0.5 ? -C : texture2D(uVelocity, vT).xy;
            vec2 B = texture2D(uMask, vB).x > 0.5 ? -C : texture2D(uVelocity, vB).xy;
            gl_FragColor = vec4(C + nuDt * (L + R + T + B - 4.0 * C), 0.0, 1.0);
        }
    `);

    // Divergence with obstacle, inflow, outflow and wall boundary conditions.
    const divergenceObsShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        varying vec2 vUv;
        varying vec2 vL;
        varying vec2 vR;
        varying vec2 vT;
        varying vec2 vB;
        uniform sampler2D uVelocity;
        uniform sampler2D uMask;
        uniform float U;
        void main () {
            vec2 C = texture2D(uVelocity, vUv).xy;
            float L = texture2D(uMask, vL).x > 0.5 ? 0.0 : texture2D(uVelocity, vL).x;
            float R = texture2D(uMask, vR).x > 0.5 ? 0.0 : texture2D(uVelocity, vR).x;
            float T = texture2D(uMask, vT).x > 0.5 ? 0.0 : texture2D(uVelocity, vT).y;
            float B = texture2D(uMask, vB).x > 0.5 ? 0.0 : texture2D(uVelocity, vB).y;
            if (vL.x < 0.0) L = U;         // inflow
            if (vR.x > 1.0) R = C.x;       // zero-gradient outflow
            if (vT.y > 1.0) T = -C.y;      // walls
            if (vB.y < 0.0) B = -C.y;
            float div = 0.5 * (R - L + T - B);
            if (texture2D(uMask, vUv).x > 0.5) div = 0.0;
            gl_FragColor = vec4(div, 0.0, 0.0, 1.0);
        }
    `);

    // Jacobi iteration for the pressure Poisson equation (Neumann at solids, p = 0 at the outlet).
    const pressureObsShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        varying vec2 vUv;
        varying vec2 vL;
        varying vec2 vR;
        varying vec2 vT;
        varying vec2 vB;
        uniform sampler2D uPressure;
        uniform sampler2D uDivergence;
        uniform sampler2D uMask;
        void main () {
            float C = texture2D(uPressure, vUv).x;
            float L = texture2D(uMask, vL).x > 0.5 ? C : texture2D(uPressure, vL).x;
            float R = texture2D(uMask, vR).x > 0.5 ? C : texture2D(uPressure, vR).x;
            float T = texture2D(uMask, vT).x > 0.5 ? C : texture2D(uPressure, vT).x;
            float B = texture2D(uMask, vB).x > 0.5 ? C : texture2D(uPressure, vB).x;
            if (vR.x > 1.0) R = 0.0;
            float p = 0.25 * (L + R + T + B - texture2D(uDivergence, vUv).x);
            if (texture2D(uMask, vUv).x > 0.5) p = 0.0;
            gl_FragColor = vec4(p, 0.0, 0.0, 1.0);
        }
    `);

    // Projection: subtract the (central-difference) pressure gradient.
    const gradientObsShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        varying vec2 vUv;
        varying vec2 vL;
        varying vec2 vR;
        varying vec2 vT;
        varying vec2 vB;
        uniform sampler2D uPressure;
        uniform sampler2D uVelocity;
        uniform sampler2D uMask;
        void main () {
            float C = texture2D(uPressure, vUv).x;
            float L = texture2D(uMask, vL).x > 0.5 ? C : texture2D(uPressure, vL).x;
            float R = texture2D(uMask, vR).x > 0.5 ? C : texture2D(uPressure, vR).x;
            float T = texture2D(uMask, vT).x > 0.5 ? C : texture2D(uPressure, vT).x;
            float B = texture2D(uMask, vB).x > 0.5 ? C : texture2D(uPressure, vB).x;
            if (vR.x > 1.0) R = 0.0;
            vec2 v = texture2D(uVelocity, vUv).xy - 0.5 * vec2(R - L, T - B);
            if (texture2D(uMask, vUv).x > 0.5) v = vec2(0.0);
            gl_FragColor = vec4(v, 0.0, 1.0);
        }
    `);

    // MacCormack correction (Selle et al. 2008) with min/max limiter.
    const maccormackShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        varying vec2 vUv;
        uniform sampler2D uSource;     // phi^n
        uniform sampler2D uForward;    // phi^  = A(phi^n)
        uniform sampler2D uBackward;   // phi~  = A^R(phi^)
        uniform sampler2D uVelocity;
        uniform vec2 texelSize;
        uniform float dt;
        void main () {
            vec2 phiHat = texture2D(uForward, vUv).xy;
            vec2 result = phiHat + 0.5 * (texture2D(uSource, vUv).xy - texture2D(uBackward, vUv).xy);

            vec2 coord = vUv - dt * texture2D(uVelocity, vUv).xy * texelSize;
            vec2 st = coord / texelSize - 0.5;
            vec2 i0 = floor(st);
            vec2 a = texture2D(uSource, (i0 + vec2(0.5, 0.5)) * texelSize).xy;
            vec2 b = texture2D(uSource, (i0 + vec2(1.5, 0.5)) * texelSize).xy;
            vec2 c = texture2D(uSource, (i0 + vec2(0.5, 1.5)) * texelSize).xy;
            vec2 d = texture2D(uSource, (i0 + vec2(1.5, 1.5)) * texelSize).xy;
            result = clamp(result, min(min(a, b), min(c, d)), max(max(a, b), max(c, d)));
            gl_FragColor = vec4(result, 0.0, 1.0);
        }
    `);

    // Smoke rake: inject coloured dye streaks at the inlet.
    const smokeShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        varying vec2 vUv;
        uniform sampler2D uDye;
        uniform float stripes;
        void main () {
            vec4 c = texture2D(uDye, vUv);
            if (vUv.x < 0.012) {
                float band = vUv.y * stripes;
                float f = fract(band);
                float k = mod(floor(band), 3.0);
                vec3 col = k < 0.5 ? vec3(0.95, 0.25, 0.2) : (k < 1.5 ? vec3(0.2, 0.85, 0.35) : vec3(0.25, 0.45, 1.0));
                c = (f > 0.38 && f < 0.62) ? vec4(col, 1.0) : vec4(0.0, 0.0, 0.0, 1.0);
            }
            gl_FragColor = c;
        }
    `);

    // Sample the velocity at the probe point (rendered into a 1x1 float target and read back).
    const probeShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        uniform sampler2D uVelocity;
        uniform vec2 point;
        void main () {
            gl_FragColor = vec4(texture2D(uVelocity, point).xy, 0.0, 1.0);
        }
    `);

    // Colour-mapped field display with obstacle overlay.
    const fieldShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + SHAPE_SDF + `
        varying vec2 vUv;
        uniform sampler2D uField;
        uniform sampler2D uPaint;      // user-painted walls
        uniform vec2 gridSize;
        uniform float cellsPerPixel;
        uniform int quantity;          // 0 dye, 1 scalar (x), 2 vector magnitude (xy)
        uniform float scale;
        uniform float vmin;
        uniform float vmax;
        uniform vec3 cmap[5];

        vec3 colormap (float t) {
            t = clamp(t, 0.0, 1.0) * 4.0;
            if (t < 1.0) return mix(cmap[0], cmap[1], t);
            if (t < 2.0) return mix(cmap[1], cmap[2], t - 1.0);
            if (t < 3.0) return mix(cmap[2], cmap[3], t - 2.0);
            return mix(cmap[3], cmap[4], t - 3.0);
        }

        void main () {
            vec4 f = texture2D(uField, vUv);
            vec3 col;
            if (quantity == 0) {
                col = clamp(f.rgb, 0.0, 1.0);
            } else {
                float v = (quantity == 1 ? f.x : length(f.xy)) * scale;
                col = colormap((v - vmin) / (vmax - vmin));
            }
            // --- obstacle: flat fill + outline, anti-aliased at screen resolution ---
            float d = shapeSDF(vUv * gridSize) / cellsPerPixel;          // signed distance in pixels
            float body = clamp(0.5 - d, 0.0, 1.0);
            float edge = clamp(1.6 - abs(d + 0.6), 0.0, 1.0);            // ~1.5 px outline on the boundary
            float painted = smoothstep(0.35, 0.65, texture2D(uPaint, vUv).x);
            col = mix(col, vec3(0.74, 0.77, 0.81), max(body, painted));
            col = mix(col, vec3(0.13, 0.14, 0.16), edge);
            gl_FragColor = vec4(col, 1.0);
        }
    `);

    // Tracer particles: RK2 advection on the GPU; dead particles respawn.
    const particleInitShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        varying vec2 vUv;
        uniform float seed;
        float hash (vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
        void main () {
            gl_FragColor = vec4(hash(vUv + seed), hash(vUv.yx * 1.37 + seed + 0.17), hash(vUv * 2.11 + seed) * 4.0, 1.0);
        }
    `);

    const particleUpdateShader = compileShader(gl.FRAGMENT_SHADER, H_PRECISION + `
        varying vec2 vUv;
        uniform sampler2D uState;
        uniform sampler2D uVelocity;
        uniform sampler2D uMask;
        uniform vec2 velTexel;
        uniform float dt;
        uniform float seed;
        uniform float tunnel;
        uniform float life;
        float hash (vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
        void main () {
            vec4 s = texture2D(uState, vUv);
            vec2 p = s.xy;
            float age = s.z + dt;
            vec2 v1 = texture2D(uVelocity, p).xy;
            vec2 mid = p + 0.5 * dt * v1 * velTexel;
            vec2 v2 = texture2D(uVelocity, mid).xy;
            p += dt * v2 * velTexel;
            bool dead = p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || age > life
                        || texture2D(uMask, p).x > 0.5;
            if (dead) {
                float r1 = hash(vUv + seed);
                float r2 = hash(vUv.yx * 1.37 + seed + 0.31);
                p = tunnel > 0.5 ? vec2(r1 * 0.02, r2) : vec2(r1, r2);
                age = tunnel > 0.5 ? 0.0 : hash(vUv * 3.7 + seed) * 0.5 * life;
            }
            gl_FragColor = vec4(p, age, 1.0);
        }
    `);

    const particleVertexShader = compileShader(gl.VERTEX_SHADER, `
        precision highp float;
        attribute vec2 aIndex;
        uniform sampler2D uState;
        uniform float pointSize;
        void main () {
            vec2 p = texture2D(uState, aIndex).xy;
            gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
            gl_PointSize = pointSize;
        }
    `);

    const particleFragmentShader = compileShader(gl.FRAGMENT_SHADER, `
        precision mediump float;
        uniform vec4 color;
        void main () {
            vec2 d = gl_PointCoord - 0.5;
            if (dot(d, d) > 0.25) discard;
            gl_FragColor = color;
        }
    `);

    // Arrow glyphs: each arrow is 3 line segments built in the vertex shader from the velocity.
    const arrowVertexShader = compileShader(gl.VERTEX_SHADER, `
        precision highp float;
        attribute vec3 aArrow;       // xy = grid point (uv), z = vertex role
        uniform sampler2D uVelocity;
        uniform vec2 resolution;
        uniform float spacing;
        uniform float vRef;
        void main () {
            vec2 v = texture2D(uVelocity, aArrow.xy).xy;
            float sp = length(v);
            vec2 dir = sp > 1e-6 ? v / sp : vec2(1.0, 0.0);
            float len = min(sp / vRef, 1.4) * spacing * 0.85;
            vec2 tail = aArrow.xy * resolution - 0.5 * len * dir;
            vec2 tip = tail + len * dir;
            vec2 perp = vec2(-dir.y, dir.x);
            float h = 0.35 * len;
            vec2 p = tail;
            if (aArrow.z > 0.5) p = tip;
            if (aArrow.z > 1.5) p = tip - h * dir + 0.5 * h * perp;
            if (aArrow.z > 2.5) p = tip - h * dir - 0.5 * h * perp;
            gl_Position = vec4(p / resolution * 2.0 - 1.0, 0.0, 1.0);
        }
    `);

    const maskProgram          = new ShaderProgram(baseVertexShader, maskShader);
    const maskPaintProgram     = new ShaderProgram(baseVertexShader, maskPaintShader);
    const fillProgram          = new ShaderProgram(baseVertexShader, fillShader);
    const boundaryProgram      = new ShaderProgram(baseVertexShader, boundaryShader);
    const diffuseProgram       = new ShaderProgram(baseVertexShader, diffuseShader);
    const divergenceObsProgram = new ShaderProgram(baseVertexShader, divergenceObsShader);
    const pressureObsProgram   = new ShaderProgram(baseVertexShader, pressureObsShader);
    const gradientObsProgram   = new ShaderProgram(baseVertexShader, gradientObsShader);
    const maccormackProgram    = new ShaderProgram(baseVertexShader, maccormackShader);
    const smokeProgram         = new ShaderProgram(baseVertexShader, smokeShader);
    const probeProgram         = new ShaderProgram(baseVertexShader, probeShader);
    const fieldProgram         = new ShaderProgram(baseVertexShader, fieldShader);
    const particleInitProgram  = new ShaderProgram(baseVertexShader, particleInitShader);
    const particleUpdateProgram = new ShaderProgram(baseVertexShader, particleUpdateShader);
    const particleDrawProgram  = new ShaderProgram(particleVertexShader, particleFragmentShader);
    const arrowProgram         = new ShaderProgram(arrowVertexShader, colorShader);

    // ----------------------------------------------------------- framebuffers

    let mask = null;          // DoubleFBO, 1 = solid
    let advA = null, advB = null;  // MacCormack temporaries
    let vizScalar = null;     // linear-filtered copy of curl/pressure for display
    let paint = null;         // DoubleFBO of user-painted walls (merged into the mask)
    let probeFBO = null;
    let particles = null;
    const PARTICLE_DIM = 64;  // 64 x 64 = 4096 tracers
    let particleIndexBuffer = null;
    let arrowBuffer = null, arrowCount = 0, arrowKey = '';

    function formats () {
        if (caps.float) {
            return {
                type: gl.FLOAT,
                rg: { internalFormat: gl.RG32F, format: gl.RG },
                r: { internalFormat: gl.R32F, format: gl.RED },
                rgba: { internalFormat: gl.RGBA32F, format: gl.RGBA },
            };
        }
        return { type: ext.halfFloatTexType, rg: ext.formatRG, r: ext.formatR, rgba: ext.formatRGBA };
    }

    const linear = () => (ext.supportLinearFiltering ? gl.LINEAR : gl.NEAREST);

    // Buffers used by the visualization layer in both modes (sized to the current velocity grid).
    function ensureVizBuffers () {
        const f = formats();
        const w = velocity.width, h = velocity.height;
        if (!vizScalar || vizScalar.width !== w || vizScalar.height !== h)
            vizScalar = createFBO(w, h, f.r.internalFormat, f.r.format, f.type, linear());
        if (!paint || paint.width !== w || paint.height !== h)
            paint = createDoubleFBO(w, h, f.r.internalFormat, f.r.format, f.type, linear());
        if (!mask || mask.width !== w || mask.height !== h) {
            mask = createDoubleFBO(w, h, f.r.internalFormat, f.r.format, f.type, linear());
            if (lab.mode === 'tunnel') rebuildMask();
        }
        if (!probeFBO && (caps.webgl2))
            probeFBO = createFBO(1, 1, f.rgba.internalFormat, f.rgba.format, f.type, gl.NEAREST);
    }

    function initTunnel () {
        const f = formats();
        const sim = getResolution(lab.res);
        const dyeRes = getResolution(config.DYE_RESOLUTION);
        lab.W = sim.width;
        lab.H = sim.height;
        const across = Math.min(sim.width, sim.height);
        lab.baseD = Math.round(across / 12);
        lab.D = Math.round(lab.baseD * lab.size);
        lab.U = 3 * lab.baseD;   // CFL = U*dt = 0.05*baseD cells per step
        lab.cx = Math.round(Math.max(3 * lab.baseD, 0.22 * lab.W));
        lab.cy = lab.H / 2;
        updateProbe();

        velocity   = createDoubleFBO(sim.width, sim.height, f.rg.internalFormat, f.rg.format, f.type, linear());
        pressure   = createDoubleFBO(sim.width, sim.height, f.r.internalFormat, f.r.format, f.type, gl.NEAREST);
        divergence = createFBO(sim.width, sim.height, f.r.internalFormat, f.r.format, f.type, gl.NEAREST);
        curl       = createFBO(sim.width, sim.height, f.r.internalFormat, f.r.format, f.type, gl.NEAREST);
        advA       = createFBO(sim.width, sim.height, f.rg.internalFormat, f.rg.format, f.type, linear());
        advB       = createFBO(sim.width, sim.height, f.rg.internalFormat, f.rg.format, f.type, linear());
        dye = createDoubleFBO(dyeRes.width, dyeRes.height, ext.formatRGBA.internalFormat, ext.formatRGBA.format,
                              ext.halfFloatTexType, linear());
        mask = null;
        ensureVizBuffers();
        clearPaint();
        rebuildMask();
        resetFlow();
    }

    function initPlayground () {
        dye = null;
        velocity = null;
        initFramebuffers();
        mask = null;
        ensureVizBuffers();
        gl.bindFramebuffer(gl.FRAMEBUFFER, mask.read.fbo);
        gl.clearColor(0, 0, 0, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        clearPaint();
        multipleSplats(parseInt(Math.random() * 20) + 5);
        resetParticles();
    }

    // Probe sits in the near wake, a few diameters behind the back of the body.
    function updateProbe () {
        const back = lab.shape === 'tandem' ? 2 * lab.D : lab.shape === 'airfoil' ? 1.5 * lab.D
                   : lab.shape === 'ellipse' ? lab.D : 0.5 * lab.D;
        lab.probe = [Math.min(Math.round(lab.cx + back + 2.5 * lab.D), lab.W - 3), Math.round(lab.cy)];
    }

    // Rough grab radius (cells) around the obstacle centre, used for drag-to-move.
    function grabRadius () {
        const r = { circle: 0.5, square: 0.71, plate: 0.5, airfoil: 1.5, ellipse: 1.0, triangle: 0.6, tandem: 2.0 }[lab.shape];
        return r === undefined ? -1 : r * lab.D + 4;
    }

    function setSize (size) {
        lab.size = size;
        lab.D = Math.max(4, Math.round(lab.baseD * size));
        updateProbe();
        rebuildMask();
        markChange();
        syncControls();
    }

    function rebuildMask () {
        maskProgram.bind();
        gl.uniform2f(maskProgram.uniforms.gridSize, mask.width, mask.height);
        gl.uniform2f(maskProgram.uniforms.center, lab.cx, lab.cy);
        gl.uniform1f(maskProgram.uniforms.D, lab.D);
        gl.uniform1f(maskProgram.uniforms.angle, lab.angleDeg * Math.PI / 180);
        gl.uniform1i(maskProgram.uniforms.shape, SHAPES[lab.shape]);
        gl.uniform1i(maskProgram.uniforms.uPaint, paint.read.attach(0));
        blit(mask.write);
        mask.swap();
    }

    function clearPaint () {
        for (const target of [paint.read, paint.write]) {
            gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
            gl.clearColor(0, 0, 0, 1);
            gl.clear(gl.COLOR_BUFFER_BIT);
        }
    }

    // Shift-drag paints walls into their own layer, so erasing never cuts into the chosen shape.
    function paintMask (x, y, solid, from) {
        maskPaintProgram.bind();
        gl.uniform1i(maskPaintProgram.uniforms.uTarget, paint.read.attach(0));
        gl.uniform2f(maskPaintProgram.uniforms.pointA, from ? from[0] : x, from ? from[1] : y);
        gl.uniform2f(maskPaintProgram.uniforms.pointB, x, y);
        gl.uniform1f(maskPaintProgram.uniforms.radius, 0.012);
        gl.uniform1f(maskPaintProgram.uniforms.value, solid ? 1 : 0);
        gl.uniform1f(maskPaintProgram.uniforms.aspectRatio, canvas.width / canvas.height);
        blit(paint.write);
        paint.swap();
        rebuildMask();
    }

    function resetFlow () {
        fillProgram.bind();
        gl.uniform1i(fillProgram.uniforms.uMask, mask.read.attach(0));
        gl.uniform1f(fillProgram.uniforms.U, lab.U);
        blit(velocity.write);
        velocity.swap();
        for (const target of [pressure.read, pressure.write, dye.read, dye.write]) {
            gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
            gl.clearColor(0, 0, 0, 1);
            gl.clear(gl.COLOR_BUFFER_BIT);
        }
        // Small asymmetric kick in the near wake so vortex shedding starts quickly.
        splat((lab.cx + 1.5 * lab.D) / lab.W, (lab.cy + 0.5 * lab.D) / lab.H, 0, 0.6 * lab.U, { r: 0, g: 0, b: 0 });
        lab.time = 0;
        markChange();
        resetParticles();
    }

    function markChange () {
        lab.tChange = lab.time;
        lab.samples = [];
    }

    // ------------------------------------------------------------ tunnel step

    function applyBoundary () {
        boundaryProgram.bind();
        gl.uniform2f(boundaryProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
        gl.uniform1i(boundaryProgram.uniforms.uVelocity, velocity.read.attach(0));
        gl.uniform1i(boundaryProgram.uniforms.uMask, mask.read.attach(1));
        gl.uniform1f(boundaryProgram.uniforms.U, lab.U);
        blit(velocity.write);
        velocity.swap();
    }

    function advect (sourceTex, velocityTex, target, dt) {
        advectionProgram.bind();
        gl.uniform2f(advectionProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
        if (!ext.supportLinearFiltering)
            gl.uniform2f(advectionProgram.uniforms.dyeTexelSize, target.texelSizeX, target.texelSizeY);
        gl.uniform1i(advectionProgram.uniforms.uVelocity, velocityTex.attach(0));
        gl.uniform1i(advectionProgram.uniforms.uSource, sourceTex.attach(1));
        gl.uniform1f(advectionProgram.uniforms.dt, dt);
        gl.uniform1f(advectionProgram.uniforms.dissipation, 0.0);
        blit(target);
    }

    function advectVelocity (dt) {
        if (lab.scheme === 'semi-lagrangian') {
            advect(velocity.read, velocity.read, velocity.write, dt);
            velocity.swap();
            return;
        }
        advect(velocity.read, velocity.read, advA, dt);    // forward
        advect(advA, velocity.read, advB, -dt);            // backward
        maccormackProgram.bind();
        gl.uniform2f(maccormackProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
        gl.uniform1f(maccormackProgram.uniforms.dt, dt);
        gl.uniform1i(maccormackProgram.uniforms.uSource, velocity.read.attach(0));
        gl.uniform1i(maccormackProgram.uniforms.uForward, advA.attach(1));
        gl.uniform1i(maccormackProgram.uniforms.uBackward, advB.attach(2));
        gl.uniform1i(maccormackProgram.uniforms.uVelocity, velocity.read.attach(3));
        blit(velocity.write);
        velocity.swap();
    }

    function diffuse (dt) {
        const nu = lab.U * lab.D / lab.Re;
        const substeps = Math.min(64, Math.max(1, Math.ceil(nu * dt / 0.2) || 1));   // hard cap keeps a bad Re from hanging the tab
        diffuseProgram.bind();
        gl.uniform2f(diffuseProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
        gl.uniform1i(diffuseProgram.uniforms.uMask, mask.read.attach(1));
        gl.uniform1f(diffuseProgram.uniforms.nuDt, nu * dt / substeps);
        for (let i = 0; i < substeps; i++) {
            gl.uniform1i(diffuseProgram.uniforms.uVelocity, velocity.read.attach(0));
            blit(velocity.write);
            velocity.swap();
        }
    }

    function project () {
        divergenceObsProgram.bind();
        gl.uniform2f(divergenceObsProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
        gl.uniform1i(divergenceObsProgram.uniforms.uVelocity, velocity.read.attach(0));
        gl.uniform1i(divergenceObsProgram.uniforms.uMask, mask.read.attach(1));
        gl.uniform1f(divergenceObsProgram.uniforms.U, lab.U);
        blit(divergence);

        // Warm start: keep last step's pressure as the initial guess.
        pressureObsProgram.bind();
        gl.uniform2f(pressureObsProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
        gl.uniform1i(pressureObsProgram.uniforms.uDivergence, divergence.attach(0));
        gl.uniform1i(pressureObsProgram.uniforms.uMask, mask.read.attach(2));
        for (let i = 0; i < lab.pressureIters; i++) {
            gl.uniform1i(pressureObsProgram.uniforms.uPressure, pressure.read.attach(1));
            blit(pressure.write);
            pressure.swap();
        }

        gradientObsProgram.bind();
        gl.uniform2f(gradientObsProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
        gl.uniform1i(gradientObsProgram.uniforms.uPressure, pressure.read.attach(0));
        gl.uniform1i(gradientObsProgram.uniforms.uVelocity, velocity.read.attach(1));
        gl.uniform1i(gradientObsProgram.uniforms.uMask, mask.read.attach(2));
        blit(velocity.write);
        velocity.swap();
    }

    function advectDye (dt) {
        advect(dye.read, velocity.read, dye.write, dt);
        dye.swap();
        smokeProgram.bind();
        gl.uniform1i(smokeProgram.uniforms.uDye, dye.read.attach(0));
        gl.uniform1f(smokeProgram.uniforms.stripes, 14.0);
        blit(dye.write);
        dye.swap();
    }

    const probeBuffer = new Float32Array(4);
    function sampleProbe () {
        if (!probeFBO) return;
        probeProgram.bind();
        gl.uniform1i(probeProgram.uniforms.uVelocity, velocity.read.attach(0));
        gl.uniform2f(probeProgram.uniforms.point, (lab.probe[0] + 0.5) / lab.W, (lab.probe[1] + 0.5) / lab.H);
        blit(probeFBO);
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, probeBuffer);
        lab.samples.push({ t: lab.time, v: probeBuffer[1] / lab.U });
        if (lab.samples.length > 30000) lab.samples.splice(0, 10000);
    }

    function tunnelStep () {
        gl.disable(gl.BLEND);
        const dt = lab.dt;
        for (let s = 0; s < lab.stepsPerFrame; s++) {
            advectVelocity(dt);
            applyBoundary();
            diffuse(dt);
            project();
            applyBoundary();
            advectDye(dt);
            lab.time += dt;
            sampleProbe();
            if (lab.particles) updateParticles(dt);
        }
        if (lab.sweep) sweepTick();
    }

    // -------------------------------------------------------- measurement

    // Shedding frequency from upward zero crossings of the transverse probe velocity
    // (with hysteresis), using only samples taken after the settling period.
    function settleTime () { return 40 * lab.D / lab.U; }

    function estimateShedding () {
        const t0 = lab.tChange + settleTime();
        const s = lab.samples.filter(p => p.t >= t0);
        if (s.length < 60) return null;
        let mean = 0;
        for (const p of s) mean += p.v;
        mean /= s.length;
        let rms = 0;
        for (const p of s) rms += (p.v - mean) ** 2;
        rms = Math.sqrt(rms / s.length);
        if (rms < 0.01) return { steady: true, rms };
        const h = 0.3 * rms;
        const crossings = [];
        let armed = false;
        for (let i = 1; i < s.length; i++) {
            const a = s[i - 1].v - mean, b = s[i].v - mean;
            if (b < -h) armed = true;
            if (armed && a <= 0 && b > 0) {
                crossings.push(s[i - 1].t + (s[i].t - s[i - 1].t) * (-a) / (b - a));
                armed = false;
            }
        }
        if (crossings.length < 3) return null;
        const recent = crossings.slice(-11);
        const period = (recent[recent.length - 1] - recent[0]) / (recent.length - 1);
        const f = 1 / period;
        return { f, St: f * lab.D / lab.U, periods: crossings.length - 1, rms };
    }

    const roshko = Re => 0.212 - 4.5 / Re;   // Roshko (1954), fitted for 50 <= Re < 200

    // ---------------------------------------------------------- Re sweep

    const SWEEP_RE = [60, 80, 100, 125, 150, 200];

    function startSweep () {
        if (lab.mode !== 'tunnel') setMode('tunnel');
        if (lab.shape !== 'circle' || lab.size !== 1) {
            // validation always uses the reference set-up: unit-size cylinder at the default position
            lab.shape = 'circle'; lab.size = 1;
            initTunnel();
            syncControls();
        }
        lab.results = lab.results.filter(r => r.scheme !== lab.scheme);
        lab.sweep = { index: 0 };
        setRe(SWEEP_RE[0]);
        updateSweepButton();
    }

    function stopSweep () {
        lab.sweep = null;
        updateSweepButton();
    }

    function sweepTick () {
        const elapsed = lab.time - lab.tChange - settleTime();
        if (elapsed < 0) return;
        const est = estimateShedding();
        const Re = SWEEP_RE[lab.sweep.index];
        const done = est && !est.steady && est.periods >= 8;
        const timeout = elapsed > 80 * lab.D / lab.U;
        if (!done && !timeout) return;
        lab.results.push({ scheme: lab.scheme, Re, St: done ? est.St : NaN });
        lab.sweep.index++;
        if (lab.sweep.index >= SWEEP_RE.length) stopSweep();
        else setRe(SWEEP_RE[lab.sweep.index]);
        renderResultsTable();
    }

    function setRe (Re) {
        lab.Re = Re;
        markChange();
        syncControls();
    }

    // ---------------------------------------------------------- particles

    function resetParticles () {
        if (!caps.float || !caps.vertexTextures) return;
        if (!particles) {
            particles = createDoubleFBO(PARTICLE_DIM, PARTICLE_DIM, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST);
            const idx = new Float32Array(PARTICLE_DIM * PARTICLE_DIM * 2);
            for (let j = 0, k = 0; j < PARTICLE_DIM; j++)
                for (let i = 0; i < PARTICLE_DIM; i++) {
                    idx[k++] = (i + 0.5) / PARTICLE_DIM;
                    idx[k++] = (j + 0.5) / PARTICLE_DIM;
                }
            particleIndexBuffer = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, particleIndexBuffer);
            gl.bufferData(gl.ARRAY_BUFFER, idx, gl.STATIC_DRAW);
            restoreQuadBuffer();
        }
        particleInitProgram.bind();
        gl.uniform1f(particleInitProgram.uniforms.seed, Math.random() * 100);
        blit(particles.write);
        particles.swap();
    }

    function updateParticles (dt) {
        if (!particles) return;
        particleUpdateProgram.bind();
        gl.uniform1i(particleUpdateProgram.uniforms.uState, particles.read.attach(0));
        gl.uniform1i(particleUpdateProgram.uniforms.uVelocity, velocity.read.attach(1));
        gl.uniform1i(particleUpdateProgram.uniforms.uMask, mask.read.attach(2));
        gl.uniform2f(particleUpdateProgram.uniforms.velTexel, velocity.texelSizeX, velocity.texelSizeY);
        gl.uniform1f(particleUpdateProgram.uniforms.dt, dt);
        gl.uniform1f(particleUpdateProgram.uniforms.seed, Math.random() * 100);
        gl.uniform1f(particleUpdateProgram.uniforms.tunnel, lab.mode === 'tunnel' ? 1 : 0);
        gl.uniform1f(particleUpdateProgram.uniforms.life, lab.mode === 'tunnel' ? 1e9 : 4.0);
        blit(particles.write);
        particles.swap();
    }

    // blit() binds its full-screen quad to attribute 0 once at start-up; anything that changes
    // attribute 0 must put it back afterwards.
    let quadBuffer = null;
    function restoreQuadBuffer () {
        gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.enableVertexAttribArray(0);
    }

    function drawParticles () {
        if (!particles) return;
        const prog = particleDrawProgram;
        prog.bind();
        const loc = gl.getAttribLocation(prog.program, 'aIndex');
        gl.bindBuffer(gl.ARRAY_BUFFER, particleIndexBuffer);
        gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
        gl.enableVertexAttribArray(loc);
        gl.uniform1i(prog.uniforms.uState, particles.read.attach(0));
        gl.uniform1f(prog.uniforms.pointSize, Math.max(2, 2 * (window.devicePixelRatio || 1)));
        const c = lab.view === 'dye' ? [1, 1, 1, 0.8] : [0.05, 0.05, 0.08, 0.55];
        gl.uniform4f(prog.uniforms.color, c[0], c[1], c[2], c[3]);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.drawArrays(gl.POINTS, 0, PARTICLE_DIM * PARTICLE_DIM);
        gl.disable(gl.BLEND);
        restoreQuadBuffer();
    }

    function drawArrows () {
        if (!caps.vertexTextures) return;
        const dpr = window.devicePixelRatio || 1;
        const spacing = 26 * dpr;
        const nx = Math.max(2, Math.floor(gl.drawingBufferWidth / spacing));
        const ny = Math.max(2, Math.floor(gl.drawingBufferHeight / spacing));
        const key = nx + 'x' + ny;
        if (key !== arrowKey) {
            const roles = [0, 1, 1, 2, 1, 3];   // shaft, left head, right head
            const data = new Float32Array(nx * ny * roles.length * 3);
            let k = 0;
            for (let j = 0; j < ny; j++)
                for (let i = 0; i < nx; i++)
                    for (const r of roles) {
                        data[k++] = (i + 0.5) / nx;
                        data[k++] = (j + 0.5) / ny;
                        data[k++] = r;
                    }
            if (!arrowBuffer) arrowBuffer = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, arrowBuffer);
            gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
            arrowCount = nx * ny * roles.length;
            arrowKey = key;
        }
        const prog = arrowProgram;
        prog.bind();
        const loc = gl.getAttribLocation(prog.program, 'aArrow');
        gl.bindBuffer(gl.ARRAY_BUFFER, arrowBuffer);
        gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
        gl.enableVertexAttribArray(loc);
        gl.uniform1i(prog.uniforms.uVelocity, velocity.read.attach(0));
        gl.uniform2f(prog.uniforms.resolution, gl.drawingBufferWidth, gl.drawingBufferHeight);
        gl.uniform1f(prog.uniforms.spacing, spacing);
        gl.uniform1f(prog.uniforms.vRef, lab.mode === 'tunnel' ? lab.U : 300 * Math.pow(2, lab.rangeExp));
        const c = lab.view === 'dye' ? [1, 1, 1, 0.9] : [0.05, 0.05, 0.08, 0.9];
        gl.uniform4f(prog.uniforms.color, c[0], c[1], c[2], c[3]);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.drawArrays(gl.LINES, 0, arrowCount);
        gl.disable(gl.BLEND);
        restoreQuadBuffer();
    }

    // ----------------------------------------------------------- rendering

    function hexToRgb (hex) {
        const n = parseInt(hex.slice(1), 16);
        return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255];
    }

    function viewRange () {
        const v = VIEWS[lab.view];
        const base = lab.mode === 'tunnel' ? v.tunnel : v.play;
        const k = Math.pow(2, lab.rangeExp);
        return [base[0] * k, base[1] * k];
    }

    function drawField () {
        const tunnel = lab.mode === 'tunnel';
        let source, quantity, scale = 1;
        if (lab.view === 'dye') {
            source = dye.read; quantity = 0;
        } else if (lab.view === 'vorticity') {
            curlProgram.bind();
            gl.uniform2f(curlProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
            gl.uniform1i(curlProgram.uniforms.uVelocity, velocity.read.attach(0));
            blit(vizScalar);
            source = vizScalar; quantity = 1;
            scale = tunnel ? lab.D / lab.U : 1;
        } else if (lab.view === 'speed') {
            source = velocity.read; quantity = 2;
            scale = tunnel ? 1 / lab.U : 1;
        } else {
            copyProgram.bind();
            gl.uniform1i(copyProgram.uniforms.uTexture, pressure.read.attach(0));
            blit(vizScalar);
            source = vizScalar; quantity = 1;
            scale = tunnel ? 2 / (lab.dt * lab.U * lab.U) : 1;   // Cp = 2 (p/dt) / U^2
        }
        const range = lab.view === 'dye' ? [0, 1] : viewRange();
        const cmap = CMAPS[lab.view === 'dye' ? 'viridis' : VIEWS[lab.view].cmap].flatMap(hexToRgb);

        gl.disable(gl.BLEND);
        fieldProgram.bind();
        gl.uniform1i(fieldProgram.uniforms.uField, source.attach(0));
        gl.uniform1i(fieldProgram.uniforms.uPaint, paint.read.attach(1));
        gl.uniform2f(fieldProgram.uniforms.gridSize, mask.width, mask.height);
        gl.uniform1f(fieldProgram.uniforms.cellsPerPixel, mask.width / gl.drawingBufferWidth);
        gl.uniform2f(fieldProgram.uniforms.center, lab.cx, lab.cy);
        gl.uniform1f(fieldProgram.uniforms.D, lab.D);
        gl.uniform1f(fieldProgram.uniforms.angle, lab.angleDeg * Math.PI / 180);
        gl.uniform1i(fieldProgram.uniforms.shape, lab.mode === 'tunnel' ? SHAPES[lab.shape] : SHAPES.none);
        gl.uniform1i(fieldProgram.uniforms.quantity, quantity);
        gl.uniform1f(fieldProgram.uniforms.scale, scale);
        gl.uniform1f(fieldProgram.uniforms.vmin, range[0]);
        gl.uniform1f(fieldProgram.uniforms.vmax, range[1]);
        gl.uniform3fv(fieldProgram.uniforms['cmap[0]'], cmap);
        blit(null);
    }

    function labRender () {
        ensureVizBuffers();
        if (lab.mode === 'playground' && lab.view === 'dye') render(null);
        else drawField();
        if (lab.particles) {
            if (lab.mode === 'playground' && !config.PAUSED) updateParticles(1 / 60);
            drawParticles();
        }
        if (lab.arrows) drawArrows();
        updateOverlay();
    }

    // ------------------------------------------------------------- UI glue

    const $ = id => document.getElementById(id);
    let lastPanelUpdate = 0;

    function setMode (mode) {
        if (mode === lab.mode) return;
        lab.mode = mode;
        stopSweep();
        if (mode === 'tunnel') {
            simHooks.step = tunnelStep;
            initTunnel();
        } else {
            simHooks.step = null;
            initPlayground();
        }
        syncControls();
    }

    function syncControls () {
        const tunnel = lab.mode === 'tunnel';
        $('modeSelect').value = lab.mode;
        $('viewSelect').value = lab.view;
        document.querySelectorAll('.shape-tile').forEach(t => t.classList.toggle('active', t.dataset.shape === lab.shape));
        $('angleRow').style.display = ROTATABLE.has(lab.shape) ? '' : 'none';
        $('sizeControl').value = lab.size;
        $('sizeValue').textContent = lab.size.toFixed(1) + '×';
        $('reControl').value = lab.Re;
        $('reValue').textContent = lab.Re;
        $('angleControl').value = lab.angleDeg;
        $('angleValue').textContent = lab.angleDeg + '°';
        $('schemeSelect').value = lab.scheme;
        $('speedControl').value = lab.stepsPerFrame;
        $('speedValue').textContent = lab.stepsPerFrame + '×';
        $('rangeValue').textContent = '×' + Math.pow(2, lab.rangeExp).toFixed(2).replace(/\.?0+$/, '');
        $('rangeControl').value = lab.rangeExp;
        $('arrowsToggle').checked = lab.arrows;
        $('particlesToggle').checked = lab.particles;
        document.querySelectorAll('.playground-only').forEach(el => el.style.display = tunnel ? 'none' : '');
        document.querySelectorAll('.tunnel-only').forEach(el => el.style.display = tunnel ? '' : 'none');
        $('particlesToggle').disabled = !(caps.float && caps.vertexTextures);
        $('arrowsToggle').disabled = !caps.vertexTextures;
        updateLegend();
    }

    function updateLegend () {
        const legend = $('legend');
        if (lab.view === 'dye') { legend.style.display = 'none'; return; }
        legend.style.display = '';
        const v = VIEWS[lab.view];
        const range = viewRange();
        const c = $('legendBar');
        const ctx = c.getContext('2d');
        const grad = ctx.createLinearGradient(0, 0, c.width, 0);
        CMAPS[v.cmap].forEach((hex, i) => grad.addColorStop(i / 4, hex));
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, c.width, c.height);
        const fmt = x => (Math.abs(x) >= 100 ? x.toFixed(0) : +x.toPrecision(2)).toString();
        $('legendTitle').textContent = v.label[lab.mode === 'tunnel' ? 0 : 1];
        $('legendMin').textContent = fmt(range[0]);
        $('legendMid').textContent = fmt((range[0] + range[1]) / 2);
        $('legendMax').textContent = fmt(range[1]);
    }

    function updateOverlay () {
        const tunnel = lab.mode === 'tunnel';
        const marker = $('probeMarker');
        marker.style.display = tunnel ? '' : 'none';
        if (tunnel) {
            marker.style.left = (canvas.offsetLeft + canvas.clientLeft + (lab.probe[0] + 0.5) / lab.W * canvas.clientWidth) + 'px';
            marker.style.top = (canvas.offsetTop + canvas.clientTop + (1 - (lab.probe[1] + 0.5) / lab.H) * canvas.clientHeight) + 'px';
        }
        const now = performance.now();
        if (!tunnel || now - lastPanelUpdate < 150) return;
        lastPanelUpdate = now;

        const est = estimateShedding();
        const conv = lab.time * lab.U / lab.D;
        const settling = lab.time - lab.tChange < settleTime();
        let st = '—', f = '—', status;
        if (settling) status = `settling… ${Math.max(0, settleTime() - (lab.time - lab.tChange)).toFixed(1)} s left`;
        else if (!est) status = 'collecting periods…';
        else if (est.steady) status = 'steady wake (no shedding)';
        else { st = est.St.toFixed(3); f = est.f.toFixed(3) + ' Hz'; status = `${est.periods} periods measured`; }
        $('statTime').textContent = `${lab.time.toFixed(1)} s  (tU/D = ${conv.toFixed(0)})`;
        $('statRe').textContent = lab.Re;
        $('statF').textContent = f;
        $('statSt').textContent = st;
        $('statRef').textContent = lab.shape === 'circle' && lab.Re >= 50 && lab.Re <= 200 ? roshko(lab.Re).toFixed(3) : 'n/a';
        $('statStatus').textContent = lab.sweep ? `sweep ${lab.sweep.index + 1}/${SWEEP_RE.length} · ` + status : status;
        $('statGrid').textContent = `${lab.W}×${lab.H}, D = ${lab.D}, U = ${lab.U} cells/s` + (caps.float ? ', fp32' : ', fp16');
        drawProbeChart();
    }

    function drawProbeChart () {
        const c = $('probeChart');
        const ctx = c.getContext('2d');
        const w = c.width, h = c.height;
        ctx.clearRect(0, 0, w, h);
        ctx.strokeStyle = 'rgba(255,255,255,0.25)';
        ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
        const span = 20 * lab.D / lab.U;   // last 20 convective times
        const tEnd = lab.time, tStart = tEnd - span;
        const s = lab.samples;
        let vmax = 0.05;
        for (let i = s.length - 1; i >= 0 && s[i].t >= tStart; i--) vmax = Math.max(vmax, Math.abs(s[i].v));
        ctx.strokeStyle = '#5ec962';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        let first = true;
        for (let i = 0; i < s.length; i++) {
            if (s[i].t < tStart) continue;
            const x = (s[i].t - tStart) / span * w;
            const y = h / 2 - s[i].v / vmax * (h / 2 - 4);
            if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.fillStyle = 'rgba(255,255,255,0.7)';
        ctx.font = '11px Arial';
        ctx.fillText(`v/U at probe  (±${vmax.toFixed(2)})`, 4, 12);
    }

    function renderResultsTable () {
        const body = $('resultsBody');
        body.innerHTML = '';
        const rows = [...lab.results].sort((a, b) => a.Re - b.Re || a.scheme.localeCompare(b.scheme));
        for (const r of rows) {
            const ref = roshko(r.Re);
            const err = isNaN(r.St) ? '—' : ((r.St - ref) / ref * 100).toFixed(1) + '%';
            const tr = document.createElement('tr');
            tr.innerHTML = `<td>${r.Re}</td><td>${r.scheme === 'maccormack' ? 'MacC' : 'SL'}</td>` +
                `<td>${isNaN(r.St) ? 'none' : r.St.toFixed(3)}</td><td>${ref.toFixed(3)}</td><td>${err}</td>`;
            body.appendChild(tr);
        }
        drawResultsChart();
    }

    function drawResultsChart () {
        const c = $('resultsChart');
        const ctx = c.getContext('2d');
        const w = c.width, h = c.height, pad = 28;
        ctx.clearRect(0, 0, w, h);
        const reMin = 40, reMax = 220, stMin = 0.08, stMax = 0.24;
        const X = re => pad + (re - reMin) / (reMax - reMin) * (w - pad - 6);
        const Y = st => h - pad + 6 - (st - stMin) / (stMax - stMin) * (h - pad - 6);
        ctx.strokeStyle = 'rgba(255,255,255,0.3)';
        ctx.fillStyle = 'rgba(255,255,255,0.7)';
        ctx.font = '10px Arial';
        ctx.beginPath(); ctx.moveTo(pad, 4); ctx.lineTo(pad, h - pad + 6); ctx.lineTo(w - 4, h - pad + 6); ctx.stroke();
        for (const re of [50, 100, 150, 200]) ctx.fillText(re, X(re) - 8, h - pad + 18);
        for (const st of [0.1, 0.15, 0.2]) ctx.fillText(st.toFixed(2), 2, Y(st) + 3);
        ctx.fillText('Re', w - 18, h - pad + 18);
        ctx.strokeStyle = '#f7f7f7';
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (let re = 50; re <= 200; re += 2) re === 50 ? ctx.moveTo(X(re), Y(roshko(re))) : ctx.lineTo(X(re), Y(roshko(re)));
        ctx.stroke();
        ctx.setLineDash([]);
        const colors = { maccormack: '#fde725', 'semi-lagrangian': '#ef8a62' };
        for (const r of lab.results) {
            if (isNaN(r.St)) continue;
            ctx.fillStyle = colors[r.scheme];
            ctx.beginPath(); ctx.arc(X(r.Re), Y(r.St), 3.5, 0, 2 * Math.PI); ctx.fill();
        }
        ctx.fillStyle = '#f7f7f7'; ctx.fillText('- - Roshko 1954', w - 92, 14);
        ctx.fillStyle = colors.maccormack; ctx.fillText('● MacCormack', w - 92, 26);
        ctx.fillStyle = colors['semi-lagrangian']; ctx.fillText('● semi-Lagrangian', w - 92, 38);
    }

    function downloadCSV () {
        const lines = ['scheme,Re,St_measured,St_roshko,grid_W,grid_H,D_cells,U_cells_per_s,dt,pressure_iters'];
        for (const r of lab.results)
            lines.push([r.scheme, r.Re, isNaN(r.St) ? '' : r.St.toFixed(4), roshko(r.Re).toFixed(4),
                        lab.W, lab.H, lab.D, lab.U, lab.dt.toFixed(5), lab.pressureIters].join(','));
        const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'strouhal_sweep.csv';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(a.href);
    }

    function updateSweepButton () {
        $('sweepButton').textContent = lab.sweep ? 'Stop Re sweep' : 'Run Re sweep (St vs Re)';
    }

    function bindUI () {
        $('modeSelect').addEventListener('change', e => setMode(e.target.value));
        $('viewSelect').addEventListener('change', e => { lab.view = e.target.value; syncControls(); });
        $('arrowsToggle').addEventListener('change', e => { lab.arrows = e.target.checked; });
        $('particlesToggle').addEventListener('change', e => {
            lab.particles = e.target.checked;
            if (lab.particles) resetParticles();
        });
        $('rangeControl').addEventListener('input', e => { lab.rangeExp = +e.target.value; syncControls(); });
        document.querySelectorAll('.shape-tile').forEach(tile => tile.addEventListener('click', () => {
            lab.shape = tile.dataset.shape;
            updateProbe();
            clearPaint();
            rebuildMask();
            resetFlow();
            syncControls();
        }));
        $('sizeControl').addEventListener('input', e => { $('sizeValue').textContent = (+e.target.value).toFixed(1) + '×'; });
        $('sizeControl').addEventListener('change', e => setSize(+e.target.value));
        $('angleControl').addEventListener('input', e => {
            lab.angleDeg = +e.target.value;
            $('angleValue').textContent = lab.angleDeg + '°';
        });
        $('angleControl').addEventListener('change', () => { rebuildMask(); resetFlow(); });
        $('reControl').addEventListener('input', e => { $('reValue').textContent = e.target.value; });
        $('reControl').addEventListener('change', e => setRe(+e.target.value));
        $('schemeSelect').addEventListener('change', e => { lab.scheme = e.target.value; markChange(); });
        $('speedControl').addEventListener('input', e => { lab.stepsPerFrame = +e.target.value; syncControls(); });
        $('resetFlowButton').addEventListener('click', () => { stopSweep(); rebuildMask(); resetFlow(); });
        $('sweepButton').addEventListener('click', () => (lab.sweep ? stopSweep() : startSweep()));
        $('csvButton').addEventListener('click', downloadCSV);

        // Tunnel mode mouse: drag the obstacle to move it; shift-drag paints walls,
        // shift+alt-drag erases. Anywhere else the original stir/splat interaction applies.
        let painting = false, erasing = false, dragging = null;
        const toUv = e => [e.offsetX / canvas.clientWidth, 1 - e.offsetY / canvas.clientHeight];
        const toCells = e => [e.offsetX / canvas.clientWidth * lab.W, (1 - e.offsetY / canvas.clientHeight) * lab.H];
        const overObstacle = e => {
            const [x, y] = toCells(e);
            return Math.hypot(x - lab.cx, y - lab.cy) <= grabRadius();
        };
        canvas.addEventListener('mousedown', e => {
            if (lab.mode !== 'tunnel' || lab.sweep) return;
            if (e.shiftKey) {
                painting = toUv(e); erasing = e.altKey;
                paintMask(...painting, !erasing);
            } else if (overObstacle(e)) {
                const [x, y] = toCells(e);
                dragging = { dx: lab.cx - x, dy: lab.cy - y };
                canvas.style.cursor = 'grabbing';
            } else return;
            e.stopImmediatePropagation();
        }, true);
        canvas.addEventListener('mousemove', e => {
            if (lab.mode !== 'tunnel') { canvas.style.cursor = ''; return; }
            if (painting) {
                const uv = toUv(e);
                paintMask(...uv, !erasing, painting);
                painting = uv;
            } else if (dragging) {
                const [x, y] = toCells(e);
                const m = 0.6 * lab.D;
                lab.cx = Math.min(Math.max(x + dragging.dx, lab.D), lab.W - 2 * lab.D);
                lab.cy = Math.min(Math.max(y + dragging.dy, m), lab.H - m);
                updateProbe();
                rebuildMask();
            } else {
                canvas.style.cursor = !lab.sweep && overObstacle(e) ? 'grab' : (e.shiftKey ? 'crosshair' : '');
                return;
            }
            e.stopImmediatePropagation();
        }, true);
        window.addEventListener('mouseup', () => {
            if (painting) { painting = false; markChange(); }
            if (dragging) { dragging = null; canvas.style.cursor = 'grab'; markChange(); }
        });
    }

    // --------------------------------------------------------------- start

    quadBuffer = gl.getVertexAttrib(0, gl.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING);
    simHooks.render = labRender;
    simHooks.resize = () => (lab.mode === 'tunnel' ? initTunnel() : initPlayground());
    ensureVizBuffers();
    bindUI();
    syncControls();
    renderResultsTable();

    // Deep links for demos/screenshots, e.g. index.html#tunnel&view=vorticity&particles
    const params = new URLSearchParams(location.hash.slice(1));
    if (params.has('tunnel')) setMode('tunnel');
    // Own-property checks only: `in` would also accept inherited names such as "toString".
    const has = (obj, key) => key !== null && Object.prototype.hasOwnProperty.call(obj, key);
    if (params.get('view') === 'dye' || has(VIEWS, params.get('view'))) { lab.view = params.get('view'); syncControls(); }
    if (has(SHAPES, params.get('shape'))) { lab.shape = params.get('shape'); syncControls(); if (lab.mode === 'tunnel') { updateProbe(); rebuildMask(); resetFlow(); } }
    if (params.has('re')) {
        const re = Number(params.get('re'));
        if (Number.isFinite(re)) setRe(Math.min(400, Math.max(40, Math.round(re))));   // same range as the slider
    }
    if (params.has('particles')) { lab.particles = true; $('particlesToggle').checked = true; resetParticles(); }
    if (params.has('arrows')) { lab.arrows = true; $('arrowsToggle').checked = true; }

    return { lab, setMode, startSweep, stopSweep, estimateShedding, roshko };
})();
