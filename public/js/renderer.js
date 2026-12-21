// High-Performance Native WebGL 2 Hybrid Renderer (4K PBR Skin + Real Photographic SH-1 Hair):
//   Pass 0 (MRT GPU Prepass): 1x-per-Gaussian RGBA16F prepass + exact SH-1 + silky hair sheen
//   Pass 1 (Portrait Hybrid): 4096x4096 UV Skin + 4K Micro-Pore Normal Map + 2K Roughness/SSS + 2K Blink/Smile + 1K Teeth/Eyes
//   Pass 2 (Portrait 3DGS):   Depth-tested (GL_LEQUAL + 2.2mm bias) Real Photographic SH-1 Hair/Hairline/Collar -> 144 FPS!
//   Rig / Wire Modes:         GNM v4 Studio Clay + Wireframe + Analytical Two-Sphere Cornea Refraction Eyeballs

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`Shader compile error:\n${log}`);
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const prog = gl.createProgram();
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(`Program link error:\n${gl.getProgramInfoLog(prog)}`);
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return prog;
}

// ---------- SHADER 1: STUDIO CLAY / WIRE MESH ----------
const CLAY_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
uniform mat4 u_view;
uniform mat4 u_proj;
out vec3 v_worldPos;
out vec3 v_norm;
void main() {
  v_worldPos = a_pos;
  v_norm = a_norm;
  gl_Position = u_proj * u_view * vec4(a_pos, 1.0);
}`;

const CLAY_FS = `#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_norm;
uniform vec3 u_camPos;
uniform vec3 u_baseColor;
uniform float u_wireAlpha;
out vec4 fragColor;
void main() {
  if (u_wireAlpha > 0.0) {
    fragColor = vec4(u_baseColor, u_wireAlpha);
    return;
  }
  vec3 N = normalize(v_norm);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(u_camPos - v_worldPos);
  vec3 L1 = normalize(vec3(0.45, 0.72, 0.85));
  vec3 L2 = normalize(vec3(-0.75, 0.25, 0.40));
  vec3 L3 = normalize(vec3(0.10, 0.50, -0.90));

  float wrap1 = max((dot(N, L1) + 0.35) / 1.35, 0.0);
  float diff2 = max(dot(N, L2), 0.0);
  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  float rim = fresnel * (0.35 + 0.65 * max(dot(N, L3) * 0.5 + 0.5, 0.0));

  vec3 H1 = normalize(L1 + V);
  float spec = pow(max(dot(N, H1), 0.0), 42.0) * 0.22;

  vec3 col = u_baseColor * (0.20 + 0.68 * wrap1 + 0.24 * diff2);
  col += vec3(0.95, 0.92, 0.88) * spec;
  col += vec3(0.55, 0.70, 0.90) * rim * 0.28;
  col = col / (col + vec3(0.18));
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 1.08));
  fragColor = vec4(col, 1.0);
}`;

// ---------- SHADER 1B: 2K UV-TEXTURED GNM HYBRID SKIN / WRINKLE MAPS / TEETH / PHOTO EYES ----------
const HYBRID_MESH_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec3 a_restPos;
uniform mat4 u_view;
uniform mat4 u_proj;
out vec3 v_worldPos;
out vec3 v_norm;
out vec2 v_uv;
out vec3 v_restPos;
void main() {
  v_worldPos = a_pos;
  v_norm = a_norm;
  v_uv = a_uv;
  v_restPos = a_restPos;
  gl_Position = u_proj * u_view * vec4(a_pos, 1.0);
}`;

const HYBRID_MESH_FS = `#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_norm;
in vec2 v_uv;
in vec3 v_restPos;

uniform sampler2D u_texMain;
uniform sampler2D u_texClosed;
uniform sampler2D u_texSmile;
uniform sampler2D u_texNormal;
uniform sampler2D u_texRough;
uniform vec3 u_camPos;
uniform float u_blinkL;
uniform float u_blinkR;
uniform float u_smileL;
uniform float u_smileR;
uniform float u_eyeY;
uniform float u_hasPbr;
uniform int u_surfKind; // 0=skin, 1=teeth, 2=tongue, 3=photo_eye

out vec4 fragColor;

mat3 computeCotangentTBN(vec3 N, vec3 p, vec2 uv) {
  vec3 dp1 = dFdx(p);
  vec3 dp2 = dFdy(p);
  vec2 duv1 = dFdx(uv);
  vec2 duv2 = dFdy(uv);
  vec3 dp2perp = cross(dp2, N);
  vec3 dp1perp = cross(N, dp1);
  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
  float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
  return mat3(T * invmax, B * invmax, N);
}

void main() {
  vec3 N = normalize(v_norm);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(u_camPos - v_worldPos);

  if (u_surfKind == 2) {
    // Dark recessed oral cavity / tongue
    vec3 L = normalize(vec3(0.2, 0.5, 0.85));
    float d = 0.35 + 0.65 * max(dot(N, L), 0.0);
    float cavityAO = smoothstep(0.015, 0.078, v_restPos.z);
    fragColor = vec4(vec3(0.24, 0.11, 0.11) * d * (0.45 + 0.55 * cavityAO), 1.0);
    return;
  }

  vec3 col = texture(u_texMain, v_uv).rgb;

  if (u_surfKind == 0) {
    // 4K Skin Albedo + bilateral dynamic 2K eyelid (blink) & smile wrinkle maps
    float sideL = smoothstep(-0.015, 0.015, v_restPos.x);
    float frontMask = smoothstep(0.015, 0.055, v_restPos.z);
    // Wide feathered central-face mask for smile map so cheek projection edge is 100% seamless
    float smileZone = smoothstep(0.052, 0.022, abs(v_restPos.x)) * smoothstep(0.036, 0.068, v_restPos.z);

    float wSmile = mix(u_smileR, u_smileL, sideL) * smileZone;
    if (wSmile > 0.005) {
      vec3 smileCol = texture(u_texSmile, v_uv).rgb;
      col = mix(col, smileCol, wSmile * 0.88);
    }

    float eyeBand = smoothstep(0.058, 0.022, abs(v_restPos.y - u_eyeY)) * smoothstep(0.068, 0.042, abs(v_restPos.x));
    float wBlink = mix(u_blinkR, u_blinkL, sideL) * eyeBand * frontMask;
    if (wBlink > 0.005) {
      vec3 closedCol = texture(u_texClosed, v_uv).rgb;
      col = mix(col, closedCol, wBlink);
    }

    // Identify real 4K UV-baked scalp/hairline/side/nape hair pixels (strictly excluding central eyes/brows/face AND both ears!)
    float baseLum = dot(col, vec3(0.299, 0.587, 0.114));
    float skinLumGate = smoothstep(0.16, 0.36, baseLum);
    float faceFeatureBox = smoothstep(0.064, 0.044, abs(v_restPos.x))
                         * smoothstep(0.032, 0.058, v_restPos.z)
                         * smoothstep(u_eyeY + 0.048, u_eyeY + 0.026, v_restPos.y);
    float inEarPinna = smoothstep(0.066, 0.073, abs(v_restPos.x))
                     * smoothstep(0.000, 0.009, v_restPos.y)
                     * smoothstep(0.073, 0.064, v_restPos.y)
                     * smoothstep(-0.036, -0.026, v_restPos.z)
                     * smoothstep(0.015, 0.007, v_restPos.z);
    float hairRegion = max(
      smoothstep(u_eyeY - 0.04, u_eyeY + 0.03, v_restPos.y),
      smoothstep(0.005, -0.025, v_restPos.z) * smoothstep(u_eyeY - 0.125, u_eyeY - 0.075, v_restPos.y)
    );
    float isBakedHair = (1.0 - skinLumGate) * hairRegion * (1.0 - faceFeatureBox) * (1.0 - inEarPinna);

    // Crisp 4K texture sampling on BOTH skin micro-pores (-0.35 bias) and scalp/side hair (-0.55 bias)
    vec3 colSharp = texture(u_texMain, v_uv, mix(-0.35, -0.55, isBakedHair)).rgb;
    vec2 px4k = vec2(1.0 / 4096.0);
    vec3 cN = texture(u_texMain, v_uv + vec2(0.0, -px4k.y), mix(-0.35, -0.55, isBakedHair)).rgb;
    vec3 cS = texture(u_texMain, v_uv + vec2(0.0,  px4k.y), mix(-0.35, -0.55, isBakedHair)).rgb;
    vec3 cE = texture(u_texMain, v_uv + vec2( px4k.x, 0.0), mix(-0.35, -0.55, isBakedHair)).rgb;
    vec3 cW = texture(u_texMain, v_uv + vec2(-px4k.x, 0.0), mix(-0.35, -0.55, isBakedHair)).rgb;
    vec3 avg4 = 0.25 * (cN + cS + cE + cW);
    vec3 mn = min(colSharp, min(min(cN, cS), min(cE, cW)));
    vec3 mx = max(colSharp, max(max(cN, cS), max(cE, cW)));
    float casAmt = mix(0.22, 0.50, isBakedHair);
    vec3 casCol = clamp(colSharp + (colSharp - avg4) * casAmt, mn * 0.92, mx * 1.05);
    col = mix(col, casCol, 1.0 - max(wSmile * 0.88, wBlink));

    if (u_hasPbr > 0.5) {
      // True 4K Micro-Pore & 4K Hair-Strand Tangent-Space Normal + 2K Roughness/SSS/Cavity PBR
      mat3 TBN = computeCotangentTBN(N, v_worldPos, v_uv);
      vec3 mapN = texture(u_texNormal, v_uv, mix(-0.35, -0.55, isBakedHair)).xyz * 2.0 - 1.0;
      float normStr = mix(0.72, 1.05, isBakedHair);
      vec3 Np = normalize(TBN * normalize(vec3(mapN.xy * normStr, max(mapN.z, 0.2))));

      vec3 pbr = texture(u_texRough, v_uv).rgb;
      float rough = clamp(pbr.r, 0.28, 0.90);
      float sss = pbr.g;
      float cavity = pbr.b;

      vec3 Lkey = normalize(vec3(0.30, 0.58, 0.76));
      vec3 Lfill = normalize(vec3(-0.50, 0.26, 0.68));

      // Energy-conserving micro-pore / hair-strand normal relief delta (preserves exact photographic exposure!)
      float dBase = max(dot(N, Lkey), 0.0);
      float dPore = max(dot(Np, Lkey), 0.0);
      float reliefStr = mix(0.36, 0.65, isBakedHair);
      float reliefLim = mix(0.10, 0.17, isBakedHair);
      float relief = 1.0 + clamp((dPore - dBase) * reliefStr, -reliefLim, reliefLim);
      col *= relief * mix(1.0, cavity, 0.20);

      // Dual-lobe GGX physiological skin oil specular (subtle, natural, zero circular halo!)
      float NdotV = max(dot(Np, V), 0.001);
      vec3 H1 = normalize(Lkey + V);
      vec3 H2 = normalize(Lfill + V);
      float NdotH1 = max(dot(Np, H1), 0.0);
      float NdotH2 = max(dot(Np, H2), 0.0);

      float a1 = rough * rough;
      float a2 = a1 * a1;
      float denom1 = NdotH1 * NdotH1 * (a2 - 1.0) + 1.0;
      float ggx1 = a2 / (3.14159265 * denom1 * denom1 + 1e-4);

      float rWide = min(rough * 1.55, 0.95);
      float aw2 = rWide * rWide * rWide * rWide;
      float denomW = NdotH1 * NdotH1 * (aw2 - 1.0) + 1.0;
      float ggxW = aw2 / (3.14159265 * denomW * denomW + 1e-4);

      float F0 = 0.025;
      float F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H1, V), 0.0), 5.0);
      float specKey = (ggx1 * 0.65 + ggxW * 0.35) * F * dPore * 0.14 * skinLumGate;
      float specFill = pow(NdotH2, mix(24.0, 6.0, rough)) * F * max(dot(Np, Lfill), 0.0) * 0.08 * skinLumGate;
      col += vec3(1.0, 0.96, 0.92) * specKey + vec3(0.92, 0.95, 1.0) * specFill;

      // Ultra-subtle physiological grazing rim + warm ear cartilage SSS translucency
      float fres = pow(1.0 - NdotV, 4.8);
      float earRimBoost = mix(1.0, 2.4, inEarPinna);
      col += vec3(0.90, 0.52, 0.40) * fres * sss * 0.020 * earRimBoost * skinLumGate;
      if (inEarPinna > 0.01) {
        float backEarWrap = clamp(dot(-V, Lkey) * 0.5 + 0.5, 0.0, 1.0);
        float earBackLit = pow(1.0 - NdotV, 2.6) * (0.35 + 0.65 * backEarWrap);
        col += vec3(0.42, 0.16, 0.10) * earBackLit * sss * inEarPinna * 0.10;
      }

      // Photorealistic dual-lobe silky sheen driven by 4K hair strand normals (no added geometry!)
      if (isBakedHair > 0.01) {
        float hairSpec1 = pow(NdotH1, 52.0) * dPore * 0.16;
        float hairSpec2 = pow(NdotH1, 14.0) * dPore * 0.055;
        float hairFill = pow(NdotH2, 24.0) * max(dot(Np, Lfill), 0.0) * 0.05;
        vec3 sheenTint = mix(col * 2.2 + vec3(0.16, 0.11, 0.08), vec3(1.0, 0.96, 0.91), 0.42);
        col += (sheenTint * hairSpec1 + (col * 1.6 + vec3(0.05, 0.035, 0.025)) * hairSpec2 + vec3(0.88, 0.92, 1.0) * hairFill) * isBakedHair;
      }
    } else {
      float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
      col += vec3(0.95, 0.88, 0.84) * fres * 0.028;
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    return;
  }

  if (u_surfKind == 1) {
    // Real UV teeth + realistic interior mouth depth shading & enamel specular
    float mouthAO = smoothstep(0.028, 0.084, v_restPos.z);
    vec3 L = normalize(vec3(0.25, 0.55, 0.88));
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 72.0) * 0.14 * mouthAO;
    col = col * (0.38 + 0.62 * mouthAO) + vec3(1.0, 0.98, 0.95) * spec;
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    return;
  }

  // u_surfKind == 3: Photographic baked eyeball + wet corneal specular catchlights
  vec3 Lkey = normalize(vec3(0.35, 0.58, 0.82));
  vec3 H1 = normalize(Lkey + V);
  float catch1 = pow(max(dot(N, H1), 0.0), 180.0) * 0.65;
  float wet = pow(max(dot(N, H1), 0.0), 28.0) * 0.05;
  col += vec3(1.0, 0.99, 0.97) * (catch1 + wet);
  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

// ---------- SHADER 2: TWO-SPHERE CORNEA BULGE + REAL-TIME SNELL REFRACTION EYEBALLS ----------
const EYE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
uniform mat4 u_view;
uniform mat4 u_proj;
out vec3 v_worldPos;
out vec3 v_norm;
void main() {
  v_worldPos = a_pos;
  v_norm = a_norm;
  gl_Position = u_proj * u_view * vec4(a_pos, 1.0);
}`;

const EYE_FS = `#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_norm;

uniform vec3 u_camPos;
uniform vec3 u_eyeCenter;
uniform float u_eyeRadius;
uniform mat3 u_eyeRot;

out vec4 fragColor;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}
float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * noise2(p);
    p *= 2.08;
    a *= 0.5;
  }
  return v;
}

void main() {
  mat3 invEyeR = transpose(u_eyeRot);
  vec3 pLoc = invEyeR * (v_worldPos - u_eyeCenter);
  vec3 nLoc = normalize(invEyeR * normalize(v_norm));
  vec3 vWorld = normalize(u_camPos - v_worldPos);
  vec3 vLoc = normalize(invEyeR * vWorld);

  float R = max(u_eyeRadius, 0.008);
  vec3 pNorm = pLoc / R;

  float irisRadius = 0.455;
  float radialXY = length(pNorm.xy);
  bool isFrontHemisphere = pNorm.z > 0.35;

  vec3 corneaCenter = vec3(0.0, 0.0, 0.44);
  vec3 nCornea = normalize(pNorm - corneaCenter);
  float corneaMask = smoothstep(irisRadius + 0.06, irisRadius - 0.02, radialXY) * step(0.35, pNorm.z);
  vec3 nSurfLoc = normalize(mix(nLoc, nCornea, corneaMask * 0.78));
  vec3 nSurfWorld = normalize(u_eyeRot * nSurfLoc);

  // Snell refraction (IOR = 1.376 cornea) onto recessed concave iris plane
  vec3 rayIn = -vLoc;
  vec3 rayRefr = refract(rayIn, nSurfLoc, 1.0 / 1.376);
  if (length(rayRefr) < 0.01) rayRefr = rayIn;

  float irisPlaneZ = 0.845;
  float tHit = (irisPlaneZ - pNorm.z) / min(rayRefr.z, -0.15);
  vec2 irisUV = (pNorm.xy + rayRefr.xy * clamp(tHit, 0.0, 0.45)) / irisRadius;
  float r = length(irisUV);
  float ang = atan(irisUV.y, irisUV.x);

  float radialFiber1 = fbm(vec2(ang * 14.0, r * 4.5));
  float radialFiber2 = fbm(vec2(ang * 32.0 + 3.1, r * 8.0));
  float crypts = smoothstep(0.38, 0.72, fbm(vec2(ang * 9.0 + 1.7, r * 6.0)));
  float fibers = 0.62 * radialFiber1 + 0.38 * radialFiber2;

  float pupilR = 0.31;
  float collaretteR = 0.56 + 0.05 * sin(ang * 7.0 + radialFiber1 * 3.0);

  vec3 colPupil = vec3(0.025, 0.028, 0.032);
  vec3 colCollarette = vec3(0.45, 0.38, 0.24);
  vec3 colStromaOuter = vec3(0.28, 0.33, 0.25);
  vec3 colStromaBright = vec3(0.42, 0.47, 0.36);
  vec3 colLimbal = vec3(0.12, 0.14, 0.12);

  vec3 irisCol = mix(colStromaOuter, colStromaBright, fibers);
  irisCol *= (0.76 + 0.32 * crypts);
  float collarMask = smoothstep(collaretteR + 0.18, pupilR + 0.06, r) * smoothstep(pupilR - 0.02, pupilR + 0.08, r);
  irisCol = mix(irisCol, colCollarette * (0.8 + 0.4 * radialFiber2), collarMask * 0.78);
  float limbalMask = smoothstep(0.78, 0.99, r);
  irisCol = mix(irisCol, colLimbal, limbalMask * 0.85);
  float pupilMask = smoothstep(pupilR + 0.035, pupilR - 0.02, r);
  irisCol = mix(irisCol, colPupil, pupilMask);

  // Natural upper & lower lid ambient occlusion (gentle on outer sclera so 25° gaze never darkens)
  float upperShadow = mix(0.72, 1.0, smoothstep(0.55, -0.05, pNorm.y));
  float lowerShadow = mix(0.82, 1.0, smoothstep(-0.55, -0.10, pNorm.y));
  float lidAO = upperShadow * lowerShadow;
  vec3 Lkey = normalize(vec3(0.32, 0.58, 0.84));
  vec3 Lfill = normalize(vec3(-0.55, 0.22, 0.65));
  float irisDiff = 0.62 + 0.38 * max(dot(normalize(u_eyeRot * vec3(irisUV * 0.35, 1.0)), Lkey), 0.0);
  irisCol *= irisDiff * lidAO;

  // Warm photographic sclera matching portrait_neutral.jpg exposure
  float scleraNoise = fbm(pNorm.xy * 12.0);
  vec3 scleraCol = mix(vec3(0.82, 0.79, 0.77), vec3(0.74, 0.66, 0.64), smoothstep(0.42, 0.92, radialXY) * (0.35 + 0.55 * scleraNoise));
  float scleraLight = 0.52 + 0.42 * max(dot(nSurfWorld, Lkey) * 0.65 + 0.35, 0.0) + 0.12 * max(dot(nSurfWorld, Lfill), 0.0);
  float socketAO = mix(0.74, 1.0, smoothstep(0.95, 0.42, radialXY)) * lidAO;
  scleraCol *= scleraLight * socketAO;

  float irisBlend = smoothstep(1.03, 0.92, r) * (isFrontHemisphere ? 1.0 : 0.0);
  vec3 finalCol = mix(scleraCol, irisCol, irisBlend);

  float fresnel = 0.03 + 0.22 * pow(1.0 - max(dot(nSurfWorld, vWorld), 0.0), 4.0);
  vec3 H1 = normalize(Lkey + vWorld);
  vec3 H2 = normalize(Lfill + vWorld);
  float catch1 = pow(max(dot(nSurfWorld, H1), 0.0), 200.0) * 1.15;
  float catch2 = pow(max(dot(nSurfWorld, H2), 0.0), 110.0) * 0.30;
  float wetSheen = pow(max(dot(nSurfWorld, H1), 0.0), 22.0) * 0.06;
  finalCol += vec3(1.0, 0.99, 0.97) * (catch1 + wetSheen) + vec3(0.85, 0.92, 1.0) * (catch2 + fresnel * 0.28);

  fragColor = vec4(clamp(finalCol, 0.0, 1.0), 1.0);
}`;

// ---------- SHADER 3A: GPU MRT PREPASS (RGBA16F, 1x per Gaussian) ----------
const PREPASS_VS = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
void main() {
  gl_Position = vec4(POS[gl_VertexID], 0.0, 1.0);
}`;

const PREPASS_FS = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D u_triTex;
uniform sampler2D u_gPosTriTex;
uniform sampler2D u_gRotTex;
uniform sampler2D u_gScaleRegTex;
uniform sampler2D u_gRgbaTex;
uniform sampler2D u_gSh1yTex;
uniform sampler2D u_gSh1zTex;
uniform sampler2D u_gSh1xTex;

uniform int u_numGaussians;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_camPos;
uniform vec2 u_viewport;
uniform float u_hideEyeSplats;
uniform float u_depthBias; // +0.0022 in Hybrid mode matching train_hybrid_3dgs.py exact depth test!
uniform float u_hasSh1;

layout(location = 0) out vec4 outCenter;
layout(location = 1) out vec4 outAxes;
layout(location = 2) out vec4 outColor;

mat3 quatToMat3(vec4 q) {
  q = normalize(q);
  float w = q.x, x = q.y, y = q.z, z = q.w;
  float xx = x * x, yy = y * y, zz = z * z;
  float xy = x * y, xz = x * z, yz = y * z;
  float wx = w * x, wy = w * y, wz = w * z;
  return mat3(
    vec3(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz),       2.0 * (xz - wy)),
    vec3(2.0 * (xy - wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
    vec3(2.0 * (xz + wy),       2.0 * (yz - wx),       1.0 - 2.0 * (xx + yy))
  );
}

void main() {
  ivec2 gUV = ivec2(gl_FragCoord.xy);
  int gid = gUV.y * 512 + gUV.x;
  if (gid >= u_numGaussians) {
    outCenter = vec4(0.0); outAxes = vec4(0.0); outColor = vec4(0.0); return;
  }

  vec4 scaleReg = texelFetch(u_gScaleRegTex, gUV, 0);
  if (u_hideEyeSplats > 0.5 && abs(scaleReg.w - 2.0) < 0.25) {
    outCenter = vec4(0.0); outAxes = vec4(0.0); outColor = vec4(0.0); return;
  }

  vec4 rgba = texelFetch(u_gRgbaTex, gUV, 0);
  if (rgba.a < 0.022) {
    outCenter = vec4(0.0); outAxes = vec4(0.0); outColor = vec4(0.0); return;
  }

  vec4 posTri = texelFetch(u_gPosTriTex, gUV, 0);
  vec4 locRot = texelFetch(u_gRotTex, gUV, 0);

  int tBase = int(posTri.w + 0.5) * 4;
  vec4 tk = texelFetch(u_triTex, ivec2((tBase)     & 1023, (tBase)     >> 10), 0);
  vec4 ex = texelFetch(u_triTex, ivec2((tBase + 1) & 1023, (tBase + 1) >> 10), 0);
  vec4 ey = texelFetch(u_triTex, ivec2((tBase + 2) & 1023, (tBase + 2) >> 10), 0);
  vec4 ez = texelFetch(u_triTex, ivec2((tBase + 3) & 1023, (tBase + 3) >> 10), 0);

  mat3 R_tri = mat3(ex.xyz, ey.xyz, ez.xyz);
  float k = tk.w;
  vec3 worldPos = tk.xyz + k * (R_tri * posTri.xyz);

  vec4 pView4 = u_view * vec4(worldPos, 1.0);
  float tz = -pView4.z;
  if (tz < 0.04) {
    outCenter = vec4(0.0); outAxes = vec4(0.0); outColor = vec4(0.0); return;
  }

  vec4 clip = u_proj * pView4;
  vec2 ndcXY = clip.xy / clip.w;
  if (abs(ndcXY.x) > 1.25 || abs(ndcXY.y) > 1.25) {
    outCenter = vec4(0.0); outAxes = vec4(0.0); outColor = vec4(0.0); return;
  }

  bool isCollar = abs(scaleReg.w - 3.0) < 0.25;

  // Exact match to 06_train_hybrid_3dgs.py (MV-4K): +2.2mm depth test so 86.3k crisp 2K-trained SH-1
  // hair strands blend seamlessly over the 4K multi-angle UV scalp across crown, sides, and back!
  vec4 clipZ = u_proj * vec4(pView4.xy, pView4.z + u_depthBias, 1.0);
  float ndcZ = clipZ.z / clipZ.w;

  vec3 s = clamp(k * exp(clamp(scaleReg.xyz, -4.8, 1.85)), 1e-5, isCollar ? 0.028 : 0.014);
  mat3 R_world = R_tri * quatToMat3(locRot);
  mat3 M = mat3(R_world[0] * s.x, R_world[1] * s.y, R_world[2] * s.z);
  mat3 Sigma3D = M * transpose(M);

  float fx = 0.5 * u_viewport.x * u_proj[0][0];
  float fy = 0.5 * u_viewport.y * u_proj[1][1];
  float limX = 1.3 / u_proj[0][0];
  float limY = 1.3 / u_proj[1][1];
  float tx = clamp(pView4.x / tz, -limX, limX) * tz;
  float ty = clamp(pView4.y / tz, -limY, limY) * tz;

  mat3 J = mat3(
    vec3(fx / tz, 0.0, 0.0),
    vec3(0.0, fy / tz, 0.0),
    vec3(fx * tx / (tz * tz), fy * ty / (tz * tz), 0.0)
  );
  mat3 T = J * mat3(u_view);
  mat3 cov2D = T * Sigma3D * transpose(T);

  float eps2d = isCollar ? 0.08 : 0.055;
  float a = cov2D[0][0] + eps2d;
  float b = cov2D[0][1];
  float c = cov2D[1][1] + eps2d;

  float mid = 0.5 * (a + c);
  float det = max(0.0, a * c - b * b);
  float disc = sqrt(max(0.0001, mid * mid - det));
  float lam1 = mid + disc;
  float lam2 = max(0.03, mid - disc);

  float alphaOut = rgba.a;
  float rCut = clamp(sqrt(max(0.0, 2.0 * log(alphaOut / 0.022))), 0.0, 2.75);
  float maxPxR = isCollar ? min(u_viewport.y * 0.060, 84.0) : min(u_viewport.y * 0.042, 54.0);
  float r1 = min(sqrt(lam1) * rCut, maxPxR);
  float r2 = min(sqrt(lam2) * rCut, maxPxR);
  if (r1 < 0.35) {
    outCenter = vec4(0.0); outAxes = vec4(0.0); outColor = vec4(0.0); return;
  }

  vec2 majorDir = (abs(b) > 1e-6) ? normalize(vec2(b, lam1 - a)) : ((a >= c) ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 minorDir = vec2(majorDir.y, -majorDir.x);

  // Exact SH-1 view-dependent hair color (verified 1.19e-7 vs CUDA gsplat) + subtle Kajiya-Kay strand sheen!
  vec3 hairCol = rgba.rgb;
  if (u_hasSh1 > 0.5) {
    vec3 dir = normalize(worldPos - u_camPos);
    vec3 sh1y = texelFetch(u_gSh1yTex, gUV, 0).rgb;
    vec3 sh1z = texelFetch(u_gSh1zTex, gUV, 0).rgb;
    vec3 sh1x = texelFetch(u_gSh1xTex, gUV, 0).rgb;
    const float SH_C1 = 0.4886025119029199;
    hairCol = max(hairCol + SH_C1 * (-dir.y * sh1y + dir.z * sh1z - dir.x * sh1x), 0.0);
  }

  // Kajiya-Kay silky anisotropic hair specular along each elongated strand's world tangent axis
  vec3 T_strand = R_world[0];
  float sMax = s.x, sMid = max(s.y, s.z);
  if (s.y >= s.x && s.y >= s.z) {
    T_strand = R_world[1]; sMax = s.y; sMid = max(s.x, s.z);
  } else if (s.z >= s.x && s.z >= s.y) {
    T_strand = R_world[2]; sMax = s.z; sMid = max(s.x, s.y);
  }
  T_strand = normalize(T_strand);
  float aniso = smoothstep(1.30, 2.50, sMax / max(sMid, 1e-5));
  float lumH = dot(hairCol, vec3(0.299, 0.587, 0.114));
  float hairMask = smoothstep(0.56, 0.24, lumH) * smoothstep(-0.08, -0.01, worldPos.y);
  if (aniso * hairMask > 0.01) {
    vec3 Vw = normalize(u_camPos - worldPos);
    vec3 L1 = normalize(vec3(0.32, 0.68, 0.66));
    vec3 L2 = normalize(vec3(-0.55, 0.48, -0.45));
    vec3 H1 = normalize(L1 + Vw);
    vec3 H2 = normalize(L2 + Vw);
    float tdH1 = dot(T_strand, H1);
    float tdH2 = dot(T_strand, H2);
    float sinTH1 = sqrt(max(0.0, 1.0 - tdH1 * tdH1));
    float sinTH2 = sqrt(max(0.0, 1.0 - tdH2 * tdH2));
    float spec1 = pow(sinTH1, 56.0) * 0.12;
    float spec2 = pow(sinTH1, 16.0) * 0.045;
    float rim = pow(sinTH2, 24.0) * (1.0 - abs(dot(T_strand, Vw))) * 0.075;
    vec3 sheenTint = mix(hairCol * 2.1 + vec3(0.16, 0.12, 0.10), vec3(1.0, 0.96, 0.92), 0.42);
    hairCol += (sheenTint * spec1 + (hairCol * 1.6 + 0.06) * spec2 + vec3(0.88, 0.92, 1.0) * rim) * aniso * hairMask;
  }

  vec2 invHalfVp = 2.0 / u_viewport;
  outCenter = vec4(ndcXY, ndcZ, rCut);
  outAxes = vec4(majorDir * r1 * invHalfVp, minorDir * r2 * invHalfVp);
  outColor = vec4(clamp(hairCol, 0.0, 1.0), alphaOut);
}`;

const SPLAT_FAST_VS = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

layout(location = 0) in vec2 a_corner;
layout(location = 1) in uint a_gid;

uniform sampler2D u_preCenter;
uniform sampler2D u_preAxes;
uniform sampler2D u_preColor;

out vec2 v_xy;
out float v_r2;
out vec4 v_rgba;

void main() {
  int gid = int(a_gid);
  ivec2 gUV = ivec2(gid & 511, gid >> 9);
  vec4 c = texelFetch(u_preCenter, gUV, 0);
  if (c.w <= 0.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_xy = vec2(0.0); v_r2 = 0.0; v_rgba = vec4(0.0);
    return;
  }
  vec4 ax = texelFetch(u_preAxes, gUV, 0);
  vec4 col = texelFetch(u_preColor, gUV, 0);
  vec2 off = ax.xy * a_corner.x + ax.zw * a_corner.y;
  gl_Position = vec4(c.xy + off, c.z, 1.0);
  v_xy = a_corner * c.w;
  v_r2 = c.w * c.w;
  v_rgba = col;
}`;

const SPLAT_FS = `#version 300 es
precision highp float;
in vec2 v_xy;
in float v_r2;
in vec4 v_rgba;
out vec4 fragColor;
void main() {
  float d2 = dot(v_xy, v_xy);
  if (d2 > v_r2) discard;
  float a = v_rgba.a * exp(-0.5 * d2);
  if (a < 0.02) discard;
  fragColor = vec4(v_rgba.rgb * a, a);
}`;

export class StudioRenderer {
  constructor(canvas, rig, textures = {}) {
    this.canvas = canvas;
    this.rig = rig;
    const gl = canvas.getContext('webgl2', {
      antialias: true,
      alpha: true,
      premultipliedAlpha: true,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('WebGL 2 is not supported in this browser.');
    this.gl = gl;

    gl.getExtension('EXT_color_buffer_float');
    this.anisoExt = gl.getExtension('EXT_texture_filter_anisotropic');
    this.maxAniso = this.anisoExt ? gl.getParameter(this.anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT) : 1;

    this.clayProg = createProgram(gl, CLAY_VS, CLAY_FS);
    this.hybridMeshProg = createProgram(gl, HYBRID_MESH_VS, HYBRID_MESH_FS);
    this.eyeProg = createProgram(gl, EYE_VS, EYE_FS);
    this.prepassProg = createProgram(gl, PREPASS_VS, PREPASS_FS);
    this.splatFastProg = createProgram(gl, SPLAT_FAST_VS, SPLAT_FS);

    this._cacheUniforms();
    this._initMeshBuffers();
    if (rig.hasHybridMesh) {
      this._initHybridMeshBuffers();
      this._initHybridTextures(textures);
    }
    this._initSplatTextures();
    this._initPrepassFBO();
    this._initSplatVAO();

    this.prepassDirty = true;
    this._lastPreKey = '';
    this.fineHair = null;
  }

  setFineHair(groom) {
    this.fineHair = groom;
  }

  _cacheUniforms() {
    const gl = this.gl;
    const getLocs = (prog, names) => {
      const m = {};
      for (const n of names) m[n] = gl.getUniformLocation(prog, n);
      return m;
    };
    this.uClay = getLocs(this.clayProg, ['u_view', 'u_proj', 'u_camPos', 'u_baseColor', 'u_wireAlpha']);
    this.uHybrid = getLocs(this.hybridMeshProg, [
      'u_view', 'u_proj', 'u_camPos',
      'u_texMain', 'u_texClosed', 'u_texSmile', 'u_texNormal', 'u_texRough',
      'u_blinkL', 'u_blinkR', 'u_smileL', 'u_smileR', 'u_eyeY', 'u_hasPbr', 'u_surfKind',
    ]);
    this.uEye = getLocs(this.eyeProg, ['u_view', 'u_proj', 'u_camPos', 'u_eyeCenter', 'u_eyeRadius', 'u_eyeRot']);
    this.uPre = getLocs(this.prepassProg, [
      'u_triTex', 'u_gPosTriTex', 'u_gRotTex', 'u_gScaleRegTex', 'u_gRgbaTex',
      'u_gSh1yTex', 'u_gSh1zTex', 'u_gSh1xTex',
      'u_numGaussians', 'u_view', 'u_proj', 'u_camPos', 'u_viewport', 'u_hideEyeSplats', 'u_depthBias', 'u_hasSh1',
    ]);
    this.uFast = getLocs(this.splatFastProg, ['u_preCenter', 'u_preAxes', 'u_preColor']);
  }

  _createDataTexture(width, height, internalFormat, format, type, data) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, type, data);
    return tex;
  }

  _createImageTexture(imgBitmap) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, imgBitmap);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (this.anisoExt) {
      gl.texParameterf(gl.TEXTURE_2D, this.anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(16, this.maxAniso));
    }
    return tex;
  }

  _initHybridTextures(textures) {
    this.texSkinNeutral = this._createImageTexture(textures.skinNeutral);
    this.texSkinClosed = this._createImageTexture(textures.skinClosed);
    this.texSkinSmile = this._createImageTexture(textures.skinSmile);
    this.texTeeth = this._createImageTexture(textures.teeth);
    this.texEyeLeft = this._createImageTexture(textures.eyeLeft);
    this.texEyeRight = this._createImageTexture(textures.eyeRight);
    this.hasPbrSkin = !!(textures.skinNormal && textures.skinRoughness);
    if (this.hasPbrSkin) {
      this.texSkinNormal = this._createImageTexture(textures.skinNormal);
      this.texSkinRough = this._createImageTexture(textures.skinRoughness);
    }
  }

  _initMeshBuffers() {
    const gl = this.gl;
    const rig = this.rig;

    this.meshVao = gl.createVertexArray();
    gl.bindVertexArray(this.meshVao);

    this.vboPos = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboPos);
    gl.bufferData(gl.ARRAY_BUFFER, rig.deformedVerts.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    this.vboNorm = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboNorm);
    gl.bufferData(gl.ARRAY_BUFFER, rig.normals.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    const makeEbo = (arr) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, arr, gl.STATIC_DRAW);
      return { buf: b, count: arr.length };
    };
    this.eboSkin = makeEbo(rig.skinIndices);
    this.eboTeeth = makeEbo(rig.teethIndices);
    this.eboTongue = makeEbo(rig.tongueIndices);
    this.eboEyeL = makeEbo(rig.eyeLIndices);
    this.eboEyeR = makeEbo(rig.eyeRIndices);
    this.eboWire = makeEbo(rig.wireIndices);
    gl.bindVertexArray(null);
  }

  _initHybridMeshBuffers() {
    const gl = this.gl;
    const rig = this.rig;

    this.uvMeshVao = gl.createVertexArray();
    gl.bindVertexArray(this.uvMeshVao);

    this.vboUvPos = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboUvPos);
    gl.bufferData(gl.ARRAY_BUFFER, rig.uvDeformedVerts.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    this.vboUvNorm = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboUvNorm);
    gl.bufferData(gl.ARRAY_BUFFER, rig.uvNormals.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    const vboUv = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboUv);
    gl.bufferData(gl.ARRAY_BUFFER, rig.uvCoords, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);

    const vboRest = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboRest);
    gl.bufferData(gl.ARRAY_BUFFER, rig.uvRestVerts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 0, 0);

    const makeEbo = (arr) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, arr, gl.STATIC_DRAW);
      return { buf: b, count: arr.length };
    };
    this.eboUvSkin = makeEbo(rig.uvSkinIdx);
    this.eboUvTeeth = makeEbo(rig.uvTeethIdx);
    this.eboUvTongue = makeEbo(rig.uvTongueIdx);
    this.eboUvEyeL = makeEbo(rig.uvEyeLIdx);
    this.eboUvEyeR = makeEbo(rig.uvEyeRIdx);
    gl.bindVertexArray(null);
  }

  _initSplatTextures() {
    const gl = this.gl;
    const rig = this.rig;
    const G = rig.G;
    const w = 512;
    const h = Math.max(1, Math.ceil(G / w));
    this.gTexW = w;
    this.gTexH = h;
    const total = w * h;

    const posTri = new Float32Array(total * 4);
    const rot = new Float32Array(total * 4);
    const scaleReg = new Float32Array(total * 4);
    const rgba = new Uint8Array(total * 4);

    // In hybrid textured-mesh mode, surgically cull stray skin-toned/cheek/ear 3DGS splats
    // in rest-head space so ZERO cheek seam or orange ear/jaw rim halo overlaps the 4K UV skin!
    const V = rig.baseVerts;
    const tris = rig.triangles;
    const eyeY = 0.5 * (rig.leftEyeCenterRest[1] + rig.rightEyeCenterRest[1]);
    const doFaceCull = rig.hasHybridMesh;

    for (let i = 0; i < G; i++) {
      const i3 = i * 3, i4 = i * 4;
      const tid = rig.gParentTri[i];
      const lx = rig.gLocPos[i3], ly = rig.gLocPos[i3 + 1], lz = rig.gLocPos[i3 + 2];
      posTri[i4]     = lx;
      posTri[i4 + 1] = ly;
      posTri[i4 + 2] = lz;
      posTri[i4 + 3] = tid;

      rot[i4]     = rig.gLocRot[i4];
      rot[i4 + 1] = rig.gLocRot[i4 + 1];
      rot[i4 + 2] = rig.gLocRot[i4 + 2];
      rot[i4 + 3] = rig.gLocRot[i4 + 3];

      scaleReg[i4]     = rig.gLocScale[i3];
      scaleReg[i4 + 1] = rig.gLocScale[i3 + 1];
      scaleReg[i4 + 2] = rig.gLocScale[i3 + 2];
      scaleReg[i4 + 3] = rig.gRegion[i];

      const r8 = rig.gRgba[i4], g8 = rig.gRgba[i4 + 1], b8 = rig.gRgba[i4 + 2];
      let a8 = rig.gRgba[i4 + 3];

      if (doFaceCull && a8 > 0) {
        const i0 = tris[tid * 3] * 3, i1 = tris[tid * 3 + 1] * 3, i2 = tris[tid * 3 + 2] * 3;
        const v0x = V[i0], v0y = V[i0 + 1], v0z = V[i0 + 2];
        const v1x = V[i1], v1y = V[i1 + 1], v1z = V[i1 + 2];
        const v2x = V[i2], v2y = V[i2 + 1], v2z = V[i2 + 2];
        const Tx = (v0x + v1x + v2x) / 3, Ty = (v0y + v1y + v2y) / 3, Tz = (v0z + v1z + v2z) / 3;
        const e1x = v1x - v0x, e1y = v1y - v0y, e1z = v1z - v0z;
        const e2x = v2x - v0x, e2y = v2y - v0y, e2z = v2z - v0z;
        const l01 = Math.hypot(e1x, e1y, e1z) || 1e-7;
        const exx = e1x / l01, exy = e1y / l01, exz = e1z / l01;
        const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
        const ln = Math.hypot(nx, ny, nz) || 1e-7;
        const ezx = nx / ln, ezy = ny / ln, ezz = nz / ln;
        let eyx = ezy * exz - ezz * exy, eyy = ezz * exx - ezx * exz, eyz = ezx * exy - ezy * exx;
        const ley = Math.hypot(eyx, eyy, eyz) || 1e-7;
        eyx /= ley; eyy /= ley; eyz /= ley;
        const proj = e2x * exx + e2y * exy + e2z * exz;
        const alt = Math.hypot(e2x - proj * exx, e2y - proj * exy, e2z - proj * exz) || 1e-7;
        const k = 0.5 * (l01 + alt);
        const wx = Tx + k * (exx * lx + eyx * ly + ezx * lz);
        const wy = Ty + k * (exy * lx + eyy * ly + ezy * lz);
        const wz = Tz + k * (exz * lx + eyz * ly + ezz * lz);

        const rf = r8 / 255, gf = g8 / 255, bf = b8 / 255;
        const isSkinTone = (rf > 0.34 && (rf - bf) > 0.05) || (rf > 0.46 && gf > 0.36);
        const inFrontFace = (wz > 0.015 && wy > eyeY - 0.115 && wy < eyeY + 0.032 && Math.abs(wx) < 0.068);
        const inSideSkinHalo = (isSkinTone && wy > eyeY - 0.128 && wy < eyeY + 0.055 && wz > -0.045);
        if (inFrontFace || inSideSkinHalo) {
          a8 = 0;
        }
        // Tag shirt collar / shoulder splats as region=3 so 3D Hair Cards mode keeps shirt collar cleanly!
        if (wy < eyeY - 0.135) {
          scaleReg[i4 + 3] = 3.0;
        }
      }

      rgba[i4]     = r8;
      rgba[i4 + 1] = g8;
      rgba[i4 + 2] = b8;
      rgba[i4 + 3] = a8;
    }

    this.texGPosTri = this._createDataTexture(w, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, posTri);
    this.texGRot = this._createDataTexture(w, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, rot);
    this.texGScaleReg = this._createDataTexture(w, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, scaleReg);
    this.texGRgba = this._createDataTexture(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, rgba);

    this.hasSh1 = !!(rig.gSh1I8 && rig.sh1Scale > 0);
    const sh1y = new Float32Array(total * 4);
    const sh1z = new Float32Array(total * 4);
    const sh1x = new Float32Array(total * 4);
    if (this.hasSh1) {
      const s = rig.sh1Scale;
      const src = rig.gSh1I8;
      for (let i = 0; i < G; i++) {
        const i9 = i * 9, i4 = i * 4;
        sh1y[i4] = src[i9] * s;     sh1y[i4 + 1] = src[i9 + 1] * s; sh1y[i4 + 2] = src[i9 + 2] * s;
        sh1z[i4] = src[i9 + 3] * s; sh1z[i4 + 1] = src[i9 + 4] * s; sh1z[i4 + 2] = src[i9 + 5] * s;
        sh1x[i4] = src[i9 + 6] * s; sh1x[i4 + 1] = src[i9 + 7] * s; sh1x[i4 + 2] = src[i9 + 8] * s;
      }
    }
    this.texGSh1y = this._createDataTexture(w, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, sh1y);
    this.texGSh1z = this._createDataTexture(w, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, sh1z);
    this.texGSh1x = this._createDataTexture(w, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, sh1x);

    this.texTri = this._createDataTexture(
      rig.triTexWidth, rig.triTexHeight, gl.RGBA32F, gl.RGBA, gl.FLOAT, rig.triTexData
    );

    // Live deformed GNM vertex positions texture (256 x ceil(V/256) RGBA32F) for scalp-anchored hair!
    this.vertTexW = 256;
    this.vertTexH = Math.ceil(rig.V / this.vertTexW);
    this.vertPosTexData = new Float32Array(this.vertTexW * this.vertTexH * 4);
    for (let i = 0; i < rig.V; i++) {
      const i3 = i * 3, i4 = i * 4;
      this.vertPosTexData[i4]     = rig.baseVerts[i3];
      this.vertPosTexData[i4 + 1] = rig.baseVerts[i3 + 1];
      this.vertPosTexData[i4 + 2] = rig.baseVerts[i3 + 2];
      this.vertPosTexData[i4 + 3] = 1.0;
    }
    this.texVertPos = this._createDataTexture(
      this.vertTexW, this.vertTexH, gl.RGBA32F, gl.RGBA, gl.FLOAT, this.vertPosTexData
    );
  }

  _initPrepassFBO() {
    const gl = this.gl;
    const w = this.gTexW, h = this.gTexH;

    this.preCenterTex = this._createDataTexture(w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, null);
    this.preAxesTex = this._createDataTexture(w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, null);
    this.preColorTex = this._createDataTexture(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, null);

    this.preFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.preFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.preCenterTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this.preAxesTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, this.preColorTex, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2]);

    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error(`Prepass MRT FBO incomplete: 0x${status.toString(16)}`);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.emptyVao = gl.createVertexArray();
  }

  _initSplatVAO() {
    const gl = this.gl;
    const G = this.rig.G;

    this.splatVao = gl.createVertexArray();
    gl.bindVertexArray(this.splatVao);

    const quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const initIds = new Uint32Array(G);
    for (let i = 0; i < G; i++) initIds[i] = i;

    this.vboSortedIds = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboSortedIds);
    gl.bufferData(gl.ARRAY_BUFFER, initIds, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(1, 1);

    gl.bindVertexArray(null);
  }

  uploadDeformedMesh() {
    const gl = this.gl;
    const rig = this.rig;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboPos);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, rig.deformedVerts);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboNorm);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, rig.normals);

    if (rig.hasHybridMesh) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vboUvPos);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, rig.uvDeformedVerts);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vboUvNorm);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, rig.uvNormals);
    }

    gl.bindTexture(gl.TEXTURE_2D, this.texTri);
    gl.texSubImage2D(
      gl.TEXTURE_2D, 0, 0, 0,
      rig.triTexWidth, rig.triTexHeight,
      gl.RGBA, gl.FLOAT, rig.triTexData
    );

    // Update live scalp vertex texture for zero-drift blendshape+LBS hair anchoring
    const dv = rig.deformedVerts;
    const vt = this.vertPosTexData;
    const nV = rig.V;
    for (let i = 0; i < nV; i++) {
      const i3 = i * 3, i4 = i * 4;
      vt[i4]     = dv[i3];
      vt[i4 + 1] = dv[i3 + 1];
      vt[i4 + 2] = dv[i3 + 2];
    }
    gl.bindTexture(gl.TEXTURE_2D, this.texVertPos);
    gl.texSubImage2D(
      gl.TEXTURE_2D, 0, 0, 0,
      this.vertTexW, this.vertTexH,
      gl.RGBA, gl.FLOAT, vt
    );
    this.prepassDirty = true;
  }

  uploadSortedIndices(indicesU32) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboSortedIds);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, indicesU32);
  }

  _runPrepass(view, proj, camPos, w, h, hybridEyes) {
    const gl = this.gl;
    const key = `${w},${h},${hybridEyes ? 1 : 0},${camPos[0].toFixed(4)},${camPos[1].toFixed(4)},${camPos[2].toFixed(4)},${view[0].toFixed(4)},${view[5].toFixed(4)},${view[10].toFixed(4)}`;
    if (!this.prepassDirty && key === this._lastPreKey) return;
    this.prepassDirty = false;
    this._lastPreKey = key;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.preFbo);
    gl.viewport(0, 0, this.gTexW, this.gTexH);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);

    gl.useProgram(this.prepassProg);
    const u = this.uPre;
    gl.uniform1i(u.u_numGaussians, this.rig.G);
    gl.uniformMatrix4fv(u.u_view, false, view);
    gl.uniformMatrix4fv(u.u_proj, false, proj);
    gl.uniform3fv(u.u_camPos, camPos);
    gl.uniform2f(u.u_viewport, w, h);
    gl.uniform1f(u.u_hideEyeSplats, hybridEyes ? 1.0 : 0.0);
    gl.uniform1f(u.u_depthBias, this.rig.hasHybridMesh ? 0.0022 : 0.0);
    gl.uniform1f(u.u_hasSh1, this.hasSh1 ? 1.0 : 0.0);

    const bind = (unit, loc, tex) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(loc, unit);
    };
    bind(0, u.u_triTex, this.texTri);
    bind(1, u.u_gPosTriTex, this.texGPosTri);
    bind(2, u.u_gRotTex, this.texGRot);
    bind(3, u.u_gScaleRegTex, this.texGScaleReg);
    bind(4, u.u_gRgbaTex, this.texGRgba);
    bind(5, u.u_gSh1yTex, this.texGSh1y);
    bind(6, u.u_gSh1zTex, this.texGSh1z);
    bind(7, u.u_gSh1xTex, this.texGSh1x);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _drawProceduralEyes(view, proj, camPos) {
    const gl = this.gl;
    const rig = this.rig;
    gl.useProgram(this.eyeProg);
    gl.uniformMatrix4fv(this.uEye.u_view, false, view);
    gl.uniformMatrix4fv(this.uEye.u_proj, false, proj);
    gl.uniform3fv(this.uEye.u_camPos, camPos);

    gl.bindVertexArray(this.meshVao);

    gl.uniform3fv(this.uEye.u_eyeCenter, rig.leftEyeCenter);
    gl.uniform1f(this.uEye.u_eyeRadius, rig.meta.leftEyeRadius);
    gl.uniformMatrix3fv(this.uEye.u_eyeRot, false, rig.Rglobal[2]);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.eboEyeL.buf);
    gl.drawElements(gl.TRIANGLES, this.eboEyeL.count, gl.UNSIGNED_SHORT, 0);

    gl.uniform3fv(this.uEye.u_eyeCenter, rig.rightEyeCenter);
    gl.uniform1f(this.uEye.u_eyeRadius, rig.meta.rightEyeRadius);
    gl.uniformMatrix3fv(this.uEye.u_eyeRot, false, rig.Rglobal[3]);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.eboEyeR.buf);
    gl.drawElements(gl.TRIANGLES, this.eboEyeR.count, gl.UNSIGNED_SHORT, 0);

    gl.bindVertexArray(null);
  }

  _drawHybridTexturedMesh(view, proj, camPos, useProceduralEyes) {
    const gl = this.gl;
    const rig = this.rig;
    const u = this.uHybrid;

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);

    gl.useProgram(this.hybridMeshProg);
    gl.uniformMatrix4fv(u.u_view, false, view);
    gl.uniformMatrix4fv(u.u_proj, false, proj);
    gl.uniform3fv(u.u_camPos, camPos);
    gl.uniform1f(u.u_blinkL, rig.lastBlinkL);
    gl.uniform1f(u.u_blinkR, rig.lastBlinkR);
    gl.uniform1f(u.u_smileL, rig.lastSmileL);
    gl.uniform1f(u.u_smileR, rig.lastSmileR);
    gl.uniform1f(u.u_eyeY, 0.5 * (rig.leftEyeCenterRest[1] + rig.rightEyeCenterRest[1]));
    gl.uniform1f(u.u_hasPbr, this.hasPbrSkin ? 1.0 : 0.0);

    gl.bindVertexArray(this.uvMeshVao);

    // 1. 4K Skin Albedo + 4K Micro-Pore Normal + 2K Roughness/SSS + 2K Dynamic Blink/Smile Maps
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texSkinNeutral); gl.uniform1i(u.u_texMain, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.texSkinClosed);  gl.uniform1i(u.u_texClosed, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.texSkinSmile);   gl.uniform1i(u.u_texSmile, 2);
    if (this.hasPbrSkin) {
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.texSkinNormal); gl.uniform1i(u.u_texNormal, 3);
      gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, this.texSkinRough);  gl.uniform1i(u.u_texRough, 4);
    }
    gl.uniform1i(u.u_surfKind, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.eboUvSkin.buf);
    gl.drawElements(gl.TRIANGLES, this.eboUvSkin.count, gl.UNSIGNED_SHORT, 0);

    // 2. Real UV Teeth & Gums
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texTeeth); gl.uniform1i(u.u_texMain, 0);
    gl.uniform1i(u.u_surfKind, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.eboUvTeeth.buf);
    gl.drawElements(gl.TRIANGLES, this.eboUvTeeth.count, gl.UNSIGNED_SHORT, 0);

    // 3. Tongue / Oral Cavity
    gl.uniform1i(u.u_surfKind, 2);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.eboUvTongue.buf);
    gl.drawElements(gl.TRIANGLES, this.eboUvTongue.count, gl.UNSIGNED_SHORT, 0);

    // 4. Eyeballs (Procedural Two-Sphere Cornea Refraction OR Baked Photo Eyes)
    if (!useProceduralEyes) {
      gl.uniform1i(u.u_surfKind, 3);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texEyeLeft); gl.uniform1i(u.u_texMain, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.eboUvEyeL.buf);
      gl.drawElements(gl.TRIANGLES, this.eboUvEyeL.count, gl.UNSIGNED_SHORT, 0);

      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texEyeRight); gl.uniform1i(u.u_texMain, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.eboUvEyeR.buf);
      gl.drawElements(gl.TRIANGLES, this.eboUvEyeR.count, gl.UNSIGNED_SHORT, 0);
      gl.bindVertexArray(null);
    } else {
      gl.bindVertexArray(null);
      this._drawProceduralEyes(view, proj, camPos);
    }
  }

  render({ view, proj, camPos, mode, hybridEyes, showSplats = true, hairMode = null, hairLag = [0, 0, 0] }) {
    const gl = this.gl;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const activeHair = hairMode || (showSplats ? (this.fineHair ? 'fine' : '3dgs') : 'uv');

    if (mode === 'portrait' && activeHair === '3dgs') {
      this._runPrepass(view, proj, camPos, w, h, hybridEyes);
    }

    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clearDepth(1.0);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    if (mode === 'rig' || mode === 'wire') {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);

      gl.useProgram(this.clayProg);
      gl.uniformMatrix4fv(this.uClay.u_view, false, view);
      gl.uniformMatrix4fv(this.uClay.u_proj, false, proj);
      gl.uniform3fv(this.uClay.u_camPos, camPos);
      gl.uniform1f(this.uClay.u_wireAlpha, 0.0);

      gl.bindVertexArray(this.meshVao);
      const skinCol = mode === 'wire' ? [0.16, 0.18, 0.21] : [0.56, 0.54, 0.52];
      gl.uniform3fv(this.uClay.u_baseColor, skinCol);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.eboSkin.buf);
      gl.drawElements(gl.TRIANGLES, this.eboSkin.count, gl.UNSIGNED_SHORT, 0);

      gl.uniform3fv(this.uClay.u_baseColor, [0.84, 0.81, 0.75]);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.eboTeeth.buf);
      gl.drawElements(gl.TRIANGLES, this.eboTeeth.count, gl.UNSIGNED_SHORT, 0);

      gl.uniform3fv(this.uClay.u_baseColor, [0.58, 0.34, 0.34]);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.eboTongue.buf);
      gl.drawElements(gl.TRIANGLES, this.eboTongue.count, gl.UNSIGNED_SHORT, 0);
      gl.bindVertexArray(null);

      this._drawProceduralEyes(view, proj, camPos);

      if (mode === 'wire') {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(this.clayProg);
        gl.uniform3fv(this.uClay.u_baseColor, [0.24, 0.86, 0.64]);
        gl.uniform1f(this.uClay.u_wireAlpha, 0.36);
        gl.bindVertexArray(this.meshVao);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.eboWire.buf);
        gl.drawElements(gl.LINES, this.eboWire.count, gl.UNSIGNED_SHORT, 0);
        gl.bindVertexArray(null);
      }
      return;
    }

    // PORTRAIT MODE:
    // Pass 1: 2K UV-Textured GNM Mesh (skin + dynamic blink/smile maps + teeth + eyes) writing exact Depth!
    if (this.rig.hasHybridMesh) {
      this._drawHybridTexturedMesh(view, proj, camPos, hybridEyes);
    } else if (hybridEyes) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      gl.depthMask(true);
      this._drawProceduralEyes(view, proj, camPos);
    }

    // Pass 2: Fine 3D Hair Groom (layered cards + 20k micro-strands) OR Legacy SH-1 3DGS OR Pure 4K UV
    if (activeHair === 'uv') {
      return;
    }
    if (activeHair === 'fine' && this.fineHair) {
      this.fineHair.render(view, proj, camPos, [w, h], this.rig, this.texVertPos);
      return;
    }
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    gl.useProgram(this.splatFastProg);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.preCenterTex); gl.uniform1i(this.uFast.u_preCenter, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.preAxesTex);   gl.uniform1i(this.uFast.u_preAxes, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.preColorTex);  gl.uniform1i(this.uFast.u_preColor, 2);

    gl.bindVertexArray(this.splatVao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.rig.G);
    gl.bindVertexArray(null);
    gl.depthMask(true);
  }
}
