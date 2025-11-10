#version 150
in vec3 vN;        // view-space normal (camera assumed upright)
in vec2 vUV;
in float height;   // model-space Y passed from VS

out vec4 outColor;

uniform sampler2D tex;   // floor (low + flat)
uniform sampler2D tex1;  // rock
uniform sampler2D tex2;  // grass
uniform sampler2D tex3;  // snow
uniform vec3 uLightDir;  // view-space
uniform vec3 uUp;

// ----------------- helpers -----------------
float saturate(float x){ return clamp(x, 0.0, 1.0); }
vec2  tiling(vec2 uv, float scale){ return uv * scale; }

// super cheap value noise (enough for breakup)
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7))) * 43758.5453123); }
float noise(vec2 p){
    vec2 i = floor(p);
    vec2 f = fract(p);
    float a = hash(i);
    float b = hash(i + vec2(1.0,0.0));
    float c = hash(i + vec2(0.0,1.0));
    float d = hash(i + vec2(1.0,1.0));
    vec2 u = f*f*(3.0-2.0*f);
    return mix(mix(a,b,u.x), mix(c,d,u.x), u.y);
}

// ----------------- main -----------------
void main()
{
    // lighting (simple lambert + ambient)
    vec3 N = normalize(vN);
    float ndl = max(dot(N, normalize(uLightDir)), 0.0);
    float shade = 0.15 + 0.85 * ndl;

    // ---- parameters you’ll likely tweak ----
    float hMin = 0.0;     // terrain lowest Y in model space
    float hMax = 30.0;    // terrain highest Y in model space

    float snowStart = 0.90;  // normalized height where snow begins to appear
    float snowFull  = 0.95;  // normalized height where it's full snow
   
    

    float floorEnd  = 0.15;  // normalized height where "floor" fades out
    float floorMaxSlope = 0.20; // ~cosine threshold via N.y (0=vertical,1=flat)

    float rockSlopeStart = 0.35; // start preferring rock
    float rockSlopeFull  = 0.70; // fully rock on steep slopes

    float grassBiasMid   = 0.45; // height where grass is most common
    float grassBiasWidth = 0.35; // how wide the grassy band is

    // texture scale (tiling)
    float texScaleFloor = 4.0;
    float texScaleRock  = 6.0;
    float texScaleGrass = 5.0;
    float texScaleSnow  = 4.0;

    // noise control
    float blotchScale   = 12.0;
    float blotchAmount  = 0.25;  // how strongly noise pushes rock/grass weights

    // ---- derived quantities ----
    float hN = saturate((height - hMin) / max(0.0001, (hMax - hMin))); // 0..1
    // “Slope” from view-space normal: near 0 = flat, near 1 = vertical
    // (Assumes camera upright; for full correctness, pass world-space N or an up vector)
    float slope = 1.0 - abs(dot(N, normalize(uUp)));
    float snowH = smoothstep(snowStart, snowFull, hN);
    float snowSlope = smoothstep(0.3, 0.9, 1.0 - slope); // tweak 0.2/0.6 to taste
    // Snow mask by height (smooth ramp)
    float snowW = snowH * snowSlope;
    snowW = 0.75 * pow(saturate(snowW), 1.5);

    // Floor mask: very low heights + very flat
    float lowMask   = 1.0 - smoothstep(0.0, floorEnd, hN);
    float flatMask  = smoothstep(1.0, floorMaxSlope, slope); // invert slope → flat
    float floorW    = saturate(lowMask * flatMask) * (1.0 - snowW);

    // Rock vs grass core weights from slope
    float rockSlopeW  = smoothstep(rockSlopeStart, rockSlopeFull, slope);
    float grassSlopeW = 1.0 - rockSlopeW;

    // Height bias: grass more mid/low, rock more high
    float grassHeightBias = exp(-pow((hN - grassBiasMid)/max(0.0001,grassBiasWidth), 2.0)); // bell curve
    float rockHeightBias  = 1.0 - grassHeightBias;

    // Noise to create blotches of each within the other
    float n = noise(tiling(vUV, blotchScale)) * 2.0 - 1.0; // -1..1
    float rockNoise  = saturate(0.5 + blotchAmount * n);
    float grassNoise = saturate(0.5 - blotchAmount * n);

    // Combine influences
    float rockW  = rockSlopeW  * mix(0.6, 1.0, rockHeightBias)  * rockNoise;
    float grassW = grassSlopeW * mix(0.6, 1.0, grassHeightBias) * grassNoise;

    // Kill rock/grass where floor or snow dominate; we'll normalize later
    rockW  *= (1.0 - floorW) * (1.0 - snowW);
    grassW *= (1.0 - floorW) * (1.0 - snowW);

    // Normalize weights so they sum to 1 (if anything is present)
    float sumW = floorW + rockW + grassW + snowW + 1e-6;
    floorW /= sumW; rockW /= sumW; grassW /= sumW; snowW /= sumW;

    // Sample textures
    vec3 floorTex = texture(tex,  tiling(vUV, texScaleFloor)).rgb; // low+flat
    vec3 rockTex  = texture(tex1, tiling(vUV, texScaleRock )).rgb;
    vec3 grassTex = texture(tex2, tiling(vUV, texScaleGrass)).rgb;
    vec3 snowTex  = texture(tex3, tiling(vUV, texScaleSnow )).rgb;

    // Blend
    vec3 albedo = floorW * floorTex +
                  rockW  * rockTex  +
                  grassW * grassTex +
                  snowW  * snowTex;

    outColor = vec4(albedo * shade, 1.0);
}
