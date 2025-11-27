// Lab 4 – Terrain generation from a TGA heightmap (single file demo)
//
// Uses your framework: MicroGlut, GL_utilities, VectorUtils4, LittleOBJLoader, LoadTGA.
//
// - Loads a TGA heightmap with LoadTGATextureData(...)
// - Builds a grid mesh from the image (one vertex per texel)
// - Computes normals via central differences so lighting looks correct
// - Writes terrain shaders to disk on startup (terrain.vert/terrain.frag)
//
// Controls: none (just renders). Tweak HEIGHT_SCALE and CELL_SIZE below.

#define MAIN
#include "MicroGlut.h"
#include "GL_utilities.h"
#include "VectorUtils4.h"
#include "LittleOBJLoader.h"
#include "LoadTGA.h"
#include "SimpleGUI.h"
#include "SpriteLight.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define radians(deg) ((deg) * (M_PI / 180.0f))
#define USE_PROCEDURAL_HEIGHT 1

typedef struct {
    unsigned char p[512]; // permutation table duplicated
} PermTable;

typedef struct
{
    float* heights;  /* size = n * n */
    int n;           /* grid size (assume square: n = W = H) */
} HeightField;

HeightField gHeightField;

GLfloat square[] = {
							-1,-1,0,
							-1,1, 0,
							1,1, 0,
							1,-1, 0};
GLfloat squareTexCoord[] = {
							 0, 0,
							 0, 1,
							 1, 1,
							 1, 0};
GLuint squareIndices[] = {0, 1, 2, 0, 2, 3};

vec3 lightSourcesColorsArr[] = {vec3(1.0f, 1.0f, 1.0f) }; // White light

GLint isDirectional[] = {1};


vec3 lightSourcesDirectionsPositions[] = {
    Normalize(SetVector(0.0f, 0.4f, -1.0f))   // from above, towards -Y, a bit from +X and -Z
}; // White light along Z

GLfloat specularExponent[] = {100.0, 200.0, 30.0};

Model* squareModel;

const int initWidth=900, initHeight=700;

// --------------------- Tweakables ---------------------
float HEIGHT_SCALE = 100.0f;   // world units for height = 1.0
static const float CELL_SIZE_X    = 1.0f;
static const float CELL_SIZE_Z    = 1.0f;    // world distance between adjacent height samples
static const char* SAND  = "Texture_4_Diffuse2.tga"; // any color texture to visualize UVs
static const char* ROCK  = "Texture_2_Diffuse.tga"; // any color texture to visualize UVs
static const char* GRASS  = "Texture_11_Diffuse.tga"; // any color texture to visualize UVs
static const char* SNOW  = "snow1.tga"; // any color texture to visualize UVs
int   W = 512, H = 512;         // was 1024 -> lighten the mesh (see perf section)
uint32_t seed = 1337u;
int   octaves     = 6;
float baseFreq    = 0.0045f;
float baseAmp     = 1.0f;
float lacunarity  = 2.0f;
float gain        = 0.5f;
float contrast    = 1.8f;       // >1 = sharper peaks/valleys
float gammaCurve  = 0.85f;      // <1 lifts highs; >1 deepens lows

// --------------------- Globals ------------------------
mat4 projectionMatrix;
GLuint program = 0;
GLuint program_sky;
GLuint phongshader;
GLuint mergeshader;
FBOstruct *fbo1, *fbo2, *fbo3;
GLuint tex = 0;
GLuint tex1 = 0;
GLuint tex2 = 0;
GLuint tex3 = 0;
GLuint skyTex;

Model* terrainModel = NULL;
Model *sky;
TextureData ttex; // heightmap data

vec3 cameraPos = {0.0f, 150.0f, 8.0f};  // Camera's position
vec3 cameraFront = {0.0f, 0.0f, -1.0f}; // Direction camera is facing
vec3 cameraUp = {0.0f, 1.0f, 0.0f}; // Up direction

float yaw = -90.0f; // Left/right rotation
float pitch = 0.0f; // Up/down rotation
float cameraSpeed = 5.0f;

float rotateX = 30;
float rotateY = 8;
float rotateZ = 0;

static inline uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x; return x;
}

static void perm_init(PermTable* pt, uint32_t seed)
{
    // Fisher-Yates shuffle of 0..255 using xorshift seed
    unsigned char base[256];
    for (int i=0;i<256;i++) base[i]=(unsigned char)i;
    for (int i=255;i>0;i--) {
        uint32_t r = xorshift32(&seed) % (i+1);
        unsigned char tmp = base[i]; base[i] = base[r]; base[r] = tmp;
    }
    for (int i=0;i<256;i++) { pt->p[i] = base[i]; pt->p[256+i] = base[i]; }
}

static inline float fadef(float t) { return ((6*t - 15)*t + 10)*t*t*t; }
static inline float lerpf(float a, float b, float t) { return a + t*(b - a); }

// 4 gradients (like your JS), fast and fine for terrain
static inline void grad2(int h, float x, float y, float* outDot)
{
    switch (h & 3) {
        case 0: *outDot =  x + y; break;
        case 1: *outDot = -x + y; break;
        case 2: *outDot = -x - y; break;
        default:*outDot =  x - y; break;
    }
}

// Perlin 2D in [-1, 1]
static float perlin2D(float x, float y, const PermTable* pt)
{
    int X = (int)floorf(x) & 255;
    int Y = (int)floorf(y) & 255;

    float xf = x - floorf(x);
    float yf = y - floorf(y);

    int aa = pt->p[ pt->p[X]   + Y   ];
    int ab = pt->p[ pt->p[X]   + Y+1 ];
    int ba = pt->p[ pt->p[X+1] + Y   ];
    int bb = pt->p[ pt->p[X+1] + Y+1 ];

    float dBL, dTL, dBR, dTR; // bottom-left/top-left/bottom-right/top-right
    grad2(aa, xf    , yf    , &dBL);
    grad2(ab, xf    , yf-1.0, &dTL);
    grad2(ba, xf-1.0, yf    , &dBR);
    grad2(bb, xf-1.0, yf-1.0, &dTR);

    float u = fadef(xf);
    float v = fadef(yf);

    float x1 = lerpf(dBL, dBR, u);
    float x2 = lerpf(dTL, dTR, u);
    return lerpf(x1, x2, v); // [-~1, ~1]
}

// Fractal Brownian Motion (FBM). Returns roughly in [-sumAmp, sumAmp].
static float fbm2D(float x, float y, const PermTable* pt,
                   int octaves, float freq, float amp, float lacunarity, float gain)
{
    float sum = 0.0f;
    for (int i=0; i<octaves; ++i) {
        sum += amp * perlin2D(x*freq, y*freq, pt);
        freq *= lacunarity;
        amp  *= gain;
    }
    return sum;
}

// Fill a TextureData with an 8-bit grayscale FBM heightmap
static void CreateProceduralHeightTexture(TextureData* t,
                                          int W, int H, uint32_t seed,
                                          int octaves, float baseFreq,
                                          float baseAmp, float lacunarity, float gain,
                                          float contrast, float gammaCurve)
{
    t->width = W; t->height = H; t->bpp = 8;
    t->imageData = (unsigned char*)malloc(W*H);
    if (!t->imageData) { fprintf(stderr, "OOM height image\n"); exit(1); }

    PermTable pt; perm_init(&pt, seed);

    // 1) generate to float buffer
    float* f = (float*)malloc(sizeof(float)*W*H);
    if (!f) { fprintf(stderr, "OOM float height\n"); exit(1); }

    float hmin = 1e30f, hmax = -1e30f;
    for (int y=0; y<H; ++y) {
        for (int x=0; x<W; ++x) {
            float n = fbm2D((float)x, (float)y, &pt, octaves, baseFreq, baseAmp, lacunarity, gain);
            f[x + y*W] = n;
            if (n < hmin) hmin = n;
            if (n > hmax) hmax = n;
        }
    }

    // 2) normalize to [0,1]
    float inv = (hmax > hmin) ? 1.0f / (hmax - hmin) : 1.0f;
    for (int i=0; i<W*H; ++i) {
        float h = (f[i] - hmin) * inv;          // [0,1]

        // 3) optional contrast around 0.5 (k>1 boosts peaks/valleys)
        h = 0.5f + (h - 0.5f) * contrast;
        if (h < 0.0f) h = 0.0f; if (h > 1.0f) h = 1.0f;

        // 4) optional gamma ( <1 = lift peaks, >1 = deepen valleys )
        if (gammaCurve > 0.0f)
            h = powf(h, gammaCurve);

        t->imageData[i] = (unsigned char)lrintf(h * 255.0f);
    }

    free(f);
}

// --------------------- Height sampling helpers ---------------------
static inline float luminance_u8(unsigned char r, unsigned char g, unsigned char b)
{
    // Rec. 709 luminance
    return (0.2126f*r + 0.7152f*g + 0.0722f*b) / 255.0f;
}
static inline float sampleHeight(TextureData* tex, int x, int z)
{
    // Clamp for border; texture is row-major: x + z*width
    if (x < 0) x = 0; if (z < 0) z = 0;
    if (x >= (int)tex->width)  x = tex->width-1;
    if (z >= (int)tex->height) z = tex->height-1;

    const int idx = x + z * tex->width;
    const int bpp = tex->bpp;            // bits per pixel (8, 24, 32)
    const int ch  = bpp / 8;
    const unsigned char* data = tex->imageData;

    if (ch == 1)
    {
        unsigned char v = data[idx];
        return (float)v / 255.0f;
    }
    else if (ch == 3 || ch == 4)
    {
        // LoadTGA typically returns RGB(A). If your loader is BGR, swap r<->b.
        const unsigned char* p = &data[idx * ch];
        unsigned char r = p[0], g = p[1], b = p[2];
        return luminance_u8(r,g,b);
    }
    else
    {
        // Unexpected format; fall back
        return 0.0f;
    }
}

// --------------------- Model builder ---------------------
static Model* GenerateTerrainWithStride(TextureData* tex, int stride)
{
    const int W0 = tex->width, H0 = tex->height;
    const int W  = (W0-1)/stride + 1;
    const int H  = (H0-1)/stride + 1;

    const int vertexCount   = W * H;
    const int triangleCount = (W - 1) * (H - 1) * 2;
    const int indexCount    = triangleCount * 3;

    vec3* positions = (vec3*)malloc(sizeof(vec3) * vertexCount);
    vec3* normals   = (vec3*)malloc(sizeof(vec3) * vertexCount);
    vec2* uvs       = (vec2*)malloc(sizeof(vec2) * vertexCount);
    GLuint* indices = (GLuint*)malloc(sizeof(GLuint) * indexCount);

    const float originX = -0.5f * (W - 1) * CELL_SIZE_X * stride;
    const float originZ = -0.5f * (H - 1) * CELL_SIZE_Z * stride;

    for (int z=0; z<H; ++z) for (int x=0; x<W; ++x)
    {
        int tx = x*stride; if (tx > W0-1) tx = W0-1;
        int tz = z*stride; if (tz > H0-1) tz = H0-1;
        int i = x + z*W;

        float h = sampleHeight(tex, tx, tz) * HEIGHT_SCALE;

        positions[i].x = originX + x * CELL_SIZE_X * stride;
        positions[i].y = h;
        positions[i].z = originZ + z * CELL_SIZE_Z * stride;

        uvs[i].x = (float)tx / (float)(W0 - 1);
        uvs[i].y = (float)tz / (float)(H0 - 1);
    }

    for (int z=0; z<H; ++z) for (int x=0; x<W; ++x)
    {
        int tx = x*stride, tz = z*stride;
        float hL = sampleHeight(tex, tx - stride, tz) * HEIGHT_SCALE;
        float hR = sampleHeight(tex, tx + stride, tz) * HEIGHT_SCALE;
        float hD = sampleHeight(tex, tx, tz - stride) * HEIGHT_SCALE;
        float hU = sampleHeight(tex, tx, tz + stride) * HEIGHT_SCALE;

        float dx = (hR - hL) / (2.0f * CELL_SIZE_X * stride);
        float dz = (hU - hD) / (2.0f * CELL_SIZE_Z * stride);

        normals[x + z*W] = Normalize(SetVector(-dx, 1.0f, -dz));
    }

    int k=0;
    for (int z=0; z<H-1; ++z) for (int x=0; x<W-1; ++x)
    {
        int v0 =  x    +  z    * W;
        int v1 = (x+1) +  z    * W;
        int v2 =  x    + (z+1) * W;
        int v3 = (x+1) + (z+1) * W;
        indices[k++] = v0; indices[k++] = v2; indices[k++] = v1;
        indices[k++] = v1; indices[k++] = v2; indices[k++] = v3;
    }

    Model* m = LoadDataToModel(positions, normals, uvs, NULL, indices, vertexCount, indexCount);
    free(positions); free(normals); free(uvs); free(indices);
    return m;
}

static inline float HF_GetHeight(const HeightField* hf, int i, int j)
{
    return hf->heights[i * hf->n + j];
}

static inline void HF_SetHeight(HeightField* hf, int i, int j, float h)
{
    hf->heights[i * hf->n + j] = h;
}

float HF_GetCenterHeight(const HeightField* hf)
{
    int n = hf->n;
    int cx = n / 2;
    int cz = n / 2;
    return HF_GetHeight(hf, cx, cz);  // already in world units
}

static void HF_Init(HeightField* hf, int n)
{
    hf->n = n;
    hf->heights = (float*)malloc(sizeof(float) * n * n);
}

static void HF_Free(HeightField* hf)
{
    if (hf->heights)
    {
        free(hf->heights);
        hf->heights = NULL;
        hf->n = 0;
    }
}

/* 8-neighborhood offsets (N, NE, E, SE, S, SW, W, NW) */
static const int dx8[8] = { 0, 1, 1, 1, 0,-1,-1,-1 };
static const int dz8[8] = { 1, 1, 0,-1,-1,-1, 0, 1 };

/* distance factors (1 for straight, sqrt(2) for diagonal) */
static const float length8[8] = {
    1.0f, 1.41421356f, 1.0f, 1.41421356f,
    1.0f, 1.41421356f, 1.0f, 1.41421356f
};

static inline void HF_Remove(HeightField* hf, int i, int j, float amount)
{
    float h = HF_GetHeight(hf, i, j) - amount;
    HF_SetHeight(hf, i, j, h);
}

static inline void HF_Add(HeightField* hf, int i, int j, float amount)
{
    float h = HF_GetHeight(hf, i, j) + amount;
    HF_SetHeight(hf, i, j, h);
}

static void BuildHeightFieldFromTexture(TextureData* tex, HeightField* hf)
{
    int n = (int)tex->width;
    if ((int)tex->height < n)
        n = (int)tex->height;

    HF_Free(hf);
    HF_Init(hf, n);

    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            float h01 = sampleHeight(tex, i, j);  /* 0..1 */
            HF_SetHeight(hf, i, j, h01 * HEIGHT_SCALE);
        }
    }
}


void ThermalErosionStep(HeightField* hf)
{
    const float tanThresholdAngle = 0.6f;    /* ~33° */
    const float cellSize = CELL_SIZE_X;      /* assume X and Z same */

    int n = hf->n;

    /* Optional: work from a copy to avoid feedback within same iteration */
    HeightField original;
    HF_Init(&original, n);
    memcpy(original.heights, hf->heights, sizeof(float) * n * n);

    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            float zp = HF_GetHeight(&original, i, j);

            int iSteepest = -1, jSteepest = -1;
            float bestSlope = 0.0f;

            for (int k = 0; k < 8; ++k)
            {
                int in = i + dx8[k];
                int jn = j + dz8[k];

                if (in < 0 || in >= n || jn < 0 || jn >= n)
                    continue;

                float zn = HF_GetHeight(&original, in, jn);
                float zDiff = zp - zn;

                if (zDiff <= 0.0f)
                    continue;

                /* slope = height difference / (horizontal distance) */
                float slope = zDiff / (cellSize * length8[k]);

                if (slope > bestSlope)
                {
                    bestSlope = slope;
                    iSteepest = in;
                    jSteepest = jn;
                }
            }

            if (iSteepest >= 0 && bestSlope > tanThresholdAngle)
            {
                float amount = 0.1f;  /* tweak */
                HF_Remove(hf, i, j, amount);
                HF_Add(hf, iSteepest, jSteepest, amount);
            }
        }
    }

    HF_Free(&original);
}

static void FreeHeightmap(TextureData* t) {
    if (t->imageData) { free(t->imageData); t->imageData = NULL; }
}

static void RebuildTerrain(void)
{
    clock_t t0 = clock();

    // 1) dispose previous CPU/GPU resources (if your framework has DeleteModel, call it)
    if (terrainModel) {
        // If you have DeleteModel(terrainModel); call it here.
        terrainModel = NULL;
    }
    FreeHeightmap(&ttex);

    // 2) regenerate heightmap once using current gParams
    CreateProceduralHeightTexture(&ttex, W, H, seed,
    octaves, baseFreq, baseAmp, lacunarity, gain,
    contrast, gammaCurve);

    BuildHeightFieldFromTexture(&ttex, &gHeightField);

    int stride = 4;                 // try 2 first; 4 if you still see lag
    terrainModel = GenerateTerrainWithStride(&ttex, stride);

    clock_t t1 = clock();
    double ms = 1000.0 * (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
    

    glutPostRedisplay(); // ask GLUT to redraw once
}

static void HeightFieldToTexture(const HeightField* hf, TextureData* tex)
{
    int n = hf->n;
    int w = (int)tex->width;

    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            float hWorld = HF_GetHeight(hf, i, j);  /* world units */
            float h01 = hWorld / HEIGHT_SCALE;      /* back to 0..1 */

            if (h01 < 0.0f) h01 = 0.0f;
            if (h01 > 1.0f) h01 = 1.0f;

            int idx = i + j * w;
            tex->imageData[idx] = (unsigned char)lrintf(h01 * 255.0f);
        }
    }
}

static void MeteorCrash()
{
    int n = gHeightField.n;

    // 1) impact at the center of the heightfield
    int cx = n / 2;
    int cz = n / 2;

    float centerHeight = HF_GetHeight(&gHeightField, cx, cz);
    vec3 centerPos = { 0.0f, centerHeight, 0.0f };
    printf("Meteor impact at world = (%f, %f, %f)\n",
           centerPos.x, centerPos.y, centerPos.z);

    // 2) crater parameters (tweak these)
    float craterRadiusWorld = 100.0f; // world units (same units as your terrain)
    float craterDepth       = 50.0f; // how deep the center is carved

    float cellSize = CELL_SIZE_X;    // assume X == Z
    float craterRadiusCells = craterRadiusWorld / cellSize;
    float r2 = craterRadiusCells * craterRadiusCells;

    // 3) carve crater in heightfield (simple bowl shape)
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            float dx = (float)(i - cx);
            float dz = (float)(j - cz);
            float dist2 = dx*dx + dz*dz;

            if (dist2 < r2)
            {
                float dist = sqrtf(dist2);
                float t = dist / craterRadiusCells;   // 0 at center, 1 at rim
                float falloff = 1.0f - t;             // linear
                // smooth it a bit (smoothstep)
                falloff = 1.0f - (t * t);

                float h = HF_GetHeight(&gHeightField, i, j);
                h -= craterDepth * falloff;           // carve down
                HF_SetHeight(&gHeightField, i, j, h);
            }
        }
    }

    // 4) copy modified heights back into the 0..255 texture
    HeightFieldToTexture(&gHeightField, &ttex);

    // 5) rebuild the terrain mesh from updated texture
    if (terrainModel)
    {
        // If you have a real DeleteModel(terrainModel); call it here instead of just NULL.
        terrainModel = NULL;
    }

    int stride = 4; // same stride you used elsewhere
    terrainModel = GenerateTerrainWithStride(&ttex, stride);

    glutPostRedisplay();
}

// --------------------- App init/display ---------------------
void init(void)
{
    // GL init
    glClearColor(0.4, 0.6, 0.9, 0.0);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    printError("GL inits");

    projectionMatrix = frustum(-0.1, 0.1, -0.1, 0.1, 0.2, 5000.0f);


    // Shader
    program = loadShaders("terrain.vert", "terrain.frag");
    program_sky = loadShaders("sky.vert", "sky.frag");
    phongshader = loadShaders("phong.vert", "phong.frag"); 
    mergeshader = loadShaders("merge.vert", "merge.frag");
    glUseProgram(mergeshader);
    glUniform1i(glGetUniformLocation(mergeshader, "lightTex"), 0); // texture unit 0
    glUniform1i(glGetUniformLocation(mergeshader, "albedoTex"),  1); // texture unit 1
    glUniform1i(glGetUniformLocation(mergeshader, "skyTex"),    2);
    
    glUseProgram(program);
    printError("init shader");
    glUniformMatrix4fv(glGetUniformLocation(program, "projMatrix"), 1, GL_TRUE, projectionMatrix.m);
    
    fbo1 = initFBO(initWidth, initHeight, 0);
	fbo2 = initFBO(initWidth, initHeight, 0);
    fbo3 = initFBO(initWidth, initHeight, 0); // skybox

    squareModel = LoadDataToModel(
			(vec3 *)square, NULL, (vec2 *)squareTexCoord, NULL,
			squareIndices, 4, 6);


    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glUniform1i(glGetUniformLocation(program, "tex"), 0); // texture unit 0
    glUniform1i(glGetUniformLocation(program, "tex1"), 1); // texture unit 0
    glUniform1i(glGetUniformLocation(program, "tex2"), 2); // texture unit 0
    glUniform1i(glGetUniformLocation(program, "tex3"), 3); // texture unit 0
   

    // Optional diffuse texture (for color); not required for height
    LoadTGATextureSimple(SAND, &tex);
    LoadTGATextureSimple(ROCK, &tex1);
    LoadTGATextureSimple(GRASS, &tex2);
    LoadTGATextureSimple(SNOW, &tex3);

    glDisable(GL_DEPTH_TEST);
	glDisable(GL_CULL_FACE);
	   
    glUseProgram(program_sky);

    LoadTGATextureSimple("Daylight Box UV.tga", &skyTex);

    glActiveTexture(GL_TEXTURE4);
    glBindTexture(GL_TEXTURE_2D, skyTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    // (optional but nice)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glUniform1i(glGetUniformLocation(program_sky, "skyTex"), 4);
	
     glUniformMatrix4fv(glGetUniformLocation(program_sky, "projMatrix"), 1, GL_TRUE, projectionMatrix.m);
    

    glUseProgram(program);
    glEnable(GL_DEPTH_TEST);
	glDisable(GL_CULL_FACE);
    // Heightmap
  
    // Pick resolution + FBM params you like
    

    CreateProceduralHeightTexture(&ttex, W, H, seed,
    octaves, baseFreq, baseAmp, lacunarity, gain,
    contrast, gammaCurve);

    BuildHeightFieldFromTexture(&ttex, &gHeightField);

    sky = LoadModel("skybox-full-tweaked.obj");

    sgCreateSlider(-1, -1, 200, &baseFreq, 0.0005, 0.01);
    sgCreateDisplayFloat(-1, -1, "Basefreq: ", &baseFreq);

    // HEIGHT_SCALE: vertical exaggeration (height in world units)
    sgCreateSlider(-1, -1, 200, &HEIGHT_SCALE, 20.0, 400.0);
    sgCreateDisplayFloat(-1, -1, "Heightscale: ", &HEIGHT_SCALE);

    // contrast: exaggerates peaks/valleys by pushing away from midgray
    sgCreateSlider(-1, -1, 200, &contrast, 0.5, 3.0);
    sgCreateDisplayFloat(-1, -1, "Contrast: ", &contrast);

    // gammaCurve: shifts brightness curve (<1 = higher peaks, >1 = deeper valleys)
    sgCreateSlider(-1, -1, 200, &gammaCurve, 0.5, 1.5);
    sgCreateDisplayFloat(-1, -1, "Gammacurve: ", &gammaCurve);

    sgSetFrameColor(0,0,0);
    sgSetBackgroundColor(1, 1, 1, 0.5);
    sgSetTextColor(0, 0, 0);

// Build terrain from heightmap (unchanged)
    int stride = 4;                 // try 2 first; 4 if you still see lag
    terrainModel = GenerateTerrainWithStride(&ttex, stride);
    printf("Heightmap: %dx%d, bpp=%d\n", ttex.width, ttex.height, ttex.bpp);

    printError("init terrain");

    printf("Note: DrawModel may warn about inNormal if the compiler optimizes it away; that's fine.\n");
}

void moveCamera() {
    vec3 right = normalize(cross(cameraFront, cameraUp));
    float rotationSpeed = 2.0f;

    if (glutKeyIsDown('w')) // Move forward
        cameraPos = VectorAdd(cameraPos, ScalarMult(cameraFront, cameraSpeed));
    if (glutKeyIsDown('s')) // Move backward
        cameraPos = VectorSub(cameraPos, ScalarMult(cameraFront, cameraSpeed));
    if (glutKeyIsDown('a')) // Move left (strafe)
        cameraPos = VectorSub(cameraPos, ScalarMult(right, cameraSpeed));
    if (glutKeyIsDown('d')) // Move right (strafe)
        cameraPos = VectorAdd(cameraPos, ScalarMult(right, cameraSpeed));
    if (glutKeyIsDown('q')) // Move up
        cameraPos = VectorAdd(cameraPos, ScalarMult(cameraUp, cameraSpeed));
    if (glutKeyIsDown('e')) // Move down
        cameraPos = VectorSub(cameraPos, ScalarMult(cameraUp, cameraSpeed));

    if (glutKeyIsDown(GLUT_KEY_LEFT))  // Rotate left
        yaw -= rotationSpeed;
    if (glutKeyIsDown(GLUT_KEY_RIGHT)) // Rotate right
        yaw += rotationSpeed;
    if (glutKeyIsDown(GLUT_KEY_UP))    // Look up
        pitch += rotationSpeed;
    if (glutKeyIsDown(GLUT_KEY_DOWN))  // Look down
        pitch -= rotationSpeed;

    // Clamp pitch to avoid flipping
    if (pitch > 89.0f)
        pitch = 89.0f;
    if (pitch < -89.0f)
        pitch = -89.0f;

    // Update cameraFront vector based on yaw and pitch
    vec3 front;
    front.x = cos(radians(yaw)) * cos(radians(pitch));
    front.y = sin(radians(pitch));
    front.z = sin(radians(yaw)) * cos(radians(pitch));
    cameraFront = normalize(front);
}

void display(void)
{
    moveCamera();

    // --- Common matrices ---
    mat4 modelToWorld = IdentityMatrix();
    mat4 worldToView = lookAt(
        cameraPos.x, cameraPos.y, cameraPos.z,
        cameraPos.x + cameraFront.x, cameraPos.y + cameraFront.y, cameraPos.z + cameraFront.z,
        cameraUp.x, cameraUp.y, cameraUp.z);
    modelToWorld = IdentityMatrix(); 
    mat4 trans,total; 

    useFBO(fbo3, 0L, 0L);
    glViewport(0, 0, initWidth, initHeight);
    glClearColor(0.0, 0.0, 0.0, 1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);


    glUseProgram(program_sky);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);

    glActiveTexture(GL_TEXTURE4);
    glBindTexture(GL_TEXTURE_2D, skyTex);

    glUniformMatrix4fv(glGetUniformLocation(program_sky, "view"),
                       1, GL_TRUE, worldToView.m);

    trans = T(cameraPos.x, cameraPos.y, cameraPos.z);
    glUniformMatrix4fv(glGetUniformLocation(program_sky, "total"),
                       1, GL_TRUE, trans.m);

    DrawModel(sky, program_sky, "in_Position", "in_Normal", "inTexCoord");

    glActiveTexture(GL_TEXTURE0);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glUseProgram(program);

    total = worldToView * modelToWorld;

    // ===========================================
    // PASS 1: render lighting into fboLight (phong)
    // ===========================================
    useFBO(fbo1, 0L, 0L);
    glViewport(0, 0, initWidth, initHeight);
    glClearColor(0.0, 0.0, 0.0, 1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glUseProgram(phongshader);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    
    mat4 trans2 = T(0,0,0);
    glUniformMatrix4fv(glGetUniformLocation(phongshader, "projectionMatrix"), 1, GL_TRUE, projectionMatrix.m);
    glUniformMatrix4fv(glGetUniformLocation(phongshader, "view"), 1, GL_TRUE, worldToView.m);
    glUniformMatrix4fv(glGetUniformLocation(phongshader, "total"), 1, GL_TRUE, trans2.m);

    glUniform3fv(glGetUniformLocation(phongshader, "lightSourcesDirPosArr"), 4, &lightSourcesDirectionsPositions[0].x);
    glUniform3fv(glGetUniformLocation(phongshader, "lightSourcesColorArr"), 4, &lightSourcesColorsArr[0].x);

    glUniform1iv(glGetUniformLocation(phongshader, "isDirectional"), 4, isDirectional);
    glUniform3fv(glGetUniformLocation(phongshader, "CamDir"), 1, &cameraPos.x);

    glUniform1f(glGetUniformLocation(phongshader, "specularExponent"), specularExponent[2]);


    DrawModel(terrainModel, phongshader, "in_Position", "in_Normal", NULL);

    // ===========================================
    // PASS 2: render albedo into fboAlbedo (terrain shader)
    // ===========================================
    useFBO(fbo2, 0L, 0L);
    glViewport(0, 0, initWidth, initHeight);
    glClearColor(0.0, 0.0, 0.0, 1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glUseProgram(program); // terrain shader
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);

    glUniformMatrix4fv(glGetUniformLocation(program, "projMatrix"), 1, GL_TRUE, projectionMatrix.m);
    glUniformMatrix4fv(glGetUniformLocation(program, "mdlMatrix"), 1, GL_TRUE, total.m);

    // set uUp and uLightDir, same as before
    vec4 up4 = worldToView * vec4(0.0f, 1.0f, 0.0f, 0.0f);
    vec3 uUpView = Normalize(SetVector(up4.x, up4.y, up4.z));
    glUniform3f(glGetUniformLocation(program, "uUp"), uUpView.x, uUpView.y, uUpView.z);
    glUniform3f(glGetUniformLocation(program, "uLightDir"), 0.4f, 1.0f, 0.3f);

    // bind terrain textures for terrain.frag (sand/rock/grass/snow)
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, tex1);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, tex2);
    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D, tex3);

    DrawModel(terrainModel, program, "inPosition", "inNormal", "inTexCoord");

    // ===========================================
    // PASS 3: merge pass to default framebuffer
    // ===========================================
    useFBO(0L, 0L, 0L); // back to screen, no automatic texture binding
    glViewport(0, 0, initWidth, initHeight);
    glClearColor(0.0, 0.0, 0.0, 1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glUseProgram(mergeshader);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);

    // Bind FBO textures:
    //  unit 0 -> albedo
    //  unit 1 -> light
    //  unit 2 -> sky
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, fbo1->texid);    // albedoTex

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, fbo2->texid);    // lightTex

    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, fbo3->texid);  // skyTex

    DrawModel(squareModel, mergeshader, "in_Position", NULL, "in_TexCoord");

    // GUI (SimpleGUI) on top
    sgDraw();

    glutSwapBuffers();
   }

void mouse(int button, int state, int x, int y)
{
    sgMouse(state, x, y);;
    
    
    glutPostRedisplay();
}

void drag(int x, int y)
{
    sgMouseDrag(x, y);
    glutPostRedisplay();
}

void Reshape(int h, int v)
{
	glViewport(0, 0, h, v);
	gWidth = h;
	gHeight = v;
}

// Example of user controllable parameter
float someValue = 0.0;

void Key(unsigned char key,
         __attribute__((unused)) int x,
         __attribute__((unused)) int y)
{
    switch (key)
    {
        case '+':
            RebuildTerrain();
            break;

        case '-':
        {
            // New block braces here!
            uint32_t s = (uint32_t)glutGet(GLUT_ELAPSED_TIME);
            s ^= (uint32_t)rand();
            s ^= (s << 13);
            s ^= (s >> 17);
            s ^= (s << 5);
            seed = s;
            RebuildTerrain();
            break;
        }
        case 'r':
        {
            int iterations = 100;   /* tweak for more/less erosion */
            int iter;
            for (iter = 0; iter < iterations; ++iter)
                ThermalErosionStep(&gHeightField);

            HeightFieldToTexture(&gHeightField, &ttex);

            /* rebuild mesh from updated texture */
            if (terrainModel)
            {
                /* if you have a DeleteModel(terrainModel); call it here */
                terrainModel = NULL;
            }
            {
                int stride = 4;
                terrainModel = GenerateTerrainWithStride(&ttex, stride);
            }

            glutPostRedisplay();
            break;
        }
        case 'l':
        {
            MeteorCrash();
            break;
        }

        case 0x1b:  // Escape
            exit(0);
            break;
    }
}
int main(int argc, char **argv)
{
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_DEPTH);
    glutInitContextVersion(3, 2);
    glutInitWindowSize(initWidth, initHeight);
    glutCreateWindow("TGA Heightmap Terrain");

    glutDisplayFunc(display);
   
    glutRepeatingTimer(20); // Should match the screen synch
    glutReshapeFunc(Reshape);
    glutKeyboardFunc(Key);
    glutMouseFunc(mouse);
    glutMotionFunc(drag);

    init();
    glutMainLoop();
    return 0;
}

