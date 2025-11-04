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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define radians(deg) ((deg) * (M_PI / 180.0f))

// --------------------- Tweakables ---------------------
static const float HEIGHT_SCALE = 100.0f;   // world units for height = 1.0
static const float CELL_SIZE_X    = 1.0f;
static const float CELL_SIZE_Z    = 1.0f;    // world distance between adjacent height samples
static const char* HEIGHTMAP_TGA = "noiseTexture2.tga"; // your Perlin TGA
static const char* DIFFUSE_TGA   = "maskros512.tga"; // any color texture to visualize UVs

// --------------------- Globals ------------------------
mat4 projectionMatrix;
GLuint program = 0;
GLuint texDiffuse = 0;

Model* terrainModel = NULL;
TextureData ttex; // heightmap data

vec3 cameraPos = {0.0f, 5.0f, 8.0f};  // Camera's position
vec3 cameraFront = {0.0f, 0.0f, -1.0f}; // Direction camera is facing
vec3 cameraUp = {0.0f, 1.0f, 0.0f}; // Up direction

float yaw = -90.0f; // Left/right rotation
float pitch = 0.0f; // Up/down rotation
float cameraSpeed = 5.0f;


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
static Model* GenerateTerrain(TextureData* tex)
{
    const int W = tex->width;
    const int H = tex->height;

    const int vertexCount   = W * H;
    const int triangleCount = (W - 1) * (H - 1) * 2;
    const int indexCount    = triangleCount * 3;

    vec3* positions = (vec3*)malloc(sizeof(vec3) * vertexCount);
    vec3* normals   = (vec3*)malloc(sizeof(vec3) * vertexCount);
    vec2* uvs       = (vec2*)malloc(sizeof(vec2) * vertexCount);
    GLuint* indices = (GLuint*)malloc(sizeof(GLuint) * indexCount);

    if (!positions || !normals || !uvs || !indices)
    {
        fprintf(stderr, "Out of memory\n"); exit(1);
    }

    // Center the grid around origin in XZ
    const float originX = -0.5f * (W - 1) * CELL_SIZE_X;
    const float originZ = -0.5f * (H - 1) * CELL_SIZE_Z;

    // Build positions + UVs
    for (int z = 0; z < H; ++z)
    {
        for (int x = 0; x < W; ++x)
        {
            const int i = x + z * W;
            float h = sampleHeight(tex, x, z) * HEIGHT_SCALE;

            positions[i].x = originX + x * CELL_SIZE_X;
            positions[i].y = h;
            positions[i].z = originZ + z * CELL_SIZE_Z;

            // normalized UVs (0..1); change scaling to tile textures if you like
            uvs[i].x = (float)x / (float)(W - 1);
            uvs[i].y = (float)z / (float)(H - 1);
        }
    }

    // Compute normals by central differences
    // dh/dx ~ (h(x+1,z) - h(x-1,z)) / (2*CELL_SIZE)
    // dh/dz ~ (h(x,z+1) - h(x,z-1)) / (2*CELL_SIZE)
    for (int z = 0; z < H; ++z)
    {
        for (int x = 0; x < W; ++x)
        {
            float hL = sampleHeight(tex, x-1, z) * HEIGHT_SCALE;
            float hR = sampleHeight(tex, x+1, z) * HEIGHT_SCALE;
            float hD = sampleHeight(tex, x, z-1) * HEIGHT_SCALE;
            float hU = sampleHeight(tex, x, z+1) * HEIGHT_SCALE;

            float dhdx = (hR - hL) / (2.0f * CELL_SIZE_X);
            float dhdz = (hU - hD) / (2.0f * CELL_SIZE_Z);

            // The surface can be represented by y = h(x,z); a normal is cross(d/dx, d/dz)
            vec3 n = SetVector(-dhdx, 1.0f, -dhdz);
            n = Normalize(n);
            normals[x + z * W] = n;
        }
    }

    // Build indices (two triangles per cell)
    int k = 0;
    for (int z = 0; z < H - 1; ++z)
    {
        for (int x = 0; x < W - 1; ++x)
        {
            int v0 =  x    +  z    * W;
            int v1 = (x+1) +  z    * W;
            int v2 =  x    + (z+1) * W;
            int v3 = (x+1) + (z+1) * W;

            // triangle 1: v0, v2, v1
            indices[k++] = v0; indices[k++] = v2; indices[k++] = v1;
            // triangle 2: v1, v2, v3
            indices[k++] = v1; indices[k++] = v2; indices[k++] = v3;
        }
    }

    // Upload to GPU
    Model* model = LoadDataToModel(
        positions,
        normals,
        uvs,
        NULL,
        indices,
        vertexCount,
        indexCount);

    free(positions); free(normals); free(uvs); free(indices);
    return model;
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
    glUseProgram(program);
    printError("init shader");
    glUniformMatrix4fv(glGetUniformLocation(program, "projMatrix"), 1, GL_TRUE, projectionMatrix.m);
    glUniform1i(glGetUniformLocation(program, "tex"), 0); // texture unit 0

    // Optional diffuse texture (for color); not required for height
    LoadTGATextureSimple(DIFFUSE_TGA, &texDiffuse);

    // Heightmap
    if (!LoadTGATextureData(HEIGHTMAP_TGA, &ttex))
    {
        fprintf(stderr, "Failed to load %s\n", HEIGHTMAP_TGA);
        exit(1);
    }
    printf("Heightmap: %dx%d, bpp=%d\n", ttex.width, ttex.height, ttex.bpp);

    // Build terrain from heightmap
    terrainModel = GenerateTerrain(&ttex);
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
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    mat4 total, modelToWorld, worldToView;
    glUseProgram(program);

    // Camera
    vec3 cam = vec3(0, 5, 8);
	vec3 lookAtPoint = vec3(2, 0, 2);
	worldToView = lookAt(cameraPos.x, cameraPos.y, cameraPos.z,
                         cameraPos.x + cameraFront.x, cameraPos.y + cameraFront.y, cameraPos.z + cameraFront.z,
                         cameraUp.x, cameraUp.y, cameraUp.z);
	modelToWorld = IdentityMatrix();
	total = worldToView * modelToWorld;
	glUniformMatrix4fv(glGetUniformLocation(program, "mdlMatrix"), 1, GL_TRUE, total.m);

    // Light slightly tilted
    glUniform3f(glGetUniformLocation(program, "uLightDir"), 0.4f, 1.0f, 0.3f);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texDiffuse);

    DrawModel(terrainModel, program, "inPosition", "inNormal", "inTexCoord");

    glutSwapBuffers();
}

void mouse(int x, int y) { (void)x; (void)y; }

int main(int argc, char **argv)
{
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_DEPTH);
    glutInitContextVersion(3, 2);
    glutInitWindowSize(900, 700);
    glutCreateWindow("TGA Heightmap Terrain");
    glutDisplayFunc(display);
    init();
    glutRepeatingTimer(20);
    glutPassiveMotionFunc(mouse);
    glutMainLoop();
    return 0;
}
