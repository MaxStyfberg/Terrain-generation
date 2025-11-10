#version 150
in vec3 inPosition;
in vec3 inNormal;
in vec2 inTexCoord;

uniform mat4 projMatrix;
uniform mat4 mdlMatrix;   // view * model in this setup

out vec3 vN;
out vec2 vUV;
out float height;

void main()
{
    vUV = inTexCoord;

    // Transform the normal into view space (ok since mdlMatrix = view * model)
    mat3 nmat = mat3(mdlMatrix);
    vN = normalize(nmat * inNormal);
    height = inPosition.y;

    gl_Position = projMatrix * mdlMatrix * vec4(inPosition, 1.0);
}
