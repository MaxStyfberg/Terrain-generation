#version 150

in vec3 in_Position;
in vec3 in_Normal;
out vec3 Color;
out vec3 fragment_position;
uniform mat4 total, view;
uniform mat4 projectionMatrix;


void main(void)
{
    mat3 normalMatrix = transpose(inverse(mat3(view*total)));
	Color = normalMatrix*in_Normal;
    vec4 viewpos = view*total*vec4(in_Position,1.0);
    fragment_position = viewpos.xyz;
	gl_Position = projectionMatrix*view*total*vec4(in_Position, 1.0);
}

