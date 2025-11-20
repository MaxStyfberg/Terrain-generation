#version 150
in vec3 Color;
out vec4 out_Color;
in vec2 TexCoord;
uniform sampler2D skyTex;

void main(void)
{
	out_Color = texture(skyTex, TexCoord);
}
