#version 150

in vec2 outTexCoord;
out vec4 outColor;

uniform sampler2D albedoTex; // fbo2
uniform sampler2D lightTex;  // fbo1
uniform sampler2D skyTex;    // fbo3

void main()
{
    vec2 uv = outTexCoord;

    vec3 albedo = texture(albedoTex, uv).rgb;
    vec3 light  = texture(lightTex,  uv).rgb;
    vec3 sky    = texture(skyTex,    uv).rgb;

    // Add a small ambient term so backsides aren't pitch-black
    vec3 ambient = vec3(0.2);

    // Proper shading: albedo * (ambient + diffuse/spec from lightTex)
    vec3 terrain = albedo * (ambient + light);

    // Mask based on ALBEDO only, not shaded color
    float mask = step(0.001, length(albedo));

    vec3 finalColor = mix(sky, terrain, mask);
    outColor = vec4(finalColor, 1.0);
}
