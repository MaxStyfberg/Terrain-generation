#version 150
in vec3 vN;
in vec2 vUV;

out vec4 outColor;

uniform sampler2D tex;  // diffuse / debug texture
uniform vec3 uLightDir; // should be in view space to match vN

void main()
{
    vec3 N = normalize(vN);
    float ndl = max(dot(N, normalize(uLightDir)), 0.0);

    // Use the bound texture for some color variation (optional)
    vec3 albedo = texture(tex, vUV).rgb;

    // Mix in a base terrain tint; tweak to taste
    vec3 base = mix(vec3(0.25, 0.35, 0.20), albedo, 0.5);
    vec3 color = base * (0.15 + 0.85 * ndl);

    outColor = vec4(color, 1.0);
}
