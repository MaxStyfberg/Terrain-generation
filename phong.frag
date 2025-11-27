#version 150
in vec3 Color;
out vec4 out_Color;
in vec3 fragment_position;
uniform vec3 lightSourcesDirPosArr[4];

uniform vec3 lightSourcesColorArr[4];

uniform float specularExponent;

uniform bool isDirectional[4];

uniform mat4 total, view;

uniform vec3 CamDir;
void main(void)
{
    vec3 diffuse;
    vec3 spec;
    vec3 result;
    vec3 normal = normalize(Color);
    vec3 reflective;
    vec3 total2= vec3(0,0,0);
    vec3 direction;
    vec3 transform;
    vec3 camDir = mat3(view)*CamDir;
    for(int i = 0; i<1; i++){
        
        transform = vec3(view*vec4(lightSourcesDirPosArr[i],1.0));
        if(isDirectional[i]){
   
            direction = normalize(mat3(view)*lightSourcesDirPosArr[i]);
        }
        else{
            direction = normalize(transform-fragment_position);
        }
        float theta = max(dot(direction,normal),0.0);
        diffuse = 0.9*lightSourcesColorArr[i]*theta;

        reflective = reflect(-direction,normal);
        vec3 viewDirection = normalize(camDir-fragment_position);

        float fi = max(dot(reflective, normalize(viewDirection)),0.0);
        spec = 0.8*lightSourcesColorArr[i]*pow(fi,specularExponent);
            
        result = diffuse+spec;
        total2+= result;

    }
    vec3 lit = clamp(total2, 0.0, 1.0);
    out_Color = vec4(lit, 1.0);
}
