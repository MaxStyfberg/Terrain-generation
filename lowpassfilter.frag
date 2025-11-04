// Post-processing adding Laplace on top of the image

#version 150

in vec2 outTexCoord;
uniform sampler2D texUnit;
out vec4 out_Color;

const float kernel[5] = float[5](1.0, 4.0, 6.0, 4.0, 1.0);
const float kernel_offset[5] = float[5](-2.0, -1.0 ,0.0, 1.0, 2.0);
float offset = 1/800.0;

vec4 lowpass(sampler2D texUnit, vec2 texCoord){
    vec4 color = vec4(0,0,0,0);

    for(int y = 0; y<5;y++){
        for(int x = 0; x<5; x++){
            float kernel_factor = kernel[x]*kernel[y];
            float offset_x = kernel_offset[x] * offset;
            float offset_y = kernel_offset[y] * offset;

            color += kernel_factor * texture(texUnit, vec2(texCoord.x + offset_x, texCoord.y + offset_y));
        }
    }
    return color/256.0;
}
void main(void)
{
 out_Color = lowpass(texUnit, outTexCoord);

}
