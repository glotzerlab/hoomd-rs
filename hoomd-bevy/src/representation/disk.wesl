import bevy_sprite_render::mesh2d::{
    functions as mesh_functions,
    vertex_input::{Vertex, decompress_vertex},
};

// webgl2 does not support storage buffers. Use a uniform buffer of fixed size instead.

struct DiskMaterial {
    outline_color: vec4<f32>,
    outline_width: f32,
    texture_scale: f32,
    @if(WEBGL2)
    n_background_colors: u32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> disk_material: DiskMaterial;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var image_color_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var image_color_sampler: sampler;
@if(WEBGL2)
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var<uniform> background_colors: array<vec4<f32>, 1024>;
@else
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var<storage, read> background_colors: array<vec4<f32>>;

// Modify the mesh2d vertex shader to look up a per instance background color.

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) background_color: vec4<f32>,
}

///// Vertex shader

@vertex
fn vertex(input_vertex: Vertex) -> VertexOutput {
    let vertex = decompress_vertex(input_vertex, input_vertex.instance_index);
    var out: VertexOutput;

    out.uv = vertex.uv;

    var world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    out.world_position = mesh_functions::mesh2d_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex.position, 1.0)
    );
    out.position = mesh_functions::mesh2d_position_world_to_clip(out.world_position);

    let tag = mesh_functions::get_tag(vertex.instance_index);
    @if(WEBGL2)
    let n_background_colors = disk_material.n_background_colors;
    @else
    let n_background_colors = arrayLength(&background_colors);
    out.background_color = background_colors[tag % n_background_colors];
    return out;
}

///// Fragment shader

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let texture_scale = disk_material.texture_scale;
    let outline_color = disk_material.outline_color;
    let outline_width = disk_material.outline_width;
    let background_color = in.background_color;

    let r = distance(in.uv, vec2<f32>(0.5));

    let radius = 0.5;

    if r > radius {
        discard;
    }

    // Sample the scaled texture.
    let scaled_uv = in.uv * texture_scale - vec2<f32>(texture_scale) / 2.0 + vec2<f32>(0.5);
    let image_color = textureSample(image_color_texture,
                                    image_color_sampler,
                                    scaled_uv);
    // Blend the texture with the background.
    var color = image_color * background_color;

    // Fill with the background color outside the scaled texture.
    var texture_valid = true;
    if scaled_uv.r < 0 || scaled_uv.r > 1 {
        color = background_color;
    }
    if scaled_uv.g < 0 || scaled_uv.g > 1 {
        color = background_color;
    }

    return select(outline_color, vec4<f32>(color.rgb, 1.0), r <= radius - outline_width);
}
