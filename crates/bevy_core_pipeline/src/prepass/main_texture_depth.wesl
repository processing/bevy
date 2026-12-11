import package::fullscreen_vertex_shader::FullscreenVertexOutput;

@if(MULTISAMPLED)
@group(0) @binding(0) var depth: texture_depth_multisampled_2d;
@else
@group(0) @binding(0) var depth: texture_depth_2d;

/// Writes the view's prepass depth wherever it isn't 0, the reversed-Z clear value, so the view
/// covers what earlier views on the main texture drew.
@fragment
fn fragment(
    @if(MULTISAMPLED)
        @builtin(sample_index) sample_index: u32,
    in: FullscreenVertexOutput
) -> @builtin(frag_depth) f32 {
@if(MULTISAMPLED)
    let view_depth = textureLoad(depth, vec2<i32>(in.position.xy), i32(sample_index));
@else
    let view_depth = textureLoad(depth, vec2<i32>(in.position.xy), 0);

    if view_depth == 0.0 {
        discard;
    }
    return view_depth;
}
