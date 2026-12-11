//! Writes each view's depth into the [`MainTextureDepth`] of its main texture.

use crate::{
    core_3d::CORE_3D_DEPTH_FORMAT,
    prepass::{MainTextureDepth, ViewPrepassTextures},
    schedule::{Core3d, Core3dSystems},
    FullscreenShader,
};
use bevy_app::{App, Plugin};
use bevy_asset::{embedded_asset, load_embedded_asset, AssetServer, Handle};
use bevy_camera::{MainPassResolutionOverride, Viewport};
use bevy_ecs::prelude::*;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_resource::{
        binding_types::{texture_depth_2d, texture_depth_2d_multisampled},
        BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        CachedRenderPipelineId, CompareFunction, DepthStencilState, FragmentState,
        MultisampleState, PipelineCache, RenderPassDescriptor, RenderPipelineDescriptor,
        ShaderStages, SpecializedRenderPipeline, SpecializedRenderPipelines, StoreOp,
    },
    renderer::{RenderContext, ViewQuery},
    view::Msaa,
    Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::Shader;
use bevy_utils::default;

/// Writes the depth of each view that has a [`MainTextureDepth`] into it.
pub struct MainTextureDepthPlugin;

impl Plugin for MainTextureDepthPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "main_texture_depth.wesl");

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<SpecializedRenderPipelines<MainTextureDepthPipeline>>()
            .add_systems(RenderStartup, init_main_texture_depth_pipeline)
            .add_systems(
                Render,
                // `MainTextureDepth` is inserted in `PrepareResources`.
                prepare_main_texture_depth_pipelines.in_set(RenderSystems::PrepareBindGroups),
            )
            .add_systems(
                Core3d,
                write_main_texture_depth
                    .after(Core3dSystems::Prepass)
                    .before(Core3dSystems::MainPass),
            );
    }
}

/// The pipeline that writes a view's depth into its [`MainTextureDepth`].
#[derive(Component)]
pub struct MainTextureDepthPipelineId(CachedRenderPipelineId);

/// The pipeline layouts and shaders that write a view's depth into its [`MainTextureDepth`].
#[derive(Resource)]
pub struct MainTextureDepthPipeline {
    layout: BindGroupLayoutDescriptor,
    layout_msaa: BindGroupLayoutDescriptor,
    fullscreen_shader: FullscreenShader,
    fragment_shader: Handle<Shader>,
}

fn init_main_texture_depth_pipeline(
    mut commands: Commands,
    fullscreen_shader: Res<FullscreenShader>,
    asset_server: Res<AssetServer>,
) {
    commands.insert_resource(MainTextureDepthPipeline {
        layout: BindGroupLayoutDescriptor::new(
            "main_texture_depth_bind_group_layout",
            &BindGroupLayoutEntries::single(ShaderStages::FRAGMENT, texture_depth_2d()),
        ),
        layout_msaa: BindGroupLayoutDescriptor::new(
            "main_texture_depth_bind_group_layout_msaa",
            &BindGroupLayoutEntries::single(
                ShaderStages::FRAGMENT,
                texture_depth_2d_multisampled(),
            ),
        ),
        fullscreen_shader: fullscreen_shader.clone(),
        fragment_shader: load_embedded_asset!(asset_server.as_ref(), "main_texture_depth.wesl"),
    });
}

impl SpecializedRenderPipeline for MainTextureDepthPipeline {
    /// The sample count.
    type Key = u32;

    fn specialize(&self, samples: Self::Key) -> RenderPipelineDescriptor {
        let (layout, shader_defs) = if samples > 1 {
            (self.layout_msaa.clone(), vec!["MULTISAMPLED".into()])
        } else {
            (self.layout.clone(), vec![])
        };
        RenderPipelineDescriptor {
            label: Some("main_texture_depth_pipeline".into()),
            layout: vec![layout],
            vertex: self.fullscreen_shader.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: self.fragment_shader.clone(),
                shader_defs,
                targets: vec![],
                ..default()
            }),
            depth_stencil: Some(DepthStencilState {
                format: CORE_3D_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Always),
                stencil: default(),
                bias: default(),
            }),
            multisample: MultisampleState {
                count: samples,
                ..default()
            },
            ..default()
        }
    }
}

fn prepare_main_texture_depth_pipelines(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<MainTextureDepthPipeline>>,
    pipeline: Res<MainTextureDepthPipeline>,
    views: Query<(Entity, &Msaa), With<MainTextureDepth>>,
) {
    for (entity, msaa) in &views {
        let id = pipelines.specialize(&pipeline_cache, &pipeline, msaa.samples());
        commands
            .entity(entity)
            .insert(MainTextureDepthPipelineId(id));
    }
}

/// Writes the depth the view's prepass left in [`ViewPrepassTextures::depth`] into its
/// [`MainTextureDepth`], wherever the view drew something.
pub fn write_main_texture_depth(
    view: ViewQuery<(
        &ExtractedCamera,
        &ViewPrepassTextures,
        &MainTextureDepth,
        &MainTextureDepthPipelineId,
        &Msaa,
        Option<&MainPassResolutionOverride>,
    )>,
    pipeline: Res<MainTextureDepthPipeline>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let (camera, prepass_textures, main_texture_depth, pipeline_id, msaa, resolution_override) =
        view.into_inner();
    let (Some(render_pipeline), Some(depth_view)) = (
        pipeline_cache.get_render_pipeline(pipeline_id.0),
        prepass_textures.depth_only_view(),
    ) else {
        return;
    };

    let layout = if msaa.samples() > 1 {
        &pipeline.layout_msaa
    } else {
        &pipeline.layout
    };
    let bind_group = ctx.render_device().create_bind_group(
        "main_texture_depth_bind_group",
        &pipeline_cache.get_bind_group_layout(layout),
        &BindGroupEntries::single(depth_view),
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("main_texture_depth"),
        color_attachments: &[],
        depth_stencil_attachment: Some(main_texture_depth.0.get_attachment(StoreOp::Store)),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let pass_span = diagnostics.pass_span(&mut render_pass, "main_texture_depth");

    if let Some(viewport) = Viewport::from_viewport_and_override(
        camera.main_texture_viewport.as_ref(),
        resolution_override,
    ) {
        render_pass.set_camera_viewport(&viewport);
    }
    render_pass.set_render_pipeline(render_pipeline);
    render_pass.set_bind_group(0, &bind_group, &[]);
    render_pass.draw(0..3, 0..1);

    pass_span.end(&mut render_pass);
}
