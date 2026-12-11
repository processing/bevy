use super::{Dlss, DlssFeature, DlssRayReconstructionFeature, DlssSdk, DlssSuperResolutionFeature};
use bevy_camera::{Camera3d, CameraMainTextureUsages, MainPassResolutionOverride};
use bevy_core_pipeline::prepass::{DepthPrepass, MotionVectorPrepass};
use bevy_diagnostic::FrameCount;
use bevy_ecs::{
    component::Component,
    entity::Entity,
    query::{Has, With},
    system::{Commands, Query, Res},
};
use bevy_math::{UVec2, Vec2, Vec4Swizzles};
use bevy_render::{
    camera::{ExtractedCamera, ExtractedCameraMainTexture, MipBias, TemporalJitter},
    render_resource::TextureUsages,
    renderer::{RenderDevice, RenderQueue},
    view::{main_texture_key, ExtractedView, Msaa},
};
use dlss_wgpu::{DlssFeatureFlags, DlssPerfQualityMode};
use std::sync::{Arc, Mutex};

#[derive(Component)]
pub struct DlssRenderContext<F: DlssFeature> {
    pub context: Mutex<F::Context>,
    pub perf_quality_mode: DlssPerfQualityMode,
    pub feature_flags: DlssFeatureFlags,
}

pub fn prepare_dlss<F: DlssFeature>(
    mut query: Query<
        (
            Entity,
            &ExtractedView,
            &Dlss<F>,
            Option<&mut Camera3d>,
            &mut CameraMainTextureUsages,
            &mut TemporalJitter,
            &mut MipBias,
            Option<&mut DlssRenderContext<F>>,
        ),
        (
            With<TemporalJitter>,
            With<DepthPrepass>,
            With<MotionVectorPrepass>,
        ),
    >,
    dlss_sdk: Res<DlssSdk>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    frame_count: Res<FrameCount>,
    mut commands: Commands,
) {
    for (
        entity,
        view,
        dlss,
        camera_3d,
        mut main_texture_usages,
        mut temporal_jitter,
        mut mip_bias,
        mut dlss_context,
    ) in &mut query
    {
        main_texture_usages.0 |= TextureUsages::STORAGE_BINDING;

        if let Some(mut camera_3d) = camera_3d {
            let mut depth_texture_usages = TextureUsages::from(camera_3d.depth_texture_usages);
            depth_texture_usages |= TextureUsages::TEXTURE_BINDING;
            camera_3d.depth_texture_usages = depth_texture_usages.into();
        }

        let upscaled_resolution = view.viewport.zw();

        let dlss_feature_flags = DlssFeatureFlags::LowResolutionMotionVectors
            | DlssFeatureFlags::InvertedDepth
            | DlssFeatureFlags::HighDynamicRange
            | DlssFeatureFlags::AutoExposure; // TODO

        match dlss_context.as_deref_mut() {
            Some(dlss_context)
                if upscaled_resolution
                    == F::upscaled_resolution(&dlss_context.context.lock().unwrap())
                    && dlss.perf_quality_mode == dlss_context.perf_quality_mode
                    && dlss_feature_flags == dlss_context.feature_flags =>
            {
                let dlss_context = dlss_context.context.lock().unwrap();
                let render_resolution = F::render_resolution(&dlss_context);
                temporal_jitter.offset =
                    F::suggested_jitter(&dlss_context, frame_count.0, render_resolution);
            }
            _ => {
                let dlss_context = F::new_context(
                    upscaled_resolution,
                    dlss.perf_quality_mode,
                    dlss_feature_flags,
                    Arc::clone(&dlss_sdk.0),
                    &render_device,
                    &render_queue,
                )
                .expect("Failed to create DlssRenderContext");

                let render_resolution = F::render_resolution(&dlss_context);
                temporal_jitter.offset =
                    F::suggested_jitter(&dlss_context, frame_count.0, render_resolution);
                mip_bias.0 = F::suggested_mip_bias(&dlss_context, render_resolution);

                commands.entity(entity).insert((
                    DlssRenderContext::<F> {
                        context: Mutex::new(dlss_context),
                        perf_quality_mode: dlss.perf_quality_mode,
                        feature_flags: dlss_feature_flags,
                    },
                    MainPassResolutionOverride(render_resolution),
                ));
            }
        }
    }
}

/// Marks a [`MainPassResolutionOverride`] that [`share_dlss_render_resolution`] inserted.
#[derive(Component)]
pub struct SharedDlssRenderResolution;

/// Gives each view that renders into a DLSS view's main texture before it that view's
/// [`MainPassResolutionOverride`], jitter offset and mip bias, since DLSS upscales everything in
/// the texture. Removes the override again once the view no longer renders before a DLSS view.
pub fn share_dlss_render_resolution(
    mut commands: Commands,
    mut views: Query<(
        Entity,
        &ExtractedCamera,
        &ExtractedView,
        &Msaa,
        Option<&ExtractedCameraMainTexture>,
        Option<&MainPassResolutionOverride>,
        Option<&mut TemporalJitter>,
        Option<&mut MipBias>,
        Has<DlssRenderContext<DlssSuperResolutionFeature>>,
        Has<DlssRenderContext<DlssRayReconstructionFeature>>,
        Has<SharedDlssRenderResolution>,
    )>,
) {
    struct DlssView {
        sorted_camera_index: usize,
        render_resolution: UVec2,
        jitter: Vec2,
        mip_bias: Option<f32>,
    }

    let mut dlss_views = Vec::new();
    for (
        _,
        camera,
        view,
        msaa,
        main_texture,
        resolution_override,
        jitter,
        mip_bias,
        super_resolution,
        ray_reconstruction,
        _,
    ) in &views
    {
        if let (true, Some(resolution_override), Some(jitter)) = (
            super_resolution || ray_reconstruction,
            resolution_override,
            jitter,
        ) {
            dlss_views.push((
                main_texture_key(camera, view, *msaa, main_texture),
                DlssView {
                    sorted_camera_index: camera.sorted_camera_index,
                    render_resolution: resolution_override.0,
                    jitter: jitter.offset,
                    mip_bias: mip_bias.map(|mip_bias| mip_bias.0),
                },
            ));
        }
    }

    for (
        entity,
        camera,
        view,
        msaa,
        main_texture,
        _,
        jitter,
        mip_bias,
        super_resolution,
        ray_reconstruction,
        shared,
    ) in &mut views
    {
        if super_resolution || ray_reconstruction {
            continue;
        }
        let key = main_texture_key(camera, view, *msaa, main_texture);
        // Follow the last DLSS view on the texture, which is also the one whose jitter this view
        // inherits.
        let dlss_view = dlss_views
            .iter()
            .filter(|(dlss_key, dlss_view)| {
                *dlss_key == key && dlss_view.sorted_camera_index > camera.sorted_camera_index
            })
            .max_by_key(|(_, dlss_view)| dlss_view.sorted_camera_index);
        let Some((_, dlss_view)) = dlss_view else {
            if shared {
                commands
                    .entity(entity)
                    .remove::<(MainPassResolutionOverride, SharedDlssRenderResolution)>();
            }
            continue;
        };

        commands.entity(entity).insert((
            MainPassResolutionOverride(dlss_view.render_resolution),
            SharedDlssRenderResolution,
        ));
        if let Some(mut jitter) = jitter {
            jitter.offset = dlss_view.jitter;
        }
        match (mip_bias, dlss_view.mip_bias) {
            (Some(mut mip_bias), Some(dlss_mip_bias)) => mip_bias.0 = dlss_mip_bias,
            (None, Some(dlss_mip_bias)) => {
                commands.entity(entity).insert(MipBias(dlss_mip_bias));
            }
            _ => {}
        }
    }
}
