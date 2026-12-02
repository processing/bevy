---
title: "`AlphaMode::Mask`, `AlphaMode2d::Mask` and `SpriteAlphaMode::Mask` replaced by a separate alpha cutoff"
pull_requests: []
---

`AlphaMode::Mask(f32)` has been removed. Discarding fragments below an alpha threshold is now a setting of its own, the alpha cutoff, which combines with any `AlphaMode`. Previously masking and blending were mutually exclusive, because both were variants of the same enum.

For `StandardMaterial`, set the new `alpha_cutoff` field and leave `alpha_mode` opaque:

```rust
// Before
StandardMaterial {
    alpha_mode: AlphaMode::Mask(0.5),
    ..default()
}

// After
StandardMaterial {
    alpha_cutoff: Some(0.5),
    ..default()
}
```

A cutoff can now be used with a blending mode too. Fragments below the cutoff are discarded and the rest are blended:

```rust
StandardMaterial {
    alpha_mode: AlphaMode::Blend,
    alpha_cutoff: Some(0.5),
    ..default()
}
```

Other changes:

- Custom materials that returned `AlphaMode::Mask` from `Material::alpha_mode` should return the cutoff from the new `Material::alpha_cutoff` method instead.
- `MaterialProperties` has a new `alpha_cutoff` field, and `alpha_mode_pipeline_key` takes the cutoff as an argument.
- `GltfMaterial` has a new `alpha_cutoff` field. glTF materials with the `MASK` alpha mode load as `AlphaMode::Opaque` with a cutoff.
- Code that matched on `AlphaMode::Mask(_)` should check the material's cutoff instead.
- In shaders, `STANDARD_MATERIAL_FLAGS_ALPHA_MODE_MASK` is gone; test `STANDARD_MATERIAL_FLAGS_ALPHA_CUTOFF_BIT` instead.
- A blended material with a cutoff casts shadows from the fragments above its cutoff.
- `StandardMaterialFlags::ALPHA_MODE_MASK` is gone; `StandardMaterialFlags::ALPHA_CUTOFF` marks a material with a cutoff. A shader that builds material flags by hand with the old mask value (`1u << 29u`) now selects no alpha mode and discards nothing.
- `MaterialExtension` has a new `alpha_cutoff` function. An extension that returned `Some(AlphaMode::Mask(..))` from `alpha_mode` should return the cutoff from it instead.
- The new `alpha_mode_render_phase_type` function returns the phase for an alpha mode and cutoff.
- With `AlphaMode::AlphaToCoverage`, an explicit cutoff is the alpha at which coverage is one half, the threshold of the fallback used without MSAA, and the shadow threshold. Without one these stay at 0.5 and 0.05.
- `AlphaMode` now implements `Eq` and `Hash`.

The same applies in 2D. `AlphaMode2d::Mask(f32)` and `SpriteAlphaMode::Mask(f32)` have been removed:

- `ColorMaterial` has a new `alpha_cutoff` field. Replace `alpha_mode: AlphaMode2d::Mask(0.5)` with `alpha_mode: AlphaMode2d::Opaque` and `alpha_cutoff: Some(0.5)`.
- `Sprite` has a new `alpha_cutoff` field. Replace `alpha_mode: SpriteAlphaMode::Mask(0.5)` with `alpha_mode: SpriteAlphaMode::Opaque` and `alpha_cutoff: Some(0.5)`.
- Custom 2D materials that returned `AlphaMode2d::Mask` from `Material2d::alpha_mode` should return the cutoff from the new `Material2d::alpha_cutoff` method instead.
- `MaterialExtension2d` has a new `alpha_cutoff` method, for extensions that returned `Some(AlphaMode2d::Mask(..))` from `alpha_mode`.
- `SpriteMeshMaterial` has a new `alpha_cutoff` field.
- `TilemapChunk` has no cutoff: its shader never read one. Replace `AlphaMode2d::Mask(..)` there with `AlphaMode2d::Opaque`.
- `ColorMaterialFlags::ALPHA_MODE_MASK` and `SpriteMeshMaterialFlags::ALPHA_MODE_MASK` are gone, replaced by `ALPHA_CUTOFF` on each. In shaders, `COLOR_MATERIAL_FLAGS_ALPHA_MODE_MASK` and `SPRITE_MATERIAL_FLAGS_ALPHA_MODE_MASK` are replaced by `COLOR_MATERIAL_FLAGS_ALPHA_CUTOFF_BIT` and `SPRITE_MATERIAL_FLAGS_ALPHA_CUTOFF`.
- `alpha_mode_pipeline_key_2d` takes the cutoff as an argument.
- `AlphaMode2d` and `SpriteAlphaMode` now implement `Eq` and `Hash`.
