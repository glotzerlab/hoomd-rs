use hoomd_bevy::{
    AdvanceSet, HIGHLIGHT_COLOR, HoomdBevyPlugin, InitialCamera, MUTED_COLOR,
    Settings,
    representation::{RectangularBoundary, disk},
};

use anyhow::Context;
use bevy::prelude::{
    App, Children, Commands, Entity, IntoScheduleConfigs, IntoSystem, Query,
    Res, Single, Startup, Transform, Update, Vec3, With, default,
    resource_changed,
};
use bevy_egui::EguiPlugin;

use super::{SiteType, TypeDependentInteractions};

/// Mark the circle representation type.
struct A;

/// Mark the top patch representation type.
struct B;

/// Mark the ghost representation type.
struct Ghost;

pub(crate) fn main() -> anyhow::Result<()> {
    let simulation = TypeDependentInteractions::new()
        .context("failed to setup simulation")?;

    let l =
        simulation.microstate.boundary().shape().edge_lengths[1].get() as f32;
    let hoomd_bevy_plugin = HoomdBevyPlugin {
        initial_settings: Settings {
            camera: InitialCamera::Orthographic2d(l + 2.0),
            ..default()
        },
        simulation,
    };

    let mut app = App::new();
    hoomd_bevy::add_default_plugins(&mut app);
    app.add_plugins(EguiPlugin::default());
    hoomd_bevy_plugin.build(&mut app);

    app.add_systems(
        Startup,
        (|| disk::MaterialParameters::default()).pipe(disk::Disk::<A>::setup),
    );
    app.add_systems(
        Startup,
        (|| disk::MaterialParameters {
            background_color: HIGHLIGHT_COLOR.into(),
            ..default()
        })
        .pipe(disk::Disk::<B>::setup),
    );
    app.add_systems(
        Startup,
        (|| disk::MaterialParameters {
            background_color: MUTED_COLOR.into(),
            ..default()
        })
        .pipe(disk::Disk::<Ghost>::setup),
    );
    app.add_systems(
        Startup,
        (move || RectangularBoundary {
            width: l,
            height: l,
            ..default()
        })
        .pipe(RectangularBoundary::setup),
    );
    app.add_systems(
        Update,
        (sync_a_sites, sync_b_sites, sync_ghosts, sync_boundary)
            .run_if(resource_changed::<TypeDependentInteractions>)
            .after(AdvanceSet),
    );

    app.run();

    Ok(())
}

/// Copy the current positions of simulation sites to bevy entities.
fn sync_a_sites(
    mut commands: Commands,
    site_representation: Res<disk::Representation<A>>,
    site_query: Query<(Entity, &mut Transform), With<disk::Disk<A>>>,
    simulation: Res<TypeDependentInteractions>,
) {
    let sites = simulation.microstate.sites();
    disk::Disk::sync(
        &mut commands,
        site_representation,
        site_query,
        sites
            .iter()
            .filter(|s| s.properties.site_type == SiteType::A)
            .map(|site| {
                (
                    Vec3::new(
                        site.properties.position[0] as f32,
                        site.properties.position[1] as f32,
                        0.0,
                    ),
                    1.0_f32,
                )
            }),
    );
}

/// Copy the current positions of simulation sites to bevy entities.
fn sync_b_sites(
    mut commands: Commands,
    site_representation: Res<disk::Representation<B>>,
    site_query: Query<(Entity, &mut Transform), With<disk::Disk<B>>>,
    simulation: Res<TypeDependentInteractions>,
) {
    let sites = simulation.microstate.sites();
    disk::Disk::sync(
        &mut commands,
        site_representation,
        site_query,
        sites
            .iter()
            .filter(|s| s.properties.site_type == SiteType::B)
            .map(|site| {
                (
                    Vec3::new(
                        site.properties.position[0] as f32,
                        site.properties.position[1] as f32,
                        0.0,
                    ),
                    1.0_f32,
                )
            }),
    );
}

/// Copy the current positions of simulation ghosts to bevy entities.
fn sync_ghosts(
    mut commands: Commands,
    ghost_representation: Res<disk::Representation<Ghost>>,
    ghost_query: Query<(Entity, &mut Transform), With<disk::Disk<Ghost>>>,
    simulation: Res<TypeDependentInteractions>,
) {
    let ghosts = simulation.microstate.ghosts();
    disk::Disk::sync(
        &mut commands,
        ghost_representation,
        ghost_query,
        ghosts.iter().map(|site| {
            (
                Vec3::new(
                    site.properties.position[0] as f32,
                    site.properties.position[1] as f32,
                    0.0,
                ),
                1.0_f32,
            )
        }),
    );
}

/// Draw the simulation boundary at its current size.
fn sync_boundary(
    entity_rectangle: Single<(Entity, &RectangularBoundary)>,
    children: Query<&Children>,
    transforms: Query<&mut Transform>,
    simulation: Res<TypeDependentInteractions>,
) {
    let l =
        simulation.microstate.boundary().shape().edge_lengths[1].get() as f32;
    RectangularBoundary::sync(entity_rectangle, children, transforms, l, l);
}
