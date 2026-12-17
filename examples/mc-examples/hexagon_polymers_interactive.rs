use bevy::prelude::*;
use bevy_egui::EguiPlugin;
use hoomd_bevy::{
    AdvanceSet, HoomdBevyPlugin, InitialCamera, MUTED_COLOR, Settings,
    representation::RectangularBoundary,
};
use itertools::{EitherOrBoth, Itertools};

use super::{CELLS_PER_SIDE, CHAIN_LENGTH, HexagonPolymers};

#[derive(Component)]
struct HexagonMesh;

#[derive(Resource)]
struct HexagonAssets {
    mesh: Handle<Mesh>,
    chain_materials: Vec<Handle<ColorMaterial>>,
    ghost_material: Handle<ColorMaterial>,
}

pub(crate) fn main() -> anyhow::Result<()> {
    let simulation = HexagonPolymers::new()?;
    let [width, height] = simulation
        .microstate
        .boundary()
        .shape()
        .edge_lengths
        .map(|length| length.get() as f32);
    let plugin = HoomdBevyPlugin {
        initial_settings: Settings {
            camera: InitialCamera::Orthographic2d(height + 2.0),
            ..default()
        },
        simulation,
    };

    let mut app = App::new();
    hoomd_bevy::add_default_plugins(&mut app);
    app.add_plugins(EguiPlugin::default());
    plugin.build(&mut app);
    app.add_systems(
        Startup,
        (
            setup_hexagons,
            (move || RectangularBoundary {
                width,
                height,
                ..default()
            })
            .pipe(RectangularBoundary::setup),
        ),
    );
    app.add_systems(
        Update,
        (sync_hexagons, sync_boundary)
            .run_if(resource_changed::<HexagonPolymers>)
            .after(AdvanceSet),
    );
    app.run();
    Ok(())
}

fn sync_boundary(
    rectangle: Single<(Entity, &RectangularBoundary)>,
    children: Query<&Children>,
    transforms: Query<&mut Transform>,
    simulation: Res<HexagonPolymers>,
) {
    let [width, height] = simulation
        .microstate
        .boundary()
        .shape()
        .edge_lengths
        .map(|length| length.get() as f32);
    RectangularBoundary::sync(rectangle, children, transforms, width, height);
}

fn setup_hexagons(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
) {
    let polygon = hoomd_geometry::shape::ConvexPolygon::regular(6);
    let mesh = ConvexPolygon::new(
        polygon
            .vertices()
            .iter()
            .map(|v| Vec2::new(v[0] as f32, v[1] as f32)),
    )
    .expect("a regular hexagon is convex");
    let chain_materials = (0..CELLS_PER_SIDE.pow(2))
        .map(|chain| {
            let hue = (chain as f32 * 137.508) % 360.0;
            materials
                .add(ColorMaterial::from_color(Color::oklch(0.75, 0.1246, hue)))
        })
        .collect();
    commands.insert_resource(HexagonAssets {
        mesh: meshes.add(mesh.mesh().build()),
        chain_materials,
        ghost_material: materials.add(ColorMaterial::from_color(MUTED_COLOR)),
    });
}

fn sync_hexagons(
    mut commands: Commands,
    assets: Res<HexagonAssets>,
    mut query: Query<
        (Entity, &mut Transform, &mut MeshMaterial2d<ColorMaterial>),
        With<HexagonMesh>,
    >,
    simulation: Res<HexagonPolymers>,
) {
    let sites = simulation.microstate.sites().iter().map(|site| {
        (
            site,
            0.0,
            &assets.chain_materials[site.site_tag / CHAIN_LENGTH],
        )
    });
    let ghosts = simulation
        .microstate
        .ghosts()
        .iter()
        .map(|site| (site, -0.1, &assets.ghost_material));
    let hexagons = sites.chain(ghosts).map(|(site, z, material)| {
        let [x, y] = site.properties.position.coordinates;
        let transform = Transform::from_xyz(x as f32, y as f32, z)
            .with_rotation(Quat::from_rotation_z(
                site.properties.orientation.theta as f32,
            ));
        (transform, material)
    });

    for item in query.iter_mut().zip_longest(hexagons) {
        match item {
            EitherOrBoth::Both(
                (_, mut transform, mut material),
                (next_transform, next_material),
            ) => {
                *transform = next_transform;
                if &material.0 != next_material {
                    material.0 = next_material.clone();
                }
            }
            EitherOrBoth::Left((entity, _, _)) => {
                commands.entity(entity).despawn();
            }
            EitherOrBoth::Right((transform, material)) => {
                commands.spawn((
                    Mesh2d(assets.mesh.clone()),
                    MeshMaterial2d(material.clone()),
                    transform,
                    HexagonMesh,
                ));
            }
        }
    }
}
