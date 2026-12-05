//! Deterministic 2D rigid-body layer that mirrors the constraints the original
//! game uses in Unity's 3D PhysX scene: everything is constrained to the XY
//! plane (position Z and rotations X/Y frozen), bodies are capsules/circles,
//! terrain is oriented boxes, and joints are point (hinge) or spring
//! constraints.
//!
//! The step order and constants follow Unity defaults captured from the build:
//! gravity -50, fixed 0.02 s, 7 solver iterations, default contact offset 0.01,
//! friction 1 (HighFricion), zero bounciness.

use macroquad::prelude::Vec2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyKind {
    Joint,
    Bone,
    Ball,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    Circle { radius: f32 },
    /// The bone prefab is a Unity capsule (local height 2, radius 0.5) scaled
    /// by (0.5, len/2, 0.5). PhysX only supports uniform capsule radii, so the
    /// engine bakes the x/z scale into the radius: world radius 0.25, total
    /// length len. That leaves a cylinder half-length of `half_len` plus two
    /// spherical caps of `radius`.
    Capsule { half_len: f32, radius: f32 },
}

impl Shape {
    pub fn inertia(&self, mass: f32) -> f32 {
        match *self {
            Shape::Circle { radius } => 0.5 * mass * radius * radius,
            Shape::Capsule { half_len, radius } => {
                // 3D capsule about an axis through its centre: solid cylinder
                // plus the two hemispherical caps offset from the centre. A
                // capsule's inertia is higher than a rod of the same total
                // length because the caps sit away from the axis.
                let h = half_len;
                let r = radius;
                let v_cyl = std::f32::consts::PI * r * r * (2.0 * h);
                let v_sph = 4.0 / 3.0 * std::f32::consts::PI * r * r * r;
                let m_cyl = mass * v_cyl / (v_cyl + v_sph).max(1e-9);
                let m_sph = mass - m_cyl;
                // Hemisphere about the capsule centre: parallel-axis from the
                // sphere centre (2/5 m r^2) to the cap centroid at h + 3r/8.
                let cap_centroid = h + 3.0 * r / 8.0;
                let i_sph = m_sph * (0.4 * r * r + h * h + 0.75 * h * r);
                let _ = cap_centroid;
                m_cyl * (h * h / 3.0 + r * r / 4.0) + i_sph
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Body {
    pub pos: Vec2,
    /// Rotation around Z in radians.
    pub angle: f32,
    pub vel: Vec2,
    pub ang_vel: f32,
    pub mass: f32,
    pub inv_mass: f32,
    pub inertia: f32,
    pub inv_inertia: f32,
    pub shape: Shape,
    pub layer: u8,
    pub is_trigger: bool,
    pub is_kinematic: bool,
    pub gravity_scale: f32,
    pub linear_drag: f32,
    pub angular_drag: f32,
    pub force: Vec2,
    pub torque: f32,
    pub kind: BodyKind,
    pub id: usize,
}

impl Body {
    pub fn new(
        kind: BodyKind,
        pos: Vec2,
        angle: f32,
        shape: Shape,
        mass: f32,
        layer: u8,
        id: usize,
    ) -> Self {
        let inertia = if mass > 0.0 { shape.inertia(mass) } else { 0.0 };
        Self {
            pos,
            angle,
            vel: Vec2::ZERO,
            ang_vel: 0.0,
            mass,
            inv_mass: if mass > 0.0 { 1.0 / mass } else { 0.0 },
            inertia,
            inv_inertia: if inertia > 0.0 { 1.0 / inertia } else { 0.0 },
            shape,
            layer,
            is_trigger: false,
            is_kinematic: false,
            gravity_scale: 1.0,
            linear_drag: 0.0,
            angular_drag: 0.0,
            force: Vec2::ZERO,
            torque: 0.0,
            kind,
            id,
        }
    }

    pub fn static_body(kind: BodyKind, pos: Vec2, angle: f32, shape: Shape, layer: u8) -> Self {
        let mut b = Self::new(kind, pos, angle, shape, 0.0, layer, 0);
        b.is_kinematic = true;
        b
    }

    pub fn apply_force(&mut self, force: Vec2) {
        self.force += force;
    }

    pub fn apply_force_at(&mut self, force: Vec2, point: Vec2) {
        self.force += force;
        let r = point - self.pos;
        self.torque += r.x * force.y - r.y * force.x;
    }

    pub fn apply_impulse_at(&mut self, impulse: Vec2, point: Vec2) {
        if self.inv_mass == 0.0 {
            return;
        }
        self.vel += impulse * self.inv_mass;
        let r = point - self.pos;
        self.ang_vel += self.inv_inertia * (r.x * impulse.y - r.y * impulse.x);
    }

    pub fn point_velocity(&self, point: Vec2) -> Vec2 {
        let r = point - self.pos;
        self.vel + Vec2::new(-self.ang_vel * r.y, self.ang_vel * r.x)
    }

    pub fn rot(&self, local: Vec2) -> Vec2 {
        let (s, c) = self.angle.sin_cos();
        Vec2::new(c * local.x - s * local.y, s * local.x + c * local.y)
    }

    pub fn inv_rot(&self, world: Vec2) -> Vec2 {
        let (s, c) = self.angle.sin_cos();
        Vec2::new(c * world.x + s * world.y, -s * world.x + c * world.y)
    }

    pub fn world_point(&self, local: Vec2) -> Vec2 {
        self.pos + self.rot(local)
    }
}

#[derive(Debug, Clone)]
pub struct StaticBox {
    pub pos: Vec2,
    pub angle: f32,
    pub half: Vec2,
    pub layer: u8,
    pub ground_tag: bool,
    pub obstacle_tag: bool,
    /// Static rotation frame, computed once because terrain boxes never move.
    sin: f32,
    cos: f32,
}

impl StaticBox {
    pub fn new(pos: Vec2, angle: f32, half: Vec2, layer: u8) -> Self {
        let (sin, cos) = angle.sin_cos();
        Self {
            pos,
            angle,
            half,
            layer,
            ground_tag: false,
            obstacle_tag: false,
            sin,
            cos,
        }
    }

    pub fn inv_rot(&self, world: Vec2) -> Vec2 {
        let (s, c) = (self.sin, self.cos);
        let d = world - self.pos;
        Vec2::new(c * d.x + s * d.y, -s * d.x + c * d.y)
    }

    pub fn closest_point(&self, world: Vec2) -> Vec2 {
        let local = self.inv_rot(world);
        let clamped = Vec2::new(
            local.x.clamp(-self.half.x, self.half.x),
            local.y.clamp(-self.half.y, self.half.y),
        );
        let (s, c) = (self.sin, self.cos);
        self.pos + Vec2::new(c * clamped.x - s * clamped.y, s * clamped.x + c * clamped.y)
    }

    pub fn contains(&self, world: Vec2) -> bool {
        let local = self.inv_rot(world);
        local.x.abs() <= self.half.x && local.y.abs() <= self.half.y
    }

    /// Ray intersection using the slab method. Returns entry distance if hit.
    pub fn raycast(&self, origin: Vec2, dir: Vec2) -> Option<f32> {
        let o = self.inv_rot(origin);
        let (s, c) = (self.sin, self.cos);
        let d = Vec2::new(c * dir.x + s * dir.y, -s * dir.x + c * dir.y);
        let mut tmin = 0.0f32;
        let mut tmax = f32::INFINITY;
        for (o, d, h) in [(o.x, d.x, self.half.x), (o.y, d.y, self.half.y)] {
            if d.abs() < 1e-9 {
                if o.abs() > h {
                    return None;
                }
            } else {
                let inv = 1.0 / d;
                let mut t1 = (-h - o) * inv;
                let mut t2 = (h - o) * inv;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    return None;
                }
            }
        }
        Some(tmin)
    }
}

#[derive(Debug, Clone)]
pub struct Hinge {
    pub a: usize,
    pub b: usize,
    /// Anchor in body A local space (joint body: zero).
    pub ra: Vec2,
    /// Anchor in body B local space (bone endpoint).
    pub rb: Vec2,
    pub impulse: Vec2,
}

#[derive(Debug, Clone)]
pub struct Spring {
    pub a: usize,
    pub b: usize,
    pub ra: Vec2,
    pub rb: Vec2,
    pub spring: f32,
    pub damper: f32,
    pub rest: f32,
    /// World-space impulse applied to body `b` along the anchor line,
    /// persisted for warm starting.
    pub impulse: Vec2,
}

#[derive(Debug, Clone)]
struct Contact {
    body: usize,
    point: Vec2,
    normal: Vec2,
    penetration: f32,
    normal_impulse: f32,
    tangent_impulse: f32,
    friction: f32,
}

/// Per-body sin/cos snapshot. Positions and angles are constant during the
/// velocity iteration loop, so the rotation frame can be shared by every
/// constraint instead of recomputed (and re-derived with `sin_cos`) each
/// iteration.
#[derive(Debug, Clone, Copy)]
struct BodyFrame {
    sin: f32,
    cos: f32,
}

/// Constraint geometry that stays constant across the velocity iterations.
#[derive(Debug, Clone, Copy)]
struct HingeSolver {
    ra: Vec2,
    rb: Vec2,
    pa: Vec2,
    pb: Vec2,
    bias: Vec2,
    k_inv: Option<Mat2>,
}

#[derive(Debug, Clone, Copy)]
struct SpringSolver {
    enabled: bool,
    ra: Vec2,
    rb: Vec2,
    n: Vec2,
    mass: f32,
    bias: f32,
    gamma: f32,
}

#[derive(Debug, Clone, Copy)]
struct ContactSolver {
    enabled: bool,
    r: Vec2,
    normal_mass: f32,
    tangent: Vec2,
    tangent_mass: f32,
}

#[inline]
fn rot_frame(f: BodyFrame, v: Vec2) -> Vec2 {
    Vec2::new(f.cos * v.x - f.sin * v.y, f.sin * v.x + f.cos * v.y)
}

pub struct PhysicsWorld {
    pub bodies: Vec<Body>,
    pub boxes: Vec<StaticBox>,
    pub hinges: Vec<Hinge>,
    pub springs: Vec<Spring>,
    pub gravity: f32,
    pub contact_offset: f32,
    pub solver_iterations: usize,
    pub velocity_iterations: usize,
    /// Number of contact position-correction passes after integration.
    /// PhysX performs its own position solve; calibration probes can vary
    /// this to measure how much energy the projection removes.
    pub contact_correction_steps: usize,
    /// Number of hinge position-correction passes after integration.
    pub hinge_correction_steps: usize,
    /// Re-apply the previous step's hinge impulses before the iteration loop.
    /// PhysX warm-starts joints; this keeps hinges stiff under large muscle
    /// loads without adding iterations.
    pub warm_start_hinges: bool,
    pub time: f32,
    /// Effective Coulomb friction coefficient for creature/terrain contacts.
    /// The PhysicMaterial is 1.0 on both sides with Maximum combine, but the
    /// recordings are used to calibrate the solver's effective sliding.
    pub friction: f32,
    /// Multiplier for muscle spring stiffness. 1.0 is the literal 1000 N/m;
    /// calibration probes may lower it to mimic the legacy child/weld path.
    pub spring_scale: f32,
    /// Simulate the legacy bone's mass-1 child as a separate welded body
    /// instead of folding it into the bone. The original attaches the muscle
    /// spring to the child, so this changes how muscle impulses are coupled.
    pub legacy_child_bodies: bool,
    /// Mass folded into each legacy bone for its welded child body. 1.0 is
    /// the literal total; 0.0 tests whether the child's inertia actually
    /// participates in the original's dynamics.
    pub legacy_child_mass: f32,
    /// Rotational inertia contributed by each legacy bone's welded child.
    /// The child has no collider, so Unity gives it the default (1,1,1)
    /// tensor; probes can vary this to see how much the weld resists spin.
    pub legacy_child_inertia: f32,
    /// Calibrated multiplier for muscle force applied to a legacy bone.
    /// The original's mass-1 legacy weight body is welded to a mass-1 child;
    /// the child's compliance doubles the muscle's effective authority over
    /// the bone pair. FROGGER (all-legacy) matches its reference recording at
    /// 2.0x, while the non-legacy Gen 14 creature matches at 1.0x.
    pub legacy_muscle_scale: f32,
    contacts: Vec<Contact>,
    /// Bodies a joint trigger can overlap. Creature joints ignore other
    /// creature bodies (layer matrix), so caching this list avoids an O(n^2)
    /// scan in `CreatureRuntime::update_triggers` for large populations.
    trigger_targets: Vec<usize>,
    /// Non-trigger bodies grouped by layer for raycasts. The brain casts five
    /// rays per creature per step; scanning every creature body made that
    /// O(population^2). Only dynamic layers in the ray mask are visited.
    raycast_bodies_by_layer: Vec<Vec<usize>>,
    /// Reusable solver snapshots (see `prepare_velocity_solve`). The velocity
    /// iterations never move a body, so this geometry is identical to what the
    /// original loop recomputed from scratch every iteration.
    body_frames: Vec<BodyFrame>,
    hinge_solvers: Vec<HingeSolver>,
    spring_solvers: Vec<SpringSolver>,
    contact_solvers: Vec<ContactSolver>,
    /// Opt-in per-phase timing for the performance probes. Production code
    /// leaves this false; the branch in `step` is negligible.
    pub profile: bool,
    /// Accumulated seconds for: forces, contact detection, solver prep,
    /// velocity iterations, integration, hinge correction, contact correction.
    pub profile_times: [f64; 7],
}

impl PhysicsWorld {
    /// Diagnostic snapshot of the current contact manifold.
    pub fn contact_snapshot(&self) -> Vec<(usize, Vec2, Vec2, f32, f32, f32)> {
        self.contacts
            .iter()
            .map(|c| (c.body, c.point, c.normal, c.penetration, c.normal_impulse, c.tangent_impulse))
            .collect()
    }
}

const SLOP: f32 = 0.005;
const BAUMGARTE: f32 = 0.2;
const JOINT_BAUMGARTE: f32 = 0.7;

/// Layer collision matrix for the layers used by creatures and terrain.
pub fn layers_collide(a: u8, b: u8) -> bool {
    match (a, b) {
        // Creature (bones) with ground/static, walls, default, hidden.
        (8, 0) | (0, 8) | (8, 3) | (3, 8) | (8, 6) | (6, 8) | (8, 7) | (7, 8)
        | (8, 9) | (9, 8) | (8, 21) | (21, 8) | (8, 22) | (22, 8) => true,
        // Joint with ground, dynamic foreground, walls etc. (trigger only).
        (11, 0) | (0, 11) | (11, 9) | (9, 11) | (11, 10) | (10, 11)
        | (11, 21) | (21, 11) | (11, 22) | (22, 11) => true,
        // Dynamic foreground (balls) with static foreground.
        (10, 9) | (9, 10) | (10, 22) | (22, 10) => true,
        _ => false,
    }
}

impl PhysicsWorld {
    pub fn new(gravity: f32) -> Self {
        Self {
            bodies: Vec::new(),
            boxes: Vec::new(),
            hinges: Vec::new(),
            springs: Vec::new(),
            gravity,
            contact_offset: 0.01,
            solver_iterations: 7,
            velocity_iterations: 10,
            contact_correction_steps: 4,
            hinge_correction_steps: 3,
            warm_start_hinges: false,
            time: 0.0,
            friction: 1.0,
            spring_scale: 1.0,
            legacy_child_bodies: false,
            legacy_child_mass: 1.0,
            legacy_child_inertia: 1.0,
            legacy_muscle_scale: 2.0,
            contacts: Vec::new(),
            trigger_targets: Vec::new(),
            raycast_bodies_by_layer: (0..32).map(|_| Vec::new()).collect(),
            body_frames: Vec::new(),
            hinge_solvers: Vec::new(),
            spring_solvers: Vec::new(),
            contact_solvers: Vec::new(),
            profile: false,
            profile_times: [0.0; 7],
        }
    }

    pub fn add_body(&mut self, body: Body) -> usize {
        let idx = self.bodies.len();
        // Joint triggers only collide with the layers in `layers_collide(11, _)`
        // and only test circle targets. Creatures' own bones/joints are on
        // layers 8/11, so large populations otherwise scan every body for every
        // joint and every step.
        if !body.is_trigger
            && body.inv_mass > 0.0
            && matches!(body.shape, Shape::Circle { .. })
            && layers_collide(11, body.layer)
        {
            self.trigger_targets.push(idx);
        }
        if !body.is_trigger && (body.layer as usize) < 32 {
            self.raycast_bodies_by_layer[body.layer as usize].push(idx);
        }
        self.bodies.push(body);
        idx
    }

    /// Cached indices of bodies that joint triggers can report as obstacles.
    pub fn trigger_targets(&self) -> &[usize] {
        &self.trigger_targets
    }

    pub fn add_box(&mut self, mut b: StaticBox) {
        b.layer = b.layer;
        self.boxes.push(b);
    }

    pub fn add_hinge(&mut self, a: usize, b: usize, ra: Vec2, rb: Vec2) {
        self.hinges.push(Hinge {
            a,
            b,
            ra,
            rb,
            impulse: Vec2::ZERO,
        });
    }

    pub fn add_spring(&mut self, a: usize, b: usize, ra: Vec2, rb: Vec2, spring: f32, damper: f32, rest: f32) {
        self.springs.push(Spring {
            a,
            b,
            ra,
            rb,
            spring,
            damper,
            rest,
            impulse: Vec2::ZERO,
        });
    }

    /// Raycast against static boxes whose layer bit is in `mask`. Skips
    /// boxes containing the origin (Unity raycasts ignore backfaces and
    /// starting inside a collider).
    pub fn raycast_boxes(&self, origin: Vec2, dir: Vec2, mask: u32, max_dist: f32) -> Option<(f32, usize)> {
        let mut best: Option<(f32, usize)> = None;
        for (i, b) in self.boxes.iter().enumerate() {
            if mask & (1u32 << b.layer) == 0 {
                continue;
            }
            if b.contains(origin) {
                continue;
            }
            if let Some(t) = b.raycast(origin, dir) {
                if t >= 0.0 && t <= max_dist && best.map(|(bt, _)| t < bt).unwrap_or(true) {
                    best = Some((t, i));
                }
            }
        }
        best
    }

    pub fn raycast(&self, origin: Vec2, dir: Vec2, mask: u32, max_dist: f32) -> Option<(f32, usize)> {
        let mut best = self.raycast_boxes(origin, dir, mask, max_dist);
        for (layer, indices) in self.raycast_bodies_by_layer.iter().enumerate() {
            if mask & (1u32 << layer) == 0 {
                continue;
            }
            for &i in indices {
                let body = &self.bodies[i];
                if let Shape::Circle { radius } = body.shape {
                    if let Some(t) = ray_circle(origin, dir, body.pos, radius) {
                        if t >= 0.0 && t <= max_dist && best.map(|(bt, _)| t < bt).unwrap_or(true) {
                            best = Some((t, i));
                        }
                    }
                }
            }
        }
        best
    }

    pub fn step(&mut self, dt: f32) {
        let mut clock = self.profile.then(std::time::Instant::now);
        // Gravity + accumulated forces.
        for body in self.bodies.iter_mut() {
            if body.inv_mass == 0.0 || body.is_kinematic {
                body.force = Vec2::ZERO;
                body.torque = 0.0;
                continue;
            }
            body.vel += body.force * body.inv_mass * dt;
            body.ang_vel += body.torque * body.inv_inertia * dt;
            body.vel.y += self.gravity * body.gravity_scale * dt;
            if body.linear_drag > 0.0 {
                body.vel *= (1.0 - body.linear_drag * dt).max(0.0);
            }
            if body.angular_drag > 0.0 {
                body.ang_vel *= (1.0 - body.angular_drag * dt).max(0.0);
            }
            body.force = Vec2::ZERO;
            body.torque = 0.0;
        }
        if let Some(start) = clock {
            self.profile_times[0] += start.elapsed().as_secs_f64();
            clock = Some(std::time::Instant::now());
        }

        // Collision detection at the start-of-step poses.
        self.contacts.clear();
        self.detect_contacts();
        if let Some(start) = clock {
            self.profile_times[1] += start.elapsed().as_secs_f64();
            clock = Some(std::time::Instant::now());
        }

        for hinge in self.hinges.iter_mut() {
            if !self.warm_start_hinges {
                hinge.impulse = Vec2::ZERO;
            }
        }
        if self.warm_start_hinges {
            for idx in 0..self.hinges.len() {
                let (a, b, ra, rb, impulse) = {
                    let h = &self.hinges[idx];
                    (h.a, h.b, h.ra, h.rb, h.impulse)
                };
                if impulse.length_squared() > 0.0 {
                    let pa = self.bodies[a].pos + self.bodies[a].rot(ra);
                    let pb = self.bodies[b].pos + self.bodies[b].rot(rb);
                    self.bodies[a].apply_impulse_at(-impulse, pa);
                    self.bodies[b].apply_impulse_at(impulse, pb);
                }
            }
        }
        // PhysX warm-starts its joint solver with the previous step's
        // accumulated impulses, but the soft distance springs are re-solved
        // from scratch here (see DECISIONS.md D011).
        for s in self.springs.iter_mut() {
            s.impulse = Vec2::ZERO;
        }
        for c in self.contacts.iter_mut() {
            c.normal_impulse = 0.0;
            c.tangent_impulse = 0.0;
        }

        // The velocity loop only changes linear/angular velocities, so every
        // constraint Jacobian stays constant. Snapshot it once instead of
        // recomputing sin/cos and 2x2 inverses on every iteration.
        self.prepare_velocity_solve(dt);
        if let Some(start) = clock {
            self.profile_times[2] += start.elapsed().as_secs_f64();
            clock = Some(std::time::Instant::now());
        }
        for _ in 0..self.velocity_iterations {
            self.solve_contacts();
            self.solve_hinges();
            self.solve_springs();
        }
        if let Some(start) = clock {
            self.profile_times[3] += start.elapsed().as_secs_f64();
            clock = Some(std::time::Instant::now());
        }

        // PhysX clamps Rigidbody.maxAngularVelocity (Unity default 7 rad/s).
        for body in self.bodies.iter_mut() {
            if body.inv_mass > 0.0 && !body.is_kinematic {
                body.ang_vel = body.ang_vel.clamp(-7.0, 7.0);
            }
        }

        // Integrate positions.
        for body in self.bodies.iter_mut() {
            if body.inv_mass == 0.0 || body.is_kinematic {
                continue;
            }
            body.pos += body.vel * dt;
            body.angle += body.ang_vel * dt;
        }
        if let Some(start) = clock {
            self.profile_times[4] += start.elapsed().as_secs_f64();
            clock = Some(std::time::Instant::now());
        }

        // PhysX runs a separate position solver; project joint error directly
        // so hinges stay as stiff as the original.
        for _ in 0..self.hinge_correction_steps {
            self.correct_hinges();
        }
        if let Some(start) = clock {
            self.profile_times[5] += start.elapsed().as_secs_f64();
            clock = Some(std::time::Instant::now());
        }

        // PhysX's position solver corrects both translation and rotation.
        // Doing the same here keeps feet from being driven through the floor
        // by the very large muscle forces.
        for _ in 0..self.contact_correction_steps {
            self.contacts.clear();
            self.detect_contacts();
            self.correct_contact_positions();
        }
        if let Some(start) = clock {
            self.profile_times[6] += start.elapsed().as_secs_f64();
        }

        self.time += dt;
    }

    fn correct_hinges(&mut self) {
        for idx in 0..self.hinges.len() {
            let (a, b, ra, rb) = {
                let h = &self.hinges[idx];
                (h.a, h.b, h.ra, h.rb)
            };
            // The common joint-to-bone hinge anchors the joint body at its
            // centre (ra == 0), so skip that rotation and its angular term.
            let ra_zero = ra == Vec2::ZERO;
            let rb_zero = rb == Vec2::ZERO;
            let ra_w = if ra_zero {
                Vec2::ZERO
            } else {
                self.bodies[a].rot(ra)
            };
            let rb_w = if rb_zero {
                Vec2::ZERO
            } else {
                self.bodies[b].rot(rb)
            };
            let pa = if ra_zero {
                self.bodies[a].pos
            } else {
                self.bodies[a].pos + ra_w
            };
            let pb = if rb_zero {
                self.bodies[b].pos
            } else {
                self.bodies[b].pos + rb_w
            };
            let c = pb - pa;
            if c.length_squared() < 1e-8 {
                continue;
            }
            let (ia, ib) = (self.bodies[a].inv_inertia, self.bodies[b].inv_inertia);
            let identity = mat2_identity(self.bodies[a].inv_mass + self.bodies[b].inv_mass);
            let k = if ra_zero && rb_zero {
                identity
            } else if ra_zero {
                mat2_add(identity, angular_term(rb_w, ib))
            } else if rb_zero {
                mat2_add(identity, angular_term(ra_w, ia))
            } else {
                mat2_add(
                    identity,
                    mat2_add(angular_term(ra_w, ia), angular_term(rb_w, ib)),
                )
            };
            let Some(k_inv) = mat2_inv(k) else { continue };
            let lambda = -mat2_mul_vec(k_inv, c);
            let (ima, iia, ia_active) = (
                self.bodies[a].inv_mass,
                self.bodies[a].inv_inertia,
                !self.bodies[a].is_kinematic,
            );
            let (imb, iib, ib_active) = (
                self.bodies[b].inv_mass,
                self.bodies[b].inv_inertia,
                !self.bodies[b].is_kinematic,
            );
            if ima > 0.0 && ia_active {
                self.bodies[a].pos -= lambda * ima;
                self.bodies[a].angle -= iia * (ra_w.x * lambda.y - ra_w.y * lambda.x);
            }
            if imb > 0.0 && ib_active {
                self.bodies[b].pos += lambda * imb;
                self.bodies[b].angle += iib * (rb_w.x * lambda.y - rb_w.y * lambda.x);
            }
        }
    }

    fn correct_contact_positions(&mut self) {
        for idx in 0..self.contacts.len() {
            let (body, point, normal, pen) = {
                let c = &self.contacts[idx];
                (c.body, c.point, c.normal, c.penetration)
            };
            let b = &self.bodies[body];
            if b.inv_mass == 0.0 || b.is_kinematic {
                continue;
            }
            let r = point - b.pos;
            let rn = r.x * normal.y - r.y * normal.x;
            let k = b.inv_mass + b.inv_inertia * rn * rn;
            if k <= 0.0 {
                continue;
            }
            let depth = (pen - SLOP).max(0.0);
            let lambda = 0.6 * depth / k;
            let b = &mut self.bodies[body];
            b.pos += normal * (lambda * b.inv_mass);
            b.angle += b.inv_inertia * rn * lambda;
        }
    }

    fn correct_penetration(&mut self) {
        let mut corrections: Vec<(usize, Vec2)> = Vec::new();
        for (i, body) in self.bodies.iter().enumerate() {
            if body.inv_mass == 0.0 || body.is_kinematic || body.is_trigger {
                continue;
            }
            let mut sum = Vec2::ZERO;
            let mut count = 0.0;
            let mut add = |normal: Vec2, pen: f32| {
                if pen > SLOP {
                    sum += normal * (pen - SLOP);
                    count += 1.0;
                }
            };
            let (sin, cos) = body.angle.sin_cos();
            let frame = BodyFrame { sin, cos };
            for sb in self.boxes.iter() {
                if !layers_collide(body.layer, sb.layer) {
                    continue;
                }
                match body.shape {
                    Shape::Capsule { half_len, radius } => {
                        if let Some((n, _, pen)) = capsule_flat_box_contact(
                            body.pos, sin, cos, half_len, radius, sb,
                        ) {
                            add(n, pen);
                        } else {
                            let axis = rot_frame(frame, Vec2::new(0.0, 1.0));
                            let a = body.pos - axis * half_len;
                            let b = body.pos + axis * half_len;
                            for t in [0.0f32, 0.5, 1.0] {
                                let p = a + (b - a) * t;
                                if let Some((n, _, pen)) = circle_box_contact(p, radius, sb) {
                                    add(n, pen);
                                }
                            }
                        }
                    }
                    Shape::Circle { radius } => {
                        if let Some((n, _, pen)) = circle_box_contact(body.pos, radius, sb) {
                            add(n, pen);
                        }
                    }
                }
            }
            if count > 0.0 {
                corrections.push((i, sum / count));
            }
        }
        for (i, correction) in corrections {
            self.bodies[i].pos += correction * 0.8;
        }
    }

    /// Implicit soft distance constraint (Box2D-style spring), stable for the
    /// large anchor offsets produced by the original's local-anchor values.
    fn solve_springs(&mut self) {
        for idx in 0..self.springs.len() {
            let ss = self.spring_solvers[idx];
            if !ss.enabled {
                continue;
            }
            let (a, b) = {
                let s = &self.springs[idx];
                (s.a, s.b)
            };
            let vrel = (self.point_velocity_cached(b, ss.rb)
                - self.point_velocity_cached(a, ss.ra))
                .dot(ss.n);
            let old = self.springs[idx].impulse.dot(ss.n);
            let lambda = -ss.mass * (vrel + ss.bias + ss.gamma * old);
            let impulse = ss.n * lambda;
            self.springs[idx].impulse += impulse;
            if self.bodies[b].inv_mass > 0.0 && !self.bodies[b].is_kinematic {
                self.apply_impulse_cached(b, impulse, ss.rb);
            }
            if self.bodies[a].inv_mass > 0.0 && !self.bodies[a].is_kinematic {
                self.apply_impulse_cached(a, -impulse, ss.ra);
            }
        }
    }

    fn detect_contacts(&mut self) {
        // Bones (layer 8) collide with terrain layers.
        let mut contacts = std::mem::take(&mut self.contacts);
        contacts.clear();
        let friction = self.friction;
        for (i, body) in self.bodies.iter().enumerate() {
            if body.inv_mass == 0.0 || body.is_kinematic || body.is_trigger {
                continue;
            }
            let bound = match body.shape {
                Shape::Capsule { half_len, radius } => half_len + radius,
                Shape::Circle { radius } => radius,
                _ => continue,
            };
            for sb in self.boxes.iter() {
                if !layers_collide(body.layer, sb.layer) {
                    continue;
                }
                // Conservative AABB rejection: most bones are airborne, and
                // this avoids the support-point trig/sqrt for them. The
                // rotated box extents are exact bounds for the static box.
                let ex = sb.cos.abs() * sb.half.x + sb.sin.abs() * sb.half.y;
                let ey = sb.sin.abs() * sb.half.x + sb.cos.abs() * sb.half.y;
                const MARGIN: f32 = 0.011;
                if body.pos.x + bound + MARGIN < sb.pos.x - ex
                    || body.pos.x - bound - MARGIN > sb.pos.x + ex
                    || body.pos.y + bound + MARGIN < sb.pos.y - ey
                    || body.pos.y - bound - MARGIN > sb.pos.y + ey
                {
                    continue;
                }
                match body.shape {
                    Shape::Capsule { half_len, radius } => {
                        let (sin, cos) = body.angle.sin_cos();
                        if let Some((normal, point, pen)) =
                            capsule_flat_box_contact(body.pos, sin, cos, half_len, radius, sb)
                        {
                            contacts.push(Contact {
                                body: i,
                                point,
                                normal,
                                penetration: pen,
                                normal_impulse: 0.0,
                                tangent_impulse: 0.0,
                                friction,
                            });
                        } else {
                            let frame = BodyFrame { sin, cos };
                            let axis = rot_frame(frame, Vec2::new(0.0, 1.0));
                            let a = body.pos - axis * half_len;
                            let b = body.pos + axis * half_len;
                            capsule_box_contacts(i, a, b, radius, sb, friction, &mut contacts);
                        }
                    }
                    Shape::Circle { radius } => {
                        if let Some((normal, point, pen)) = circle_box_contact(body.pos, radius, sb) {
                            contacts.push(Contact {
                                body: i,
                                point,
                                normal,
                                penetration: pen,
                                normal_impulse: 0.0,
                                tangent_impulse: 0.0,
                                friction,
                            });
                        }
                    }
                }
            }
        }
        self.contacts = contacts;
    }

    /// Snapshot everything the velocity iterations would otherwise recompute
    /// from the same unchanged pose: rotation frames, hinge Jacobians, spring
    /// distances and contact effective masses.
    fn prepare_velocity_solve(&mut self, dt: f32) {
        let inv_dt = 1.0 / dt;
        self.body_frames.clear();
        self.body_frames.reserve(self.bodies.len());
        for body in &self.bodies {
            let (sin, cos) = body.angle.sin_cos();
            self.body_frames.push(BodyFrame { sin, cos });
        }

        self.hinge_solvers.clear();
        self.hinge_solvers.reserve(self.hinges.len());
        for h in &self.hinges {
            let a = h.a;
            let b = h.b;
            let fa = self.body_frames[a];
            let fb = self.body_frames[b];
            let ra_w = rot_frame(fa, h.ra);
            let rb_w = rot_frame(fb, h.rb);
            let pa = self.bodies[a].pos + ra_w;
            let pb = self.bodies[b].pos + rb_w;
            let c = pb - pa;
            let bias = c * (JOINT_BAUMGARTE * inv_dt);
            let (ia, ib) = (self.bodies[a].inv_inertia, self.bodies[b].inv_inertia);
            let k = mat2_add(
                mat2_identity(self.bodies[a].inv_mass + self.bodies[b].inv_mass),
                mat2_add(angular_term(ra_w, ia), angular_term(rb_w, ib)),
            );
            self.hinge_solvers.push(HingeSolver {
                ra: pa - self.bodies[a].pos,
                rb: pb - self.bodies[b].pos,
                pa,
                pb,
                bias,
                k_inv: mat2_inv(k),
            });
        }

        self.spring_solvers.clear();
        self.spring_solvers.reserve(self.springs.len());
        for s in &self.springs {
            let a = s.a;
            let b = s.b;
            let fa = self.body_frames[a];
            let fb = self.body_frames[b];
            let ra_w = rot_frame(fa, s.ra);
            let rb_w = rot_frame(fb, s.rb);
            let pa = self.bodies[a].pos + ra_w;
            let pb = self.bodies[b].pos + rb_w;
            let delta = pb - pa;
            let dist = delta.length();
            if dist < 1e-6 {
                self.spring_solvers.push(SpringSolver {
                    enabled: false,
                    ra: Vec2::ZERO,
                    rb: Vec2::ZERO,
                    n: Vec2::ZERO,
                    mass: 0.0,
                    bias: 0.0,
                    gamma: 0.0,
                });
                continue;
            }
            let n = delta / dist;
            let c = dist - s.rest;
            let k = s.spring * self.spring_scale;
            let gamma = 1.0 / (dt * (s.damper + dt * k)).max(1e-9);
            let bias = c * dt * k * gamma;
            let k_term = {
                let ra_n = ra_w.x * n.y - ra_w.y * n.x;
                let rb_n = rb_w.x * n.y - rb_w.y * n.x;
                self.bodies[a].inv_mass
                    + self.bodies[b].inv_mass
                    + self.bodies[a].inv_inertia * ra_n * ra_n
                    + self.bodies[b].inv_inertia * rb_n * rb_n
            };
            self.spring_solvers.push(SpringSolver {
                enabled: true,
                ra: pa - self.bodies[a].pos,
                rb: pb - self.bodies[b].pos,
                n,
                mass: 1.0 / (k_term + gamma),
                bias,
                gamma,
            });
        }

        self.contact_solvers.clear();
        self.contact_solvers.reserve(self.contacts.len());
        for c in &self.contacts {
            let body = &self.bodies[c.body];
            let r = c.point - body.pos;
            let rn = r.x * c.normal.y - r.y * c.normal.x;
            let normal_mass = body.inv_mass + body.inv_inertia * rn * rn;
            let tangent = Vec2::new(-c.normal.y, c.normal.x);
            let rt = r.x * tangent.y - r.y * tangent.x;
            let tangent_mass = body.inv_mass + body.inv_inertia * rt * rt;
            self.contact_solvers.push(ContactSolver {
                enabled: body.inv_mass != 0.0 && normal_mass > 0.0,
                r,
                normal_mass,
                tangent,
                tangent_mass,
            });
        }
    }

    #[inline]
    fn point_velocity_cached(&self, body: usize, r: Vec2) -> Vec2 {
        let b = &self.bodies[body];
        b.vel + Vec2::new(-b.ang_vel * r.y, b.ang_vel * r.x)
    }

    #[inline]
    fn apply_impulse_cached(&mut self, body: usize, impulse: Vec2, r: Vec2) {
        let b = &mut self.bodies[body];
        if b.inv_mass == 0.0 {
            return;
        }
        b.vel += impulse * b.inv_mass;
        b.ang_vel += b.inv_inertia * (r.x * impulse.y - r.y * impulse.x);
    }

    fn solve_contacts(&mut self) {
        for idx in 0..self.contacts.len() {
            let cs = self.contact_solvers[idx];
            if !cs.enabled {
                continue;
            }
            let (bi, normal, friction) = {
                let c = &self.contacts[idx];
                (c.body, c.normal, c.friction)
            };

            // Normal impulse; penetration is handled by `correct_penetration`.
            let v = self.point_velocity_cached(bi, cs.r);
            let vn = v.dot(normal);
            let bias = 0.0;
            let lambda = -(vn + bias) / cs.normal_mass;
            let old = self.contacts[idx].normal_impulse;
            let new = (old + lambda).max(0.0);
            let applied = new - old;
            self.contacts[idx].normal_impulse = new;
            if applied != 0.0 {
                self.apply_impulse_cached(bi, normal * applied, cs.r);
            }

            // Friction.
            let v = self.point_velocity_cached(bi, cs.r);
            let vt = v.dot(cs.tangent);
            let max_friction = friction * self.contacts[idx].normal_impulse;
            let lambda_t = -vt / cs.tangent_mass;
            let old_t = self.contacts[idx].tangent_impulse;
            let new_t = (old_t + lambda_t).clamp(-max_friction, max_friction);
            let applied_t = new_t - old_t;
            self.contacts[idx].tangent_impulse = new_t;
            if applied_t != 0.0 {
                self.apply_impulse_cached(bi, cs.tangent * applied_t, cs.r);
            }
        }
    }

    fn solve_hinges(&mut self) {
        for idx in 0..self.hinges.len() {
            let hs = self.hinge_solvers[idx];
            let Some(k_inv) = hs.k_inv else { continue };
            let (a, b) = {
                let h = &self.hinges[idx];
                (h.a, h.b)
            };
            let vrel = self.point_velocity_cached(b, hs.rb)
                - self.point_velocity_cached(a, hs.ra);
            let lambda = -mat2_mul_vec(k_inv, vrel + hs.bias);
            self.apply_impulse_cached(a, -lambda, hs.ra);
            self.apply_impulse_cached(b, lambda, hs.rb);
            self.hinges[idx].impulse += lambda;
        }
    }

    /// Update trigger overlaps for every body flagged as a trigger. Returns
    /// indices of balls currently overlapped by triggers for game code.
    pub fn update_triggers(&self, ground_tagged: bool, out: &mut Vec<(usize, bool, bool)>) {
        out.clear();
        for (i, body) in self.bodies.iter().enumerate() {
            if !body.is_trigger || body.is_kinematic {
                continue;
            }
            let mut ground = false;
            let mut obstacle = false;
            if let Shape::Circle { radius } = body.shape {
                for sb in &self.boxes {
                    if !layers_collide(body.layer, sb.layer) {
                        continue;
                    }
                    if sb.ground_tag && ground_tagged && circle_box_overlap(body.pos, radius, sb) {
                        ground = true;
                    }
                    if sb.obstacle_tag && circle_box_overlap(body.pos, radius, sb) {
                        obstacle = true;
                    }
                }
                for (j, other) in self.bodies.iter().enumerate() {
                    if i == j || other.is_trigger {
                        continue;
                    }
                    if !layers_collide(body.layer, other.layer) {
                        continue;
                    }
                    if let Shape::Circle { radius: r2 } = other.shape {
                        if body.pos.distance(other.pos) < radius + r2 {
                            obstacle = true;
                        }
                    }
                }
            }
            out.push((i, ground, obstacle));
        }
    }
}

fn circle_box_overlap(center: Vec2, radius: f32, b: &StaticBox) -> bool {
    let local = b.inv_rot(center);
    let closest = Vec2::new(
        local.x.clamp(-b.half.x, b.half.x),
        local.y.clamp(-b.half.y, b.half.y),
    );
    (local - closest).length_squared() < radius * radius
}

/// Support point of a capsule (segment + spherical cap) in a world direction,
/// using a precomputed body rotation frame.
fn capsule_support(
    pos: Vec2,
    sin: f32,
    cos: f32,
    dir: Vec2,
    half_len: f32,
    radius: f32,
) -> Vec2 {
    let d = Vec2::new(cos * dir.x + sin * dir.y, -sin * dir.x + cos * dir.y);
    let seg = Vec2::new(0.0, if d.y >= 0.0 { half_len } else { -half_len });
    let cap = if d.length_squared() > 1e-12 {
        d.normalize() * radius
    } else {
        Vec2::ZERO
    };
    let v = seg + cap;
    pos + Vec2::new(cos * v.x - sin * v.y, sin * v.x + cos * v.y)
}

/// Exact capsule-vs-flat-box contact at the shape's lowest point. For a
/// horizontal face the capsule's lowest point is its lower segment endpoint
/// (or the cylinder side) minus the cap radius, so the round foot tip rolls
/// naturally as the bone tilts.
fn capsule_flat_box_contact(
    pos: Vec2,
    sin: f32,
    cos: f32,
    half_len: f32,
    radius: f32,
    sb: &StaticBox,
) -> Option<(Vec2, Vec2, f32)> {
    if sb.angle.abs() > 1e-6 {
        return None;
    }
    let top = sb.pos.y + sb.half.y;
    let p = capsule_support(pos, sin, cos, Vec2::NEG_Y, half_len, radius);
    if p.x < sb.pos.x - sb.half.x || p.x > sb.pos.x + sb.half.x {
        return None;
    }
    let pen = top - p.y;
    if pen < -0.01 {
        return None;
    }
    Some((Vec2::new(0.0, 1.0), p, pen))
}

fn circle_box_contact(center: Vec2, radius: f32, b: &StaticBox) -> Option<(Vec2, Vec2, f32)> {    let local = b.inv_rot(center);
    let clamped = Vec2::new(
        local.x.clamp(-b.half.x, b.half.x),
        local.y.clamp(-b.half.y, b.half.y),
    );
    let delta_local = local - clamped;
    let dist = delta_local.length();
    if dist > radius + 0.01 {
        return None;
    }
    let (s, c) = (b.sin, b.cos);
    let normal = if dist > 1e-6 {
        let n_local = delta_local / dist;
        Vec2::new(c * n_local.x - s * n_local.y, s * n_local.x + c * n_local.y)
    } else {
        // Deep penetration: push out along the nearest face.
        let dx = b.half.x - local.x.abs();
        let dy = b.half.y - local.y.abs();
        if dx < dy {
            Vec2::new(if local.x >= 0.0 { c } else { -c }, if local.x >= 0.0 { s } else { -s })
        } else {
            Vec2::new(if local.y >= 0.0 { -s } else { s }, if local.y >= 0.0 { c } else { -c })
        }
    };
    let point_local = clamped;
    let point = b.pos + Vec2::new(c * point_local.x - s * point_local.y, s * point_local.x + c * point_local.y);
    Some((normal, point, radius - dist))
}

fn capsule_box_contacts(
    body: usize,
    a: Vec2,
    b: Vec2,
    radius: f32,
    sb: &StaticBox,
    friction: f32,
    out: &mut Vec<Contact>,
) {
    // Sample along the capsule. A capsule touching a flat surface produces
    // contact at both ends; a capsule balanced on a corner produces a single
    // contact. Three samples capture both cases without a full SAT.
    let samples = [0.0f32, 0.5, 1.0];
    // At most three samples, so keep the deduplicated contacts on the stack.
    let mut points = [(Vec2::ZERO, Vec2::ZERO, 0.0f32); 3];
    let mut count = 0;
    for t in samples {
        let p = a + (b - a) * t;
        if let Some((normal, point, pen)) = circle_box_contact(p, radius, sb) {
            if !points[..count]
                .iter()
                .any(|(q, _, _)| q.distance_squared(point) < 1e-4)
            {
                points[count] = (point, normal, pen);
                count += 1;
            }
        }
    }
    for &(point, normal, pen) in &points[..count] {
        out.push(Contact {
            body,
            point,
            normal,
            penetration: pen,
            normal_impulse: 0.0,
            tangent_impulse: 0.0,
            friction,
        });
    }
}

fn ray_circle(origin: Vec2, dir: Vec2, center: Vec2, radius: f32) -> Option<f32> {
    let oc = origin - center;
    let a = dir.dot(dir);
    if a < 1e-12 {
        return None;
    }
    let b = 2.0 * oc.dot(dir);
    let c = oc.dot(oc) - radius * radius;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let t1 = (-b - sq) / (2.0 * a);
    let t2 = (-b + sq) / (2.0 * a);
    if t1 >= 0.0 {
        Some(t1)
    } else if t2 >= 0.0 {
        Some(t2)
    } else {
        None
    }
}

// Small 2x2 helpers (row-major: [m00, m01, m10, m11]).
type Mat2 = [f32; 4];

fn mat2_identity(s: f32) -> Mat2 {
    [s, 0.0, 0.0, s]
}

fn mat2_add(a: Mat2, b: Mat2) -> Mat2 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

fn angular_term(r: Vec2, inv_i: f32) -> Mat2 {
    let px = -r.y;
    let py = r.x;
    [inv_i * px * px, inv_i * px * py, inv_i * py * px, inv_i * py * py]
}

fn mat2_inv(m: Mat2) -> Option<Mat2> {
    let det = m[0] * m[3] - m[1] * m[2];
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    Some([m[3] * inv, -m[1] * inv, -m[2] * inv, m[0] * inv])
}

fn mat2_mul_vec(m: Mat2, v: Vec2) -> Vec2 {
    Vec2::new(m[0] * v.x + m[1] * v.y, m[2] * v.x + m[3] * v.y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ground_top_and_raycast() {
        let ground_top: f32 = -4.8 + (1.0052457 * 9.56) * 0.5 + 0.002621931 * 9.56;
        assert!((ground_top - 0.03014).abs() < 0.001);
        let b = StaticBox::new(
            Vec2::new(0.476771, -4.8),
            0.0,
            Vec2::new(1e6 * 0.5, 9.56 * 0.5),
            9,
        );
        assert!(b.raycast(Vec2::new(2.0, 10.6), Vec2::NEG_Y).unwrap() > 10.5);
    }

    #[test]
    fn dropped_circle_settles() {
        let mut w = PhysicsWorld::new(-50.0);
        w.add_box(StaticBox::new(Vec2::new(0.0, -5.0), 0.0, Vec2::new(100.0, 5.0), 9));
        let mut b = Body::new(BodyKind::Ball, Vec2::new(0.0, 2.0), 0.0, Shape::Circle { radius: 0.5 }, 1.0, 10, 0);
        b.angular_drag = 0.05;
        let idx = w.add_body(b);
        for i in 0..300 {
            w.step(0.02);
            if i % 20 == 0 {
                println!("t={:.2} y={:.4} vy={:.3}", i as f32 * 0.02, w.bodies[idx].pos.y, w.bodies[idx].vel.y);
            }
        }
        assert!((w.bodies[idx].pos.y - 0.5).abs() < 0.05);
    }

    #[test]
    fn ground_friction_scales_sliding_distance() {
        fn slide(mu: f32) -> f32 {
            let mut w = PhysicsWorld::new(-50.0);
            w.add_box(StaticBox::new(
                Vec2::new(0.0, -5.0),
                0.0,
                Vec2::new(100.0, 5.0),
                9,
            ));
            w.friction = mu;
            let mut b = Body::new(
                BodyKind::Ball,
                Vec2::new(0.0, 0.5),
                0.0,
                Shape::Circle { radius: 0.5 },
                1.0,
                8,
                0,
            );
            b.vel = Vec2::new(10.0, 0.0);
            // No rolling: the test isolates sliding friction.
            b.inv_inertia = 0.0;
            let idx = w.add_body(b);
            for _ in 0..150 {
                w.step(0.02);
            }
            w.bodies[idx].pos.x
        }
        let high = slide(1.0);
        let low = slide(0.1);
        assert!(
            low > high + 3.0,
            "low friction should slide farther: low {low:.2}, high {high:.2}"
        );
    }
}
