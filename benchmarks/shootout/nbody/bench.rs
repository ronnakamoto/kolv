use std::f64::consts::PI;

const SOLAR_MASS: f64 = 4.0 * PI * PI;
const DAYS_PER_YEAR: f64 = 365.24;

struct Bodies {
    x: [f64; 5],
    y: [f64; 5],
    z: [f64; 5],
    vx: [f64; 5],
    vy: [f64; 5],
    vz: [f64; 5],
    mass: [f64; 5],
}

fn offset_momentum(b: &mut Bodies) {
    let mut px = 0.0;
    let mut py = 0.0;
    let mut pz = 0.0;
    for i in 0..5 {
        px += b.vx[i] * b.mass[i];
        py += b.vy[i] * b.mass[i];
        pz += b.vz[i] * b.mass[i];
    }
    b.vx[0] = -px / SOLAR_MASS;
    b.vy[0] = -py / SOLAR_MASS;
    b.vz[0] = -pz / SOLAR_MASS;
}

fn energy(b: &Bodies) -> f64 {
    let mut e = 0.0;
    for i in 0..5 {
        e += 0.5 * b.mass[i] * (b.vx[i] * b.vx[i] + b.vy[i] * b.vy[i] + b.vz[i] * b.vz[i]);
        for j in (i + 1)..5 {
            let dx = b.x[i] - b.x[j];
            let dy = b.y[i] - b.y[j];
            let dz = b.z[i] - b.z[j];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            e -= (b.mass[i] * b.mass[j]) / dist;
        }
    }
    e
}

fn advance(b: &mut Bodies, steps: i64, dt: f64) {
    for _ in 0..steps {
        for i in 0..5 {
            let xi = b.x[i];
            let yi = b.y[i];
            let zi = b.z[i];
            let mi = b.mass[i];
            let mut vxi = b.vx[i];
            let mut vyi = b.vy[i];
            let mut vzi = b.vz[i];
            for j in (i + 1)..5 {
                let dx = xi - b.x[j];
                let dy = yi - b.y[j];
                let dz = zi - b.z[j];
                let d2 = dx * dx + dy * dy + dz * dz;
                let dist = d2.sqrt();
                let mag = dt / (d2 * dist);
                let mj = b.mass[j];
                vxi -= dx * mj * mag;
                vyi -= dy * mj * mag;
                vzi -= dz * mj * mag;
                b.vx[j] += dx * mi * mag;
                b.vy[j] += dy * mi * mag;
                b.vz[j] += dz * mi * mag;
            }
            b.vx[i] = vxi;
            b.vy[i] = vyi;
            b.vz[i] = vzi;
        }
        for i in 0..5 {
            b.x[i] += dt * b.vx[i];
            b.y[i] += dt * b.vy[i];
            b.z[i] += dt * b.vz[i];
        }
    }
}

fn main() {
    let steps: i64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500_000);
    let mut b = Bodies {
        x: [0.0, 4.84143144246472090e+00, 8.34336671824457987e+00, 1.28943695621391310e+01, 1.53796971148509165e+01],
        y: [0.0, -1.16032004402742839e+00, 4.12479856412430479e+00, -1.51111514016986312e+01, -2.59193146099879641e+01],
        z: [0.0, -1.03622044471123109e-01, -4.03523417114321381e-01, -2.23307578892655734e-01, 1.79258772950371181e-01],
        vx: [0.0, 1.66007664274403694e-03 * DAYS_PER_YEAR, -2.76742510726862411e-03 * DAYS_PER_YEAR, 2.96460137564761618e-03 * DAYS_PER_YEAR, 2.68067772490389322e-03 * DAYS_PER_YEAR],
        vy: [0.0, 7.69901118419740425e-03 * DAYS_PER_YEAR, 4.99852801234917238e-03 * DAYS_PER_YEAR, 2.37847173959480950e-03 * DAYS_PER_YEAR, 1.62824170038242295e-03 * DAYS_PER_YEAR],
        vz: [0.0, -6.90460016972063023e-05 * DAYS_PER_YEAR, 2.30417297573763929e-05 * DAYS_PER_YEAR, -2.96589568540237556e-05 * DAYS_PER_YEAR, -9.51592254519715870e-05 * DAYS_PER_YEAR],
        mass: [SOLAR_MASS, 9.54791938424326609e-04 * SOLAR_MASS, 2.85885980666130812e-04 * SOLAR_MASS, 4.36624404335156298e-05 * SOLAR_MASS, 5.15138902046611451e-05 * SOLAR_MASS],
    };
    offset_momentum(&mut b);
    println!("{:.9}", energy(&b));
    advance(&mut b, steps, 0.01);
    println!("{:.9}", energy(&b));
}
