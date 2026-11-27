#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define PI 3.141592653589793
#define SOLAR_MASS (4.0 * PI * PI)
#define DAYS_PER_YEAR 365.24

struct Bodies {
    double x[5];
    double y[5];
    double z[5];
    double vx[5];
    double vy[5];
    double vz[5];
    double mass[5];
};

static void offset_momentum(struct Bodies *b) {
    double px = 0.0, py = 0.0, pz = 0.0;
    for (int i = 0; i < 5; i++) {
        px += b->vx[i] * b->mass[i];
        py += b->vy[i] * b->mass[i];
        pz += b->vz[i] * b->mass[i];
    }
    b->vx[0] = -px / SOLAR_MASS;
    b->vy[0] = -py / SOLAR_MASS;
    b->vz[0] = -pz / SOLAR_MASS;
}

static double energy(const struct Bodies *b) {
    double e = 0.0;
    for (int i = 0; i < 5; i++) {
        e += 0.5 * b->mass[i] *
             (b->vx[i] * b->vx[i] + b->vy[i] * b->vy[i] + b->vz[i] * b->vz[i]);
        for (int j = i + 1; j < 5; j++) {
            double dx = b->x[i] - b->x[j];
            double dy = b->y[i] - b->y[j];
            double dz = b->z[i] - b->z[j];
            double dist = sqrt(dx * dx + dy * dy + dz * dz);
            e -= (b->mass[i] * b->mass[j]) / dist;
        }
    }
    return e;
}

static void advance(struct Bodies *b, int64_t steps, double dt) {
    for (int64_t step = 0; step < steps; step++) {
        for (int i = 0; i < 5; i++) {
            double xi = b->x[i], yi = b->y[i], zi = b->z[i], mi = b->mass[i];
            double vxi = b->vx[i], vyi = b->vy[i], vzi = b->vz[i];
            for (int j = i + 1; j < 5; j++) {
                double dx = xi - b->x[j];
                double dy = yi - b->y[j];
                double dz = zi - b->z[j];
                double d2 = dx * dx + dy * dy + dz * dz;
                double dist = sqrt(d2);
                double mag = dt / (d2 * dist);
                double mj = b->mass[j];
                vxi -= dx * mj * mag;
                vyi -= dy * mj * mag;
                vzi -= dz * mj * mag;
                b->vx[j] += dx * mi * mag;
                b->vy[j] += dy * mi * mag;
                b->vz[j] += dz * mi * mag;
            }
            b->vx[i] = vxi;
            b->vy[i] = vyi;
            b->vz[i] = vzi;
        }
        for (int i = 0; i < 5; i++) {
            b->x[i] += dt * b->vx[i];
            b->y[i] += dt * b->vy[i];
            b->z[i] += dt * b->vz[i];
        }
    }
}

int main(int argc, char **argv) {
    int64_t steps = argc > 1 ? strtoll(argv[1], NULL, 10) : 500000;
    struct Bodies b = {
        .x = {0.0, 4.84143144246472090e+00, 8.34336671824457987e+00, 1.28943695621391310e+01, 1.53796971148509165e+01},
        .y = {0.0, -1.16032004402742839e+00, 4.12479856412430479e+00, -1.51111514016986312e+01, -2.59193146099879641e+01},
        .z = {0.0, -1.03622044471123109e-01, -4.03523417114321381e-01, -2.23307578892655734e-01, 1.79258772950371181e-01},
        .vx = {0.0, 1.66007664274403694e-03 * DAYS_PER_YEAR, -2.76742510726862411e-03 * DAYS_PER_YEAR, 2.96460137564761618e-03 * DAYS_PER_YEAR, 2.68067772490389322e-03 * DAYS_PER_YEAR},
        .vy = {0.0, 7.69901118419740425e-03 * DAYS_PER_YEAR, 4.99852801234917238e-03 * DAYS_PER_YEAR, 2.37847173959480950e-03 * DAYS_PER_YEAR, 1.62824170038242295e-03 * DAYS_PER_YEAR},
        .vz = {0.0, -6.90460016972063023e-05 * DAYS_PER_YEAR, 2.30417297573763929e-05 * DAYS_PER_YEAR, -2.96589568540237556e-05 * DAYS_PER_YEAR, -9.51592254519715870e-05 * DAYS_PER_YEAR},
        .mass = {SOLAR_MASS, 9.54791938424326609e-04 * SOLAR_MASS, 2.85885980666130812e-04 * SOLAR_MASS, 4.36624404335156298e-05 * SOLAR_MASS, 5.15138902046611451e-05 * SOLAR_MASS},
    };
    offset_momentum(&b);
    printf("%.9f\n", energy(&b));
    advance(&b, steps, 0.01);
    printf("%.9f\n", energy(&b));
    return 0;
}
