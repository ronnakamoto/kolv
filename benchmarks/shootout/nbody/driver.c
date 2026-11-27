#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define PI 3.141592653589793
#define SOLAR_MASS (4.0 * PI * PI)
#define DAYS_PER_YEAR 365.24

typedef void (*KolvForeignDeleter)(void *ctx, uint8_t *data, size_t len);
extern void *kolv_foreign_buf_new(uint8_t *data, size_t len, KolvForeignDeleter d, void *ctx);
extern void kolv_foreign_buf_release(void *buf);

extern void kolv_nbody_offset_momentum(void *vx, void *vy, void *vz, void *mass);
extern double kolv_nbody_energy(void *x, void *y, void *z, void *vx, void *vy, void *vz, void *mass);
extern void kolv_nbody_advance(
    int64_t steps,
    double dt,
    void *x,
    void *y,
    void *z,
    void *vx,
    void *vy,
    void *vz,
    void *mass
);

int main(int argc, char **argv) {
    int64_t steps = argc > 1 ? strtoll(argv[1], NULL, 10) : 500000;

    double x[5] = {
        0.0,
        4.84143144246472090e+00,
        8.34336671824457987e+00,
        1.28943695621391310e+01,
        1.53796971148509165e+01,
    };
    double y[5] = {
        0.0,
        -1.16032004402742839e+00,
        4.12479856412430479e+00,
        -1.51111514016986312e+01,
        -2.59193146099879641e+01,
    };
    double z[5] = {
        0.0,
        -1.03622044471123109e-01,
        -4.03523417114321381e-01,
        -2.23307578892655734e-01,
        1.79258772950371181e-01,
    };
    double vx[5] = {
        0.0,
        1.66007664274403694e-03 * DAYS_PER_YEAR,
        -2.76742510726862411e-03 * DAYS_PER_YEAR,
        2.96460137564761618e-03 * DAYS_PER_YEAR,
        2.68067772490389322e-03 * DAYS_PER_YEAR,
    };
    double vy[5] = {
        0.0,
        7.69901118419740425e-03 * DAYS_PER_YEAR,
        4.99852801234917238e-03 * DAYS_PER_YEAR,
        2.37847173959480950e-03 * DAYS_PER_YEAR,
        1.62824170038242295e-03 * DAYS_PER_YEAR,
    };
    double vz[5] = {
        0.0,
        -6.90460016972063023e-05 * DAYS_PER_YEAR,
        2.30417297573763929e-05 * DAYS_PER_YEAR,
        -2.96589568540237556e-05 * DAYS_PER_YEAR,
        -9.51592254519715870e-05 * DAYS_PER_YEAR,
    };
    double mass[5] = {
        SOLAR_MASS,
        9.54791938424326609e-04 * SOLAR_MASS,
        2.85885980666130812e-04 * SOLAR_MASS,
        4.36624404335156298e-05 * SOLAR_MASS,
        5.15138902046611451e-05 * SOLAR_MASS,
    };

    void *fx = kolv_foreign_buf_new((uint8_t *)x, 5, NULL, NULL);
    void *fy = kolv_foreign_buf_new((uint8_t *)y, 5, NULL, NULL);
    void *fz = kolv_foreign_buf_new((uint8_t *)z, 5, NULL, NULL);
    void *fvx = kolv_foreign_buf_new((uint8_t *)vx, 5, NULL, NULL);
    void *fvy = kolv_foreign_buf_new((uint8_t *)vy, 5, NULL, NULL);
    void *fvz = kolv_foreign_buf_new((uint8_t *)vz, 5, NULL, NULL);
    void *fm = kolv_foreign_buf_new((uint8_t *)mass, 5, NULL, NULL);

    kolv_nbody_offset_momentum(fvx, fvy, fvz, fm);
    printf("%.9f\n", kolv_nbody_energy(fx, fy, fz, fvx, fvy, fvz, fm));
    kolv_nbody_advance(steps, 0.01, fx, fy, fz, fvx, fvy, fvz, fm);
    printf("%.9f\n", kolv_nbody_energy(fx, fy, fz, fvx, fvy, fvz, fm));

    kolv_foreign_buf_release(fx);
    kolv_foreign_buf_release(fy);
    kolv_foreign_buf_release(fz);
    kolv_foreign_buf_release(fvx);
    kolv_foreign_buf_release(fvy);
    kolv_foreign_buf_release(fvz);
    kolv_foreign_buf_release(fm);
    return 0;
}
