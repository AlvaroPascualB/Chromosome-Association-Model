#!/usr/bin/env python3
# Chromosome association model: chance expectation of CEN association (3D).
# See README.md for usage.

# Chance expectation of the association of a centromere (CEN) with its homologous CEN' and with any
# other locus of the homologous chromosome in a mouse spermatogonial nucleus (3D).
#
# MODEL
# -----
# 1. Nucleus: a sphere of radius R.
# 2. Chromosome territories: the 2n = 40 chromosomes (19 autosome pairs, X, Y) are spheres whose
#    volume is proportional to chromosome size (Mb). Together they occupy a fraction phi of the
#    nuclear volume: r_i = R * (phi * s_i / S)^(1/3), where s_i is the size of chromosome i and S
#    the sum of the 40 sizes. Territory centres are placed sequentially and at random (uniformly in
#    the ball of radius R - r_i) with a soft exclusion rule: the distance between the centres of two
#    territories must be >= f * (r_i + r_j) (f = 0: free overlap; f = 1: hard spheres).
# 3. Territory association: the two homologous territories are associated if they touch or overlap
#    (distance between centres <= r_i + r_j). It is required for locus association (see 5) but it is
#    not reported.
# 4. Loci: a locus representing a fraction c of its chromosome is a sphere that occupies a
#    fraction c of the volume of its territory (uniform chromatin density), i.e. radius
#    r_territory * c^(1/3). It is placed uniformly at random inside its territory (the whole locus
#    lies inside the territory). CEN is a locus of size cen_pct % of the chromosome.
# 5. Locus association: two loci of homologous chromosomes can only be associated if their
#    territories are associated (see 3). Given that, they are associated if the distance
#    between their surfaces (or centres) is <= threshold_um. No distance between a locus and a
#    territory is used as an association criterion.
# 6. Quantities:
#    (a) CEN associated with CEN' (homologous CEN).
#    (b) CEN associated with any other locus of the homologous chromosome: there is a locus of the
#        homologous chromosome, at any position inside its territory and different from CEN', whose
#        distance to CEN is <= threshold_um. (For a single locus placed at random, the probability
#        equals (a).) Same rule as (a): it requires associated territories.
# 7. Monte Carlo: n_nuclei independent nuclei are simulated. For each nucleus, n_draws random
#    positions of the loci are sampled and averaged. Results are the mean over nuclei and the
#    half-width of the 95% confidence interval (1.96 x standard error across nuclei).
#
# OUTPUT (all values are 3D, all nuclei)
# ---------------------------------------
# Probabilities (a) and (b) for CEN of the chosen chromosome, as % of all simulated nuclei.


import csv
import sys
import numpy as np

# ---------------------------------------------------------------
# PARAMETERS (example values; replace with measured values)
# ---------------------------------------------------------------
R_um = 4.97                   # nuclear radius (um)
phi = 0.4                     # fraction of the nuclear volume occupied by the 40 territories
f = 0.6                       # soft exclusion between territories (0 = free overlap, 1 = hard spheres)

chromosome = 1                # autosome analysed in Part 2 (1-19)
cen_pct = 5.67                # size of CEN as % of the chromosome

threshold_um = 1.0            # association distance (um)
measure_between = "surfaces"  # "surfaces": distance between locus surfaces; "centres": between centres

n_nuclei = 10000              # number of simulated nuclei
n_draws = 200                 # locus positions sampled per nucleus
seed = 1

# Chr size (Mb) of GRCm39.
# Order: autosomes 1 to 19.
sizes_autosomes_Mb = [195, 182, 160, 157, 152, 150, 145, 130, 124, 131,
                      122, 120, 121, 125, 104, 98, 95, 91, 61]
size_X_Mb = 169
size_Y_Mb = 91
output_prefix = "association_model"
# ---------------------------------------------------------------

rng = np.random.default_rng(seed)

# ----- Territories -----
sizes = np.array(sizes_autosomes_Mb * 2 + [size_X_Mb, size_Y_Mb], dtype=float)   # 0-18: copy A, 19-37: copy B, 38: X, 39: Y
n_chr = len(sizes)
r = R_um * (phi * sizes / sizes.sum()) ** (1 / 3)               # territory radii (um)
if r.max() >= R_um:
    raise ValueError("A territory is larger than the nucleus: reduce phi.")

# ----- Loci (CEN and any other locus of the chromosome) -----
a, b = chromosome - 1, chromosome - 1 + 19                      # the two homologous copies
r_loc = r[a] * (cen_pct / 100) ** (1 / 3)                       # radius of CEN and of any locus of the same size (um)
surfaces = (measure_between == "surfaces")


def random_points(shape, radius):
    # Uniform random points inside a ball of the given radius; output shape = shape + (3,).
    v = rng.normal(size=shape + (3,))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return v * radius * rng.random(shape + (1,)) ** (1 / 3)


def place_territories():
    centres = np.zeros((n_chr, 3))
    placed = []
    for i in rng.permutation(n_chr):
        for _ in range(20000):
            p = random_points((), R_um - r[i])
            if not placed or np.all(np.linalg.norm(centres[placed] - p, axis=1) >= f * (r[i] + r[placed])):
                break
        else:
            raise RuntimeError("Territories do not fit with these values of phi and f: reduce phi or f.")
        centres[i] = p
        placed.append(i)
    return centres


def loci_associated(diff):
    # diff: position differences (..., 3) between two loci of the same size. Returns bool array.
    d = np.linalg.norm(diff, axis=-1)
    if surfaces:
        d = d - 2 * r_loc
    return d <= threshold_um


def associated_with_any_other_locus(x, centre_terr, r_terr):
    # Is there a locus of the homologous chromosome, at any position and different from CEN',
    # within threshold_um of CEN (centre x)?
    #
    # Loci are spheres of radius r_loc that lie entirely inside the territory, so the centre of a locus
    # of the homologous chromosome can be anywhere in a ball of radius r_terr - r_loc around the
    # territory centre. The nearest possible locus centre is at max(|x - centre_terr| - (r_terr - r_loc), 0)
    # from x. The two loci are associated if that centre is at most threshold_um (centres) or
    # threshold_um + 2 * r_loc (surfaces) away. Excluding CEN' does not change the result: loci
    # form a continuum of positions, so removing the single position of CEN' leaves the nearest
    # possible locus unchanged.
    d_near = np.maximum(np.linalg.norm(x - centre_terr, axis=-1) - (r_terr - r_loc), 0.0)
    return d_near <= threshold_um + (2 * r_loc if surfaces else 0.0)


# ----- Simulation -----
q_a = np.zeros(n_nuclei)              # (a) CEN with CEN'
q_b = np.zeros(n_nuclei)              # (b) CEN with any other locus of the homologue

for i in range(n_nuclei):
    P = place_territories()

    # Loci can only be associated if the homologous territories are associated
    if np.linalg.norm(P[a] - P[b]) <= r[a] + r[b]:
        cen = P[a] + random_points((n_draws,), r[a] - r_loc)              # CEN (copy A)
        cen_h = P[b] + random_points((n_draws,), r[b] - r_loc)            # CEN' (copy B)
        q_a[i] = loci_associated(cen - cen_h).mean()
        q_b[i] = associated_with_any_other_locus(cen, P[b], r[b]).mean()


def mean_ci(x):
    # Mean (%) and half-width of the 95% CI (%) across nuclei.
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    return 100 * x.mean(), 100 * 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def cell(x):
    m, ci = mean_ci(x)
    return f"{m:6.2f} +/- {ci:4.2f}"


# ----- Report -----
cen_name = f"CEN{chromosome}"
cen_prime = f"{cen_name}'"
chr_prime = f"chr{chromosome}'"
header = [
    f"Python {sys.version.split()[0]}, NumPy {np.__version__}, seed = {seed}",
    f"Parameters: R = {R_um} um, phi = {phi}, f = {f}, threshold = {threshold_um} um ({measure_between}), "
    f"{n_nuclei} nuclei x {n_draws} draws",
    "Values are % of all nuclei (mean +/- half-width of the 95% CI), 3D.",
]
quantities = [
    (f"(a) {cen_name} with {cen_prime}", q_a),
    (f"(b) {cen_name} with any other locus of {chr_prime}", q_b),
]
lines = header + ["", f"CENTROMERE ASSOCIATION ({cen_name} = {cen_pct:g}% of chr{chromosome})"]
for label, q in quantities:
    lines.append(f"{label:<52}{cell(q):>18}")
text = "\n".join(lines)
print(text)

with open(f"{output_prefix}_results.txt", "w", encoding="utf-8") as fh:
    fh.write(text + "\n")

with open(f"{output_prefix}_centromere.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["quantity", "p_percent", "ci95"])
    for label, q in quantities:
        w.writerow([label, *[f"{v:.4f}" for v in mean_ci(q)]])
