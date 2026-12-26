# --- 1. Setup Loop Parameters ---
variable        max_loops equal 10
variable        i loop ${max_loops}
label           loop

# Clear memory completely at the start of EVERY loop iteration
clear

# --- 2. Re-initialize Environment (Must happen after 'clear') ---
units           metal
boundary        p p p
atom_style      atomic

# --- 3. Read Geometry / Define Simulation Box ---
read_data       /home/bakridi/cuda_dev/addiv.dat extra/atom/types 1
change_box      all ortho

# --- 4. Define Potential Settings ---
pair_style      hybrid eam/alloy lj/cut 10.0
pair_coeff      * * eam/alloy /home/bakridi/cuda_dev/lammps/potentials/Cu_mishin1.eam.alloy Cu NULL
# shortcut: lj/cut for C-C lacks covalent bonding; swap to tersoff/airebo if modeling C-C clusters
pair_coeff      1 2 lj/cut 0.02578 3.0825
pair_coeff      2 2 lj/cut 0.00284 3.40
mass            1 63.546
mass            2 12.011

neighbor        2.0 bin
neigh_modify    delay 0 every 1 check yes

# --- 5. Computes (Initialized Before Minimization) ---
compute         pot_energy all pe/atom
compute         cnt all cna/atom 3.46
compute         dd all displace/atom

# --- 6. Energy Minimization (Relaxation Part 1) ---
thermo          10
thermo_style    custom step temp pe etotal press
min_style       cg
minimize        1.0e-6 1.0e-8 1000 10000

# --- 7. MD Dynamic Relaxation (Relaxation Part 2) ---
timestep        0.002
velocity        all create 300.0 4928459 rot yes dist gaussian

fix             ape all ave/atom 1 1 1000 c_pot_energy
dump            1 all custom 1000 dump.minimize.${i} type id x y z c_cnt f_ape vx vy vz c_dd[4]
dump_modify     1 pad 6

fix             1 all npt temp 300.0 300.0 0.1 iso 0.0 0.0 1.0
run             1000
unfix           1

# --- 8. Save Data & Manage Loop ---
print           "Finished relaxation loop iteration: $i"
write_data      relaxed.dat

next            i
jump            SELF loop

print           "All ${max_loops} relaxation loops completed successfully!"
