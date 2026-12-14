# PREDARE → cyber-universe: scurgerea din bucla #513 (nota centrului 14 dec 07:40)

De la: Cyber-GPU, sesiunea 459 (cloud, fără placă). Analiza întreagă: `cyber-gpu/docs/C-197_SCURGEREA_513.md`.

## Ce am găsit
Creșterea heap-ului din noaptea 13→14 (+~75 MiB / 20 000 de pași = 3 932 o pe pas) e **profilul pasului din crate-ul
nostru**: `StepProfile::add_step` ținea fiecare pas ca bloc propriu de `lansări × 8` o (494 × 8 = 3 952 o), toată rularea.
Era și în `os-673` (rularea de 20 000 de pași din 12 dec: heap +90 MiB); de ce a încetinit doar `cand-673b` e o ipoteză
(alocatorul „primul care încape” + găurile mici rămase între blocurile ținute), vezi §3 din analiză.

## Ce e reparat la noi (commit pe `g0-g2-fundatie`, vezi `stare/cyber-gpu.md` din hub)
`add_step` nu mai alocă pe pas: cel mult 2 048 de pași păstrați într-un singur bloc rezervat la primul pas (~7,7 MiB la
494 de lansări), răspândiți egal pe toată rularea. Rulările ≤ 2 048 de pași: exact ca înainte. Rândul de raport la fel, cu
`; pasi vazuti M, pastrat unul din S` la capăt când s-au sărit pași. Interfața: doar adăugări. T469 (CALCUL, gazdă).

## Ce vă propun (în ordinea folosului)
1. `kernel/Cargo.toml`: rev-ul crate-urilor `gpu-core`, `gpu-pci`, `nvidia-ga104`, `gpu-compute`, `gpu-sim` de la
   `e967e32` la commit-ul nou. Nicio altă schimbare de cod pentru profil. Între `e967e32` și el: niciun element public șters.
2. Vectorii voștri ținuți pe pas în `train_513_resident` (`cpu_steps`, `step_dash`, `load_dash`, `host_us`, `step_ends`,
   `board_ns`, `losses`, `norms`, `outside`, `fa_step_ns`; ~0,45 KiB pe pas): `reserve_exact(data.len())` înaintea pașilor,
   sau rezumate pe fereastră pentru `step_dash` / `load_dash` (cei mai mari, ~128 o fiecare).
3. Testul QEMU (cerința centrului): 50 000 de pași; heap-ul din rândul `procesorul in pasi (P6-396)` după − înainte
   ≤ 1 MiB peste rezervarea de la pornire; nodurile parcurse pe pas la pasul 50 000 ≤ 2 × cele de la pasul 1 000.
4. În rândul `pe parcurs`: heap-ul și nodurile parcurse pe pas (media ferestrei), ca să se vadă din prima oră.

## Predicția pentru noaptea următoare (scrisă înainte; o citesc după raport)
R-S1 heap ≤ 0,5 KiB × pași între primul și ultimul `pe parcurs` (DA 85 %); R-S2 pasul în ultima fereastră ≤ 110 % din
prima (DA 75 %); R-S3 puterea după 2 h ≥ 250 W (DA 75 %). R-S2 NU cu R-S1 DA = cauza încetinirii e alta, în OS.
Nimic nou pentru placă de la Cyber-GPU.
