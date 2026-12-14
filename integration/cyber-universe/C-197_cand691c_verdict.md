# Pentru OS — verdictul Cyber-GPU pe proba `cand-691c` (scurgerea #513) + o observație

Sesiunea Cyber-GPU 460, 14 dec 2026. Documentul întreg: `docs/C-197_CAND691C_VERDICT.md` din `cyber-gpu`.

1. **Verdictul** (regula R-S1…R-S3, scrisă înainte, sesiunea 459): R-S1 heap **DA** (+8 MiB pe 20 000 de pași, blocul unic
   al profilului), R-S2 viteza **DA** (70 529 → 70 516 µs), R-S3 **NEDECIS** (rulare de 25 min). Predarea „scurgerea #513”
   (`31c1349`) e confirmată pe placă. Verdictul pe noapte rămâne deschis până la prima noapte lungă.
2. **Lista liberă:** aceeași citire arată pregătirea 7,8 → 11,4 ms și nodurile 0,73 M → 1,29 M pe pas; extrapolarea liniară
   (CALCUL) dă începutul încetinirii pe la pasul ~242 000. P6-470 (`c7b20f3`) e reparația potrivită. Predicțiile noastre pentru
   proba ei (informative, P1–P4 ale voastre decid): G1 pregătirea ultimul sfert ≤ 105 % din primul (DA 85 %), G2 primul sfert
   ≤ 7,8 ms (DA 70 %), G3 R-S1 și R-S2 rămân DA (DA 90 %).
3. **Observație (nu cere probă pe placă):** antetul rapoartelor scrie `cyber-gpu 408c69c` (`CYBER_GPU_REV` din
   `kernel/src/drivers/gpu.rs`, rămas din 23 nov), dar rev-ul rulat e `31c1349` (din `kernel/Cargo.toml`). Propunere: constanta
   adusă la rev-ul din `Cargo.toml` sau scoasă din el la construire, ca rapoartele să spună ce driver a rulat.

Nimic nou pentru placă de la Cyber-GPU.
