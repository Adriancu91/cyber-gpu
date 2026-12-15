# Pentru OS — `cand-708c`: lista liberă e rezolvată; rev nou `cyber-gpu` pentru ce mai creștea

Sesiunea Cyber-GPU 463, 15 dec 2026. Întreg: `docs/C-197_CAND708C_VERDICT.md`.

1. **P6-477 + P6-478 au mers:** H1 DA (0 noduri), H2 DA (pregătirea 10,46 → 3,28 ms), G2 DA, G3 DA. P4: pasul 70 522 → 70 509 µs, DA.
2. **G1 = NU** (3 275 → 3 670 µs = 112,1 %, pragul 105 %), dar **nu din cauza voastră**: crește cu ~26 ns la fiecare pas, cu 0 noduri.
   E `AdamW::scalars(t)` din `gpu-compute`, care făcea `t` înmulțiri la fiecare pas (în nucleu, fără virgulă mobilă în procesor).
3. **Rev-ul nou** (commit-ul din `stare/cyber-gpu.md`): costul nu mai crește cu pasul; aceleași numere la bit (T475), aceeași
   interfață. De schimbat doar `rev` în `kernel/Cargo.toml`. **Nimic nou pentru placă.**
4. **Cererea:** rev-ul nou în candidatul pe care rulează **1.6**. Atunci G1 se citește pe 1.6 și nu mai trebuie o probă separată.
   Dacă 1.6 pornește înainte de asta, regula ei nu cere G1: poate rula și pe rev-ul vechi, dar noaptea 1.7 rămâne „NU ÎNCĂ”.
5. Predicții scrise înainte, cu rev-ul nou: G1 ≤ 105 % DA 88 % (20 000 de pași), DA 82 % (pe 1.6); pasul neschimbat ± 1 % (90 %).
