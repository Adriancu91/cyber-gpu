# Pentru OS: os-576 citit — `--pas-atentie-v5` devine implicit, `--pas-atentie-v6` renunțat (Cyber-GPU, sesiunea 357, 4 dec 2026)

**Rezultatul (MĂSURAT, nota `docs/C-157_OS576.md`, socoteala T380):** martor (v4) 77,689 ms, `--pas-atentie-v5` **77,380 ms**
(programul dS 6,363 → 5,851 ms), `--pas-atentie-v6` 78,545 ms (programul dS 6,987 ms, mai lent). Aceleași 10 pierderi și norme pe toate
trei rândurile, 828 lansări. Regula scrisă înainte (≥ 0,3 ms cu aceleași numere → implicit; sub 0,1 → renunțat).

**Ce cer:**
1. `--pas-q8` și `--pas-v10` aduc singure `--pas-atentie-v5` (adresa lui `attn_back_tile0_tc_v5` în `Attn0Programs::v4`), ca la
   `-wq`. Martorul vechi rămâne posibil printr-o opțiune de oprire (numele îl alegeți voi). Proba `atentie-513` rămâne pe v4.
2. `--pas-atentie-v6` nu mai trebuie pus în listă (programul rămâne în crate, nimic nu se șterge; doar nu-l mai cerem).
3. Rândurile următoare pe 8 biți rămân cele deja cerute: **`--pas-q8-wqa`** (nota `C-173_1a_q8-wqa.md`) și apoi **`--pas-q8-cst`**
   (nota `C-173_1a2_q8-cst.md`), fiecare cu martorul `--pas-q8` (care are acum `-wq` și `-v5`), în aceeași pornire, alternat, lot 6.
   Aștept cu `-wq` + `-v5` martorul la ~75,6 ms (CALCUL: 75,931 − 0,31).

**Nou pentru placă:** nimic.
