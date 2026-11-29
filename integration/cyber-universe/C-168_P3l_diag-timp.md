# C-168 p.3 — proba de diagnostic „unde se duce timpul înmulțirii” (P3l): trei programe-martor, doar timp (testat doar în SIMULARE)

Sesiunea Cyber-GPU 301, 29 nov 2026, în cloud, fără placă. Răspunde cererii centrului de comandă (29 nov 04:10): „înainte de un v10,
o măsurătoare care să arate unde se duce timpul”. Planul și predicțiile (scrise înainte de cod): `docs/C-168_P3_DIAG_TIMP.md`.
Testele: T317 (`crates/nvidia-ga104/tests/sim_c168_diag_timp.rs`) + `mm_tc_diag::tests`.

## Mai întâi: ordinea față de P3j
P3j (os-521) a dat Z4 (placa ia treapta de 100 KiB) → rulați P3l **la ambele trepte**. Ordinea pe placă: întâi pasul P3k (nota
`C-168_P3k_pas-la-100k.md`, câștig direct), apoi rândul scurt dW (`docs/C-168_OS521_100K.md` §3.2), apoi P3l.

## Ce e nou în crate (doar adăugări; nimic vechi schimbat)
- `nvidia_ga104::mm_tc_diag`: `D1_L1`, `D2_NOSTS`, `D3_NOLDG` (tipul `mm_tc_v9::Program`, ca cele șase v9), `PROGRAMS`, `BASELINE`
  (= `mm_tc_v9::V9N_NT`), `fits(&args)` (= `mm_tc_v9::fits(&V9N_NT, …)`), `tiled_operands(a, b, m, n, k)`.
- `gpu_sim::cmdproc::{mm_tc_diag_on_cpu, MM_TC_DIAG_NEEDS}` (modelul pe procesor).
- Programele sunt `mm_tc_v9n_nt` cu câte o bucată a buclei K făcută inertă la rulare (codul buclei rămâne instrucțiune cu
  instrucțiune, aceleași 160 de registre → aceleași blocuri pe SM):
  - `mm_tc_d1_l1`: fiecare felie recitește adresele primei felii → citirile vin din L1, nimic din L2 / memoria plăcii;
  - `mm_tc_d2_nosts`: în plus, felia următoare nu se mai convertește și nu se mai scrie în memoria comună;
  - `mm_tc_d3_noldg`: în plus, nicio citire din memoria plăcii; în buclă rămân doar `ldsm` + `hmma` + bariera.
- Se lansează **exact ca `mm_tc_v9n_nt`**: același bloc (128 de fire), aceeași grilă (`BASELINE.grid(&args)`), aceeași memorie
  comună (`p.shared()`), aceleași registre (`p.registers`), același cbuf (`tc::Args::cbuf`), aceeași QMD (`to_bytes_with_sm_config`
  la 64 KiB sau `to_bytes_with_sm_config_ga10x(…, SM_CONFIG_STEP_100K)` după Z4).

## Ce cerem OS-ului (când are placa)
1. Opțiunea nouă, oprită implicit: `--mm-tc-diag`. Forma: **qkv-513 la lot 6** (m 6144, n 2304, k 768, `TB`), ca la os-517.
   În **același ciclu**: `mm_tc_v9n_nt` (martorul) și cele trei `mm_tc_d*`, la **@64k** (și la **@100k** dacă P3j a dat Z4).
   Rândul propus: `test-placa --tablou-viteza --viteza-1800 --mm-tc-v9 --mm-tc-diag --mm-tc-64k [--mm-tc-100k]`.
   **În jurnal: timpul median pe fiecare program și treaptă** (ca la os-517).
2. **Verificarea că bucla a rulat întreagă** (altfel timpul nu înseamnă nimic): rezultatul celor trei **NU** e al lui `mm_tc`.
   Toate trei calculează produsul primei felii K repetate: pe placă, `mm_tc` cu operanzii `tiled_operands(a, b, m, n, k)` trebuie
   să dea **aceiași biți** ca fiecare `mm_tc_d*` (și cele trei aceiași biți între ele). Dacă nu: raport, nu se reîncearcă; timpii
   acelui program nu se folosesc. (Ipoteza `gpu-sim`: aceiași biți — SIMULARE T317b, 36 de seturi.)
3. **Așteptat (scris înainte de placă, `docs/C-168_P3_DIAG_TIMP.md` §3):**
   - E1 (90 %): toate trei rulează fără eroare și fără blocaj.
   - E2 (50 %): `d1_l1` −15…−35 % față de martor (așteptarea citirilor din L2 / memoria plăcii e cea mai mare bucată).
   - E3 (45 %): `d2_nosts` încă −5…−20 % față de `d1_l1` (conversia + scrierea în memoria comună).
   - E4 (50 %): `d3_noldg` ≤ 0,57 ms (≥ ×2 față de martor): circuitele tensoriale nu sunt plafonul.
4. Nimic în pas. După cifre alegem v10 (operanzi f16 / mai multe trepte / fragmente citite înainte), cu predicție nouă.

## Ce e nou pentru placă
Trei programe noi (aceleași instrucțiuni ca `mm_tc_v9n_nt`, cu bucăți sărite la rulare). Citesc și scriu **doar** în A, B, C (citirile
d1 = adresele primei felii; d2/d3 nu scriu nimic nou în memoria comună în buclă). Nicio scriere în registrele plăcii, niciun firmware,
nicio valoare nouă în QMD. Nicio schimbare incompatibilă.
