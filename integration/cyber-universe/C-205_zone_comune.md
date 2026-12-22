# C-205 p. 2 — completarea cerută de Kronos: cât cod nou trebuie în OS pentru 16 straturi și cât ține pasul

Sesiunea Cyber-GPU 479, 22 dec 2026, ~09:10–10:45 (ora României), în cloud, **FĂRĂ placă**. Comanda: C-205 p. 2 (Adrian, 21 dec
22:36), preluată de noi în sesiunea 478. Cererea: `stare/kronos.md` (22 dec 08:17), „De ce are nevoie de la ceilalți”:
**„Cyber-GPU (C-205 p. 2): cât cod nou trebuie în OS pentru 16 straturi și ce viteză pe pas ar avea.”**
Nota de bază (mărimile, memoria, pasul): `docs/C-205_MARIMEA_PE_PLACA.md` (T494). Testul nou: **T495**
(`crates/nvidia-ga104/tests/sim_c205_zone_comune.rs`, SIMULARE). Nimic de aici n-a rulat pe placă.

## 1. Pe scurt

- 16 straturi nu încap azi din cauza celor **3 copii ale zonelor lanțului** (~1,4 GiB la 16 straturi, 6 × 4). Copiile există
  pentru că **micro-lotul 0 lucrează pe alt plan** decât celelalte (gradientul scris direct în `acc`), deci are alte tabele,
  iar OS-ul n-a vrut să refolosească zonele fără să le verificăm noi (P6-366: „refolosirea lor între lanțuri n-a fost verificată
  de Cyber-GPU → NU o folosim”).
- **Ce am făcut acum (la noi, doar adăugări):** `Accum::micro_mixed_shared` — micro-lotul 0 lucrează pe **același plan** ca
  celelalte (gradientul în `g`), apoi o singură copie `acc = g` (programul de copiere, același ca la bucățile din 1.9, deja pe
  placă) — și `Accum::first_copy` (ce copie). Așa, partea dinaintea tăieturii e **aceeași listă la toate micro-loturile**, deci
  cele 4 lanțuri pot folosi **un singur set de zone și de tabele**, unul după altul — exact cum azi doi pași la rând folosesc
  aceleași zone. În SIMULARE: **aceleași greutăți, bit cu bit**, ca drumul de azi (§3).
- **Cât cod nou în OS** (estimarea noastră, OS-ul hotărăște): o opțiune nouă, oprită implicit (de ex. `--adunare-zone-comune`),
  ~60–120 de rânduri în `kernel/src/drivers/gpu_i14.rs` + un scenariu QEMU (§4). Niciun program nou pentru placă.
- **Pasul la 16 straturi** (DEDUS, ±15 %): **~356 ms** (~354 ms pasul + ~2 ms copia, nemăsurată) față de 273 ms azi; în 7 h,
  ~71 000 de pași (~875 M simboluri) față de ~92 000 (~1,13 G). Memoria rămasă la 16 straturi: **~300 MiB peste rezervă — la
  limită**: doar proba spune. La 12 straturi aceeași schimbare eliberează ~1,1 GiB (marja +671 → +1 788 MiB).

## 2. De ce erau copiile și de ce nu mai trebuie

- Azi (`Accum::micro_mixed`): micro-lotul 0 = lanțul pe o copie a planului cu `g = acc`; 1 … n−2 = lanțul pe `g`, apoi
  `acc = acc + g`; ultimul = lanțul pe `g`, apoi `g = acc + g` și optimizatorul. Tabelele „scrise o dată” din zonele lanțului
  (`-wqa` perechile dX / dW, `-cst` sumele pe coloane …) conțin adresa gradientului → la micro-lotul 0 sunt altele.
- Cu `micro_mixed_shared`: micro-lotul 0 = lanțul pe `g` (aceeași listă ca la celelalte, până la tăietură), apoi copia
  `acc = g` (`4 · n_params` octeți; copia e exactă, bit cu bit). Restul neschimbat. Suma iese aceeași: `acc` are după micro-lotul
  0 exact biții pe care drumul de azi îi scria direct acolo.
- De ce merg zonele pe rând: lanțurile din aceeași trimitere rulează în ordine pe același canal; fiecare lanț își scrie singur
  zonele de lucru (copiile int8, copiile f16 ale capului, dY-ul capului, maximele) înainte să le citească — la fel ca între doi
  pași de azi, care folosesc aceleași zone fără copii. Tabelele sunt aceleași, fiindcă planul e același.
- **De verificat de OS** (nu se vede din crate-urile noastre): că `chain(…)` nu scrie în zonele din VRAM nimic care ține de lotul
  micro-lotului (azi lotul trece prin aria lui și prin zona de comenzi `ctls_a`, care rămân câte una pe lanț).

## 3. Predicțiile Z1–Z4 (scrise ÎNAINTEA codului și a rulării; nu se schimbă după cifre)

Forma lui T415 (`antrenare mini`: vocabular 16 384, context 32, E 64, 4 capete, 2 straturi, lot 2 × 32, AdamW, S = 1024), ambele
planuri (`Plain`, `Fused`). Regula: fiecare Z e DA doar dacă toate verificările lui trec exact (egalitate, nu toleranță).

| Nr. | Ce | Regula | Predicția |
|---|---|---|---|
| Z1 | listele | la n = 2, 4, 8: `shared(i)` = `micro_mixed(i)` pentru i ≥ 1; `shared(0)` = partea dinaintea tăieturii a lui `shared(1)` (fără `adunare:acc`); nicio lansare din `shared(0)` nu atinge `acc`; la n = 1 = `step_mixed`; `first_copy` = (`g`, `acc`, 4 · n_params); refuzurile (n = 1, pasul 0, S greșit) | DA, 95 % |
| Z2 | biții | 3 pași × n micro-loturi (n = 2, 4), loturi diferite: pierderile, normele, greutățile **și** `acc` la sfârșit identice la bit cu drumul de azi | DA, 85 % |
| Z3 | copia | după micro-lotul 0 + copie: `acc` = `g` la bit, iar `acc` = ce scrie drumul de azi în `acc` după micro-lotul 0 | DA, 90 % |
| Z4 | mărimile Kronos | `first_copy` acceptat la 12, 16, 20 de straturi × E 768, lot 6 (4 · n_params multiplu de 16, `acc` fără suprapunere) | DA, 95 % |

## 4. Ce ar avea de făcut OS-ul (estimarea noastră; planul și codul sunt ale OS-ului, cu „da”)

1. O opțiune nouă, oprită implicit (nume la alegerea OS-ului), valabilă doar cu adunarea (`--adunare-loturi-4`).
2. Cu ea: **nu se mapează** cele n − 1 copii (`zs_a`, `second_copy`); toate lanțurile primesc `z1` și `tabs1`; zonele de comenzi
   `ctls_a` (în RAM) rămân câte una pe lanț, ca azi.
3. Lanțul A0 se face pe `plan` (fără `pa.g = acc.acc`), iar după partea lui se pune **o copie** din `Accum::first_copy` cu
   `transfer::copy_cbuf` / `copy_qmd` și `ctx.copy_va` — exact cum se pune azi copia pierderilor lotului A (același program).
4. Rândul de raport al adunării: „zone comune, 0 copii, copia g → acc … KiB”.
5. Scenariul QEMU: K pași cu opțiunea și K pași fără, aceleași greutăți la bit (ca `kronos-gpu-antrenare-513-q8-adunare`).

Mărimea: pașii 2–4 ating doar blocul adunării din `gpu_i14.rs` (rândurile ~16 570–16 620 și ~17 964–18 060 la `898b777b`);
estimarea noastră ~60–120 de rânduri. Apoi, separat, **16 straturi** înseamnă doar altă formă (`Arch`) dată acelorași funcții:
toate programele lanțului rămân (mai multe lansări ale acelorași programe), fără registre noi.

## 5. Pasul și memoria (din T494, aceleași etichete)

| Forma | Marja azi (3 copii) | Marja cu zone comune | Pasul (DEDUS) | Simboluri în 7 h |
|---|---|---|---|---|
| 12 straturi × 768, 6 × 4 | +671 MiB (MĂSURAT ~650) | +1 788 MiB | 273 ms (MĂSURAT) + ~1,5 ms copia | ~1,13 G |
| **16 straturi × 768, 6 × 4** | −1 091 MiB (nu încape) | **+303 MiB (la limită)** | **~356 ms** | ~0,87 G |
| 20 straturi × 768, 6 × 4 | −2 852 | −1 182 (nu încape) | — | — |

Copia `acc = g`: 4 · n_params octeți citiți + scriși (16 straturi: 2 × 505,6 MB). Nemăsurată pe placă ca VRAM → VRAM; la
350–550 GB/s (DEDUS, banda plăcii e 608 GB/s) iese 1,8–2,9 ms pe pas, sub 1 %.

## 6. Ce e nou pentru placă

Nimic de la noi: niciun program nou (copia e programul din 1.9), niciun registru, nicio comandă. Dacă Adrian alege 16 straturi și
OS-ul face opțiunea, scriem predicția și regula probei **înaintea** primei cifre (ca la 1.4: memoria rămasă, pașii, greutățile
numere, pasul în bandă).

## 7. Rezultatul (după rulare)

`cargo test --release -p nvidia-ga104 --test sim_c205_zone_comune` (SIMULARE, 22 dec, sesiunea 479): **4 / 4 PASS**.

| Nr. | Rezultat | Predicția |
|---|---|---|
| Z1 | **DA** — la n = 2, 4, 8, ambele planuri: aceeași listă înaintea tăieturii la toate micro-loturile; 1 … n−1 = cele de azi; n = 1 = `step_mixed`; copia (`g`, `acc`, 4 · n_params); refuzurile | împlinită |
| Z2 | **DA** — 3 pași, n = 2 și 4, ambele planuri: pierderile, normele, greutățile și `acc` identice la bit (0 cuvinte diferite) | împlinită |
| Z3 | **DA** — după micro-lotul 0 + copie, `acc` = `g` și = `acc`-ul de azi, la bit | împlinită |
| Z4 | **DA** — copia acceptată: 12 straturi 392,1 MB, 16 straturi 505,5 MB, 20 de straturi 618,9 MB (n_params 98 032 128 / 126 383 616 / 154 735 104) | împlinită |

Etichetă: SIMULARE (modelul `gpu-sim`); nu e dovadă pe placă. Pe placă rămâne de văzut, după codul OS: memoria rămasă (la 16 straturi
~300 MiB, la limită) și pasul.
