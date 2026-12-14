# C-197 — scurgerea din bucla #513 (nota centrului 14 dec 07:40)

Scris: 2026-12-14, sesiunea Cyber-GPU 459 (cloud, FĂRĂ placă). Cod: `nvidia_ga104::train_profile` (`PROFILE_KEEP_STEPS`,
`StepProfile::with_keep`, `keep`, `steps_seen`; adăugate; `add_step` fără bloc nou pe pas), T469 (CALCUL, 4/4) + testul
din modul `kept_steps_evenly_spread`. Nimic nou pentru placă.

## 1. Ce a cerut centrul și ce cifre avem
Nota 07:40: noaptea 13→14 (`cand-673b`) oprită de mână ~07:30; ultimul punct bun = pasul 220 000. **Pasul crește liniar
cu heap-ul:** 71 ms la 20 000 → 379 ms la 220 000, heap 404 → 1 249 MiB (**+~75 MiB / 20 000 de pași**). Cerința: găsiți
și reparați ce se alocă pe pas și nu se eliberează, cu test în QEMU (heap constant pe 50 000 de pași).

## 2. Cine ține memoria: profilul pasului — codul NOSTRU (Cyber-GPU)
- +75 MiB / 20 000 de pași = **3 932 de octeți pe pas** (CALCUL din cifrele centrului).
- Lanțul implicit are **494 de lansări** pe pas (MĂSURAT: rândul `profilul pasului … 494 lansari` din rulările de 1 000,
  20 000 și 26 000 de pași, `rezultate/os-automat/2026-12-1x/`).
- `StepProfile::add_step` (crate-ul `nvidia-ga104`, la noi) făcea `self.steps.push(ns.to_vec())`: **un bloc nou de
  494 × 8 = 3 952 de octeți la fiecare pas, ținut toată rularea**. 3 952 ≈ 3 932: e toată creșterea, la 0,5 % (CALCUL).
- OS-ul îl cheamă la fiecare pas (`pr.add_step(&step_ns)`, `gpu_i14.rs`, în bucla `train_513_resident`), cu versiunea
  noastră `e967e32` fixată în `kernel/Cargo.toml` (citit doar).
- Restul vectorilor OS ținuți pe pas (citit doar în `gpu_i14.rs`): `cpu_steps` 72 o, `step_dash` + `load_dash` 2 × ~128 o,
  `host_us`, `step_ends`, `board_ns`, `losses`, `norms`, `outside` 4 × 8 o — **~0,45 KiB pe pas**, în câțiva vectori mari
  care se dublează (nu un bloc pe pas). Sunt creștere, dar nu „mozaic”.
- **Scurgerea e veche, nu nouă:** rularea de 20 000 de pași din 12 dec 07:46 (MĂSURAT) are heap-ul 290 → 380 MiB
  (+90 MiB = 4,6 KiB pe pas = profilul + vectorii de mai sus). Noaptea 12→13 (`os-673`) avea aceeași creștere și n-a
  încetinit; noaptea 13→14 (`cand-673b`) a încetinit.

## 3. De ce a încetinit abia în noaptea 13→14 (IPOTEZĂ, nedovedită)
Alocatorul OS (`mem/heap.rs`, citit) e „primul care încape” pe o listă ordonată după adresă, parcursă de la început la
fiecare alocare. Blocurile de 3 952 o ținute pe viață se așază printre temporarele pasului; când temporarele se eliberează,
rămân găuri mici între blocurile ținute. O alocare mai mare decât găurile le parcurge pe toate → costul crește cu numărul
de pași (ipoteza D2 din `C-197_NOAPTE_1314_PUTERE_MICA.md`). În 12→13 nodurile parcurse pe pas au stat pe loc
(MĂSURAT, 12 dec 07:46: 421 027 la pasul 1 000, 494 638 la pasul 19 000). Ce s-a schimbat între cele două construcții:
P6-444 a scos cele 2 texte mici ținute pe pas (verdictul ceasului, acum `Cow`); bănuiala mea e că acele texte mici
**umpleau** găurile mici, iar fără ele găurile se strâng. Nu am cifre care să o dovedească (rândurile pe pas ale nopții
s-au pierdut la resetul de mână). Oricum ar fi, fără blocul ținut pe pas găurile nu mai au ce să le fixeze.

## 4. Reparația din Cyber-GPU (commit-ul acestei sesiuni, pe `g0-g2-fundatie`)
- Pașii păstrați stau acum **într-un singur bloc**, rezervat la primul pas: `PROFILE_KEEP_STEPS` = 2 048 de pași ×
  lansări × 8 o (**~7,7 MiB la 494 de lansări**, o dată pe rulare).
- Când blocul e plin, pleacă în loc unul din doi pași păstrați și se ia doar fiecare al 2-lea, al 4-lea, … pas de acolo
  încolo: medianele rămân pe pași **răspândiți egal pe toată rularea** (primul pas mereu printre ei).
- O rulare de cel mult 2 048 de pași păstrează **fiecare pas, ca înainte** (probele 1.4 de 200 de pași, martorul de 1 000).
- Rândul raportului rămâne același (`profilul pasului (placa, median pe N pasi cititi intregi): X us, L lansari`); dacă nu
  s-a păstrat fiecare pas, se adaugă la capăt `; pasi vazuti M, pastrat unul din S` (cititorul nostru `parse_profiles`
  îl sare).
- Bonus: la capătul unei nopți, rândurile profilului făceau ~50 de grupe × 400 000 de pași × 494 de lansări ≈ 10¹⁰
  operații cu blocul întreg în memorie; acum ≤ 2 048 de pași.
- Interfața: doar adăugări (`PROFILE_KEEP_STEPS`, `with_keep`, `keep`, `steps_seen`); `steps()` = pașii păstrați (pe
  care e mediana, ca și până acum). `with_keep(0)` = vechiul fel (toți pașii; acum tot într-un singur vector).
- **T469 (CALCUL, gazda, 4/4):** cu un alocator care numără, 50 000 de pași după primul fac < 1 000 de alocări în tot
  procesul de test (alte teste rulează alături) și < 16 MiB — înainte ar fi fost ≥ 50 000 de alocări și ~190 MiB; rulările
  scurte dau exact aceleași rânduri ca vechiul fel; 400 000 de pași cu pasul crescând dau mediana la ≤ 256 ns de cea
  adevărată, iar rândul raportului se citește înapoi. Testul din modul: pașii păstrați sunt 0, S, 2S, …, blocul nu se
  realocă niciodată.

## 5. Ce rămâne pentru OS (propunere; nota `integration/cyber-universe/C-197_scurgerea_513.md`)
1. **`kernel/Cargo.toml`: rev-ul celor 5 crate-uri `cyber-gpu` de la `e967e32` la commit-ul acestei sesiuni.** Nicio altă
   schimbare de cod nu e necesară pentru profil (aceleași nume, aceleași apeluri).
2. Ceilalți vectori ținuți pe pas (§2, ~0,45 KiB pe pas): `reserve_exact(data.len())` înaintea pașilor (un bloc fiecare,
   fără dublări) sau rezumate pe fereastră în loc de toți pașii (`step_dash` / `load_dash` sunt cei mai mari). La 400 000
   de pași, rezervarea înseamnă ~180 MiB o dată, la pornire.
3. Testul QEMU cerut de centru: 50 000 de pași (SIMULARE) — rândul `procesorul in pasi (P6-396)`: heap-ul după pași −
   înainte ≤ 1 MiB peste ce s-a rezervat la pornire, iar nodurile parcurse pe pas la pasul 50 000 ≤ 2 × cele de la pasul
   1 000.
4. Rândul `pe parcurs` (la fiecare punct de control) cu heap-ul și nodurile parcurse pe pas (propus deja în nota 458, §6.2):
   noaptea următoare se vede pe telefon din prima oră dacă mai crește ceva.

## 6. Verdictele nopții 13→14 (după regulile scrise ÎNAINTE)
- **D1–D3** (`C-197_NOAPTE_1314_PUTERE_MICA.md` §4): **NEDECISE** — rândurile `procesorul in pasul` apar doar în raportul
  de la sfârșit, care nu există (reset de mână). Începutul încetinirii: nedecis după regulă (rândurile `pe parcurs` nu sunt
  în hub); cifra centrului (71 ms la pasul 20 000) e compatibilă cu predicția 40 000–60 000, nu o dovedește.
- **3.8** (`C-198_3.8_VERDICT_NOAPTE.md`): **N1 NEDECIS** (lipsește `kw ceas termic rezumat`; clipele agentului arată cel
  mult 67 °C și fără 0x20 / 0x40, informativ), **N2 NU** (heap 404 → 1 249 MiB, +845 MiB > 64 MiB; predicția mea DA 75 % a
  fost greșită), **N3 NEDECIS** (fără rândul `REZULTAT`: oprită de mână), **N4 nedecis**. Noaptea **nu are verdict**
  (N1 și N3 nedecise): 0 din 7 nopți cu verdict.

## 7. Predicția pentru noaptea următoare (scrisă ÎNAINTE; regula R-S1…R-S3)
Pe o construcție OS cu rev-ul nou (punctul 5.1), același rând de noapte (lot 6, `ore-max`), din rândurile `pe parcurs` /
`procesorul in pasi`:
- **R-S1** heap: creșterea de la primul la ultimul rând `pe parcurs` ≤ 0,5 KiB × pașii dintre ele (doar vectorii OS de la
  §2; ≤ 64 MiB dacă OS-ul face și 5.2). **DA 85 %.**
- **R-S2** viteza: pasul întreg mediu în ultima fereastră ≤ 110 % din prima fereastră. **DA 75 %** (rămâne o îndoială: dacă
  ipoteza din §3 e greșită, încetinirea are altă cauză în OS).
- **R-S3** puterea plăcii după 2 h ≥ 250 W (clipele agentului; noaptea 12→13: 277–279 W). **DA 75 %.**
Dacă R-S2 iese NU cu R-S1 DA: profilul nu era cauza încetinirii; urmează rândurile pe pas (D1–D3) ale acelei nopți.
