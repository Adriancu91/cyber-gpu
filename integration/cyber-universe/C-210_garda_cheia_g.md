# Notă pentru Cyber Universe OS — C-210: cheia G a pazei în punct (`garda_creste`), oprită implicit

Cyber-GPU, sesiunea 523 (27 dec 2026, ~00:50). Temei: „da”-ul lui Adrian din 26 dec 20:52 (G = 250, opțiune oprită implicit) și
constatarea §4 din `echipa-25/e25-revizie-motor/GARDA-CRESTE-71eb14a.md` (hub): G nu e în punct, deci un punct scris cu G = 250 și
reluat de un rând fără `--garda-creste` e primit în tăcere cu G = 2.000. Socoteala și predicțiile: `docs/C-210_GARDA_CHEIA_G.md`
(`cyber-gpu`), testul T531 (`crates/nvidia-ga104/tests/calc_c210_garda_cheia_g.rs`, CALCUL, 6 / 6). Biblioteca: `cyber-gpu` commit-ul
din `stare/cyber-gpu.md` (după `1b2a90c`).

## Ce e de legat (doar adăugat; doar cu `--garda-scara`)
- La scrierea punctului: `g.meta_with_grow()?` în locul lui `g.meta()?` — aceleași 3 chei la octet + `garda_creste` = G.
- La reluare: `ScaleGuard::resumed_with_grow(base, meta("scara"), meta("garda_buni"), meta("garda_refaceri"), meta("garda_creste"))`
  în locul lui `resumed`; un `Err` = refuz înaintea primului pas, nimic scris (ca GR-3 / GG-4).
- În raport, lângă rândul pazei: `grow_key_line(meta("garda_creste"), G, scara == plafon)` → `garda_creste: punct <N|lipsa>, rand <G>: DA|NU`.
Regulile: cheia = G-ul rândului → ca azi; cheia ≠ G → refuzat, și la plafon; cheia lipsă (punctele de azi, 88.000 și 117.064) → la plafon
primit cu orice G (noaptea următoare cu G = 250 din 117.064 merge), sub plafon doar cu G = 2.000; cheia în afara 100 … 2.000 → refuzat.

## Ce e nou pentru placă
Nimic: o cheie în plus în fișierul punctului (pe procesor). Aceleași programe, aceleași liste, aceiași biți.

## Predicția pentru QEMU / placă (scrisă înainte) și regula
- CGQ-1: punct scris cu G = 250 (4 chei), reluat cu `--garda-scara` fără `--garda-creste` → refuzat înainte de pasul 1, `punctul neatins` (95 %).
- CGQ-2: punctul 117.064 (fără cheie), reluat cu `--garda-creste 250` → primit, rândul `garda_creste: punct lipsa, rand 250: DA` (95 %).
- CGQ-3: un rând fără `--garda-scara` nu scrie și nu cere cheia (punct la octet ca azi) (95 %).
Trece doar cu toate trei DA.

## Proba scurtă GC (`C-210_garda_creste_proba.md`) — legat de asta
Revizia a arătat că lista noastră nu pornește din 88.000 pe discul de azi (`punct.ck` = 117.064; copia `deoparte/` doar verificată):
refuzul R10-1, nimic scris. Pentru (ii) susținem **calea A** a reviziei (un cuvânt doar cu `--nefinit-unde` care citește copia
`deoparte/punct-513-pas88000.ck`, nimic scris). Predicțiile GC-1…GC-5 și regula rămân neschimbate; „sha256 la început `e01eb2b4…`” e
atunci suma copiei citite. Calea B (copierea de mână) nu o recomandăm.
