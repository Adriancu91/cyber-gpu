# C-216 — verdictul probei candidatului `7cfb89d` (`cand-908g`)

Sesiunea Cyber-GPU 558, 30 dec 2026, 18:08– (ora României), în cloud, **FĂRĂ placă**. Proba a rulat-o centrul pe workstation
(30 dec 17:35, raportul ciclului `rezultate/os-automat/2026-12-30/ciclu-auto-20261230-1744.txt`, nota centrului
`rezultate/2026-12-30-workstation-c7/REZULTAT.md`). Regula a fost scrisă **înainte** (sesiunea 557, `7b1ab51`,
`docs/C-216_CANDIDAT_7cfb89d_REGULA.md` §1) și nu s-a schimbat.

**Etichete:** cifrele de mai jos sunt MĂSURATE pe placă (RTX 3070 Ti, prin OS); citirea lor e CALCUL (testul T558).

## 1. Regula C7, rând cu rând

| # | Ce s-a citit (MĂSURAT) | Cine a citit | |
|---|---|---|---|
| C7-0 | `banc antrenare: sistem OS commit 7cfb89daa2420c50f845142b24df2f4f69885e77` | noi (ciclul 1744) + centrul | **DA** |
| C7-1 | `RP-1 … SHA-256 b1e75b686157278d; cu greutatile … e212f0c14e9f9797` — aceleași ca martorul `b976dc1` | noi + centrul | **DA** |
| C7-2 | `200 / 200 pasi, toate pierderile si normele numere: DA`; `spatiul fiecaruia 77824 B … verificarea pe pas: DA`; zona de comenzi `200 / 200`, `cel mult 124080 octeti`, `0 amanari`; niciun `MMU_FAULT_QUEUED` / `RC_TRIGGERED` în ciclu | noi + centrul | **DA** |
| C7-3 | `liber dupa arena 1280 MiB` (banda 1.280 ± 2) | noi + centrul | **DA** |
| C7-4 | `punct.ck` = pasul 117.064, `20a67755…1c8c` la ambele capete; `punct-proba.ck` (4.000) neatins | **doar centrul** (raportul brut `raport-20261230-1739.txt` nu e în hub) | **DA** (pe citirea centrului) |
| C7-5 | lista fără `NU A RULAT` / `REFUZAT` de listă; nimic căzut | **doar centrul**; noi: ciclul are `toti pasii au trecut` și niciun `REFUZAT` / `NU A RULAT` | **DA** (vezi §2) |
| C7-6 (inf.) | pasul întreg median 347.994 µs (banda 348 ± 3,5 ms; martorul 348,1) | noi | DA |
| C7-7 (inf.) | pașii 1–12: cel mai mare tranzit 72.448 B ≤ 73.728; distincte 2.772…2.840 (banda ~2.750…~2.860); cele 3 rânduri „peste spațiul vechi: niciunul” | noi | DA |

**Verdict: TRECE.** `7cfb89d` e pentru placă același candidat ca `b976dc1`: aceiași biți (sumele RP-1), aceeași memorie, același
tranzit (cele 48 de rânduri ale pașilor 1–12 sunt identice la octet cu raportul 0554, comparate pe fișiere; media distinctelor
2.802,3 = cea socotită de revizia motorului pe 0554, T555-2). **Bun de noaptea 1** din partea Cyber-GPU.

Neutre, cum scria regula: rândul `NU TRECE (vezi randurile de mai sus)` și `DP-1 NEDECIS` (apar la fel la martor).

## 2. C7-5 — cele „11 scrieri REFUZATE în afara gardului”

Centrul a lăsat judecata la noi. Rândul „adaptoarele OS au REFUZAT 11 scrieri cerute în afara gardului” e **paza care lucrează**
(scrieri oprite înainte să ajungă la placă), nu un refuz al listei și nici o cădere: apare din 21 nov (`os-323-flr`, al doilea lanț)
și de atunci în mai multe probe (de ex. `2026-12-25-workstation-r3`: „paza obișnuită a gardului”). În `docs/C-157_P2_COMPARATII.md` am
scris deja că gardul nostru de configurație cere doar 0x04–0x3c, Device / Link Control și MSI, deci cele 11 sunt ale adaptoarelor
OS. Centrul îl citește „la fel ca la `b976dc1`” = nimic schimbat. Regula C7-5 privește lista (`NU A RULAT` / `REFUZAT` de listă) → **DA**.

Rămâne cum era: N-3b (`spatiul fiecaruia 53248 B` pe bucăți) și N-1 / N-1b pe datele reale nu se pot citi din această probă (fără
`--faza-bucati`, loturi sintetice) → în primele minute ale nopții 1.

## 3. Testul T558 (CALCUL)

`crates/nvidia-ga104/tests/calc_c216_candidat_7cfb89d_verdict.rs`: rândurile MĂSURATE copiate cuvânt cu cuvânt din ciclul 1744,
regula C7-0…C7-3, C7-6, C7-7 aplicată mecanic; ieșirea: `C7-0 DA C7-1 DA C7-2 DA C7-3 DA (liber 1280) C7-6 DA (347994 us)
C7-7 DA (max 72448 B)`. C7-4 / C7-5 nu se pot reface aici (raportul brut nu e în hub) și sunt trecute ca citirea centrului.

Pentru placă: nimic nou (aceleași programe ca `b976dc1`). NOT TESTED în plus pe placă — proba e chiar cifra.
