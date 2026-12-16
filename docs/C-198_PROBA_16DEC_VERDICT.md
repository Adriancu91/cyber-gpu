# C-198 — verdictele probelor din 16 dec: 1.4 (memoria) TRECE, 2.4 (ecranul) NU încă; 1.6 n-a rulat și de ce

Sesiunea 465 (16 dec 2026, 12:06–, cloud, fără placă). Regulile au fost scrise pe 13 dec, ÎNAINTEA probelor:
`C-198_1.4_LOT6_ADUNARE4.md` §4 (R1–R3) și `C-198_2.4_ECRAN_IN_ANTRENARE.md` §6 (E1–E4). Niciun prag schimbat.
Citirea mecanică: `c198_lot::judge`, `c198_ecran::judge`, `c201_k1::judge`; T476, T477, T478.

Rapoartele (MĂSURAT, hub `rezultate/os-automat/2026-12-16/`); rândurile folosite sunt copiate neschimbate în `tests/date/`:

| Proba | Raport | SHA-256 |
|---|---|---|
| 1.4, `cand-708d` (`9f9280c`) | `ciclu-auto-20261216-1052.txt` | `a16dda4fcc41a163e9a3d1132c395a5c5c41bf25f0cf3aeebc0db028e315d5b2` |
| 2.4, `cand-708d` | `ciclu-auto-20261216-1059.txt` | `cf0705e122d26d329bebb28c195ff4dcc556841735843503ff9c7d0240a435c0` |
| 1.6, `cand-708a` (`31cf17b`) | `ciclu-auto-20261216-1123.txt` | `6a56dffd1e39d6e34262366cb4c988fba3e210dbe2be211e93b1adc404a19820` |

## 1. Pasul 1.4 (lot 6 × adunare 4): TRECE

| Regula | Cifra (MĂSURAT) | Verdict | Predicția |
|---|---|---|---|
| **R1** memoria | 3 copii × 381 392 KiB (372,5 MiB); 2 024 MiB liberi înainte → ~906 MiB după | **DA** | DA 90 %, 860–930 MiB: împlinită |
| **R2** rularea | 200 / 200, 0 nenumere, `TRECE` | **DA** | DA 80 %: împlinită |
| **R3** viteza (informativ) | placa 271 974 µs (45 180 simb/s); pasul întreg 271 705 µs | **în bandă** | 271,1 ms prezis, diferență +0,3 % |

Forma lui Kronos (24 de ferestre pe pas) încape și merge pe placă.

## 2. Pasul 2.4 (ecranul viu): antrenarea nu încetinește, dar ecranul pierde cadre → NU trece încă

| Regula | Cifra (MĂSURAT) | Verdict | Predicția |
|---|---|---|---|
| **E1** pasul întreg B / A ≤ 1 010 ‰ | 1 002 ‰ | **DA** | DA 85 %: împlinită |
| **E2** în fiecare bloc B cadre ≥ 90 %, niciun gol > 1 s | 19/38, 18/37, 22/37, 23/37 = **82 din 149 (55 %)**; golul cel mai lung 310 ms | **NU** | DA 80 %: **greșită** |
| **E3** rularea | 400 / 400, 0 nenumere, `TRECE` | **DA** | DA 95 %: împlinită |
| **E4** placa B / A (informativ) | 1 002 ‰ (bandă 998–1 002) | în bandă, la margine | în bandă 85 % |

- Regula cere E1, E2 și E3. **E2 = NU, deci 2.4 nu trece pe partea noastră.** Nota centrului („2.4 TRECE”) citește E1 și E3.
- **Ce înseamnă practic:** la cea mai grea sarcină (tot ecranul schimbat de 10 ori pe secundă) ecranul s-a desenat de ~5 ori pe
  secundă și n-a înghețat niciodată (cel mult 0,31 s). Un desktop obișnuit schimbă mult mai puțin; acolo nu e măsurat. Dacă 5
  cadre pe secundă ajung, hotărăsc centrul / Adrian. Eu nu schimb pragul după cifră.
- **Unde se pierde timpul (MĂSURAT + CALCUL):** un cadru întreg scris pe ecran ia 90,5 ms, adică **~92 MB/s**. Eu presupusesem
  2 000–6 000 MB/s (greșit de peste 20 de ori). Pauzele dintre rafale sunt doar ~5 ms pe cadru. După scriere vine codorul; împreună
  trec de 100 ms, deci se sare la următorul loc din grilă, 200 ms = ~5 cadre pe secundă.
- **Cauza (ipoteză, de verificat în OS):** ~92 MB/s e tipic pentru memorie video scrisă cuvânt cu cuvânt (mapată fără cache),
  nu cu scrieri adunate (*write-combining*). Nota OS spune ce e de citit și ce e de probat.

## 3. Pasul 1.6 (K1 la 2 ore): n-a făcut niciun pas

- Raportul: `antrenare #513 …: NU A RULAT: nu am 89184 KiB RAM contigua sub 4 GiB; nimic trimis`. Placa e sănătoasă (lanțul
  a trecut). `antrenare mini … oprita: memorie insuficienta: 91324416 octeti` e **aceeași eroare** spusă a doua oară (91 324 416 =
  89 184 × 1 024); antrenarea mini însăși a trecut în același raport.
- **Cauza, din cod (`gpu_i14.rs`, citit):** OS-ul rezervă devreme RAM contiguă pentru „64 MiB + 2 zone × 4 MiB” = **73 728 KiB**
  (regula E11, scrisă pentru un singur lanț pe pas). Forma 6 × 4 are 2 locuri × 4 micro-loturi = **8 zone** de 2 956 KiB, deci cere
  65 536 + 8 × 2 956 = **89 184 KiB**. Rezerva e prea mică, așa că se caută din nou, după ce greutățile și pachetul au ocupat RAM-ul de jos.
- **Nu e alocatorul nou:** între `cand-708d` și `cand-708a`, `kernel/src/mem` e identic (0 octeți diferență), iar schimbarea noastră
  (`0fc1265` → `5cfb7fa`) e doar în socoteala AdamW. La 1.4 aceeași rezervă prea mică a trecut pentru că a mai găsit loc la a doua căutare.
  De ce a găsit atunci și nu acum (pachetul de date încărcat în plus, altă pornire) = DEDUS, nemăsurat.
- Și adunarea cu 2 loturi cere mai mult decât rezerva (77 360 KiB): a mers până acum din același noroc.
- **K1, G1, R-S1…R-S3: nimic de judecat** (0 pași). `c201_k1::judge` dă N3 = NU pentru rularea asta, deci `gate_for_night` rămâne
  „NU ÎNCĂ” pentru 1.7. Regula și predicțiile K1 și G1 rămân neschimbate pentru repetare.

## 4. Predicții scrise înaintea probelor următoare (16 dec)

- **1.6 repetat cu rezerva reparată:** rândul `luata la inceput …: 98304 KiB, DA` (90 %) și #513 pornește (95 % dacă rândul spune DA).
- **2.4 repetat după repararea scrierii pe ecran:** aceeași probă, **aceeași regulă E1–E4**. Un cadru ≤ 15 ms (75 %, doar dacă ipoteza
  se confirmă); E2 DA (70 %; riscul rămas e timpul codorului, azi nemăsurat separat); E1 DA (85 %).
