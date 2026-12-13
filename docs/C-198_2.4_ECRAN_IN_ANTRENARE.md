# C-198 pasul 2.4 — ecranul viu cât antrenează placa (partea Cyber-GPU, fără placă)

Scris: 13 dec 2026, sesiunea Cyber-GPU 455 (cloud, FĂRĂ placă). Pasul din `PLAN-OS.md` (hub): „ecranul rămâne viu **cât
antrenează placa**: vedere mereu, control cu gardurile de azi; viteza antrenării scade cel mult 1 %”. OS + Cyber-GPU.
Partea noastră (COMENZI C-198, „ce se poate fără să atingem calculul”): ce împarte ecranul cu pasul de antrenare, cât costă
fiecare, ce trebuie să respecte OS-ul și **regula probei, scrisă înaintea probei**. Codul: `nvidia_ga104::c198_ecran` (T466).
Nimic din ce e aici nu atinge calculul și nu scrie în placă.

**Etichete:** MĂSURAT = cifră de pe placa reală; CALCUL = socoteală; PRESUPUS = bandă aleasă fără cifră de pe placă.

## 1. Ce e ecranul pe workstation (MĂSURAT, rândul `ecran:` al OS-ului)

- Framebuffer-ul UEFI: 1920 × 1080, 32 bpp, pitch 8 192 B, la `0xe0000000` = **începutul BAR1 al plăcii** → stă în memoria plăcii
  (VRAM `0x0–0x870000`, zona protejată de driver din C-26 / I9b, `vram_window::screen_vram_range`). Motorul de afișare al plăcii
  îl citește de 60 de ori pe secundă.
- OS-ul ține o **copie în RAM** a ecranului (P6-29): scrie în amândouă, citește doar din copie. Ecranul la distanță
  (`telecomanda`, crate-ul `ecran`) taie copia în 510 plăci de 64 × 64 și trimite doar plăcile schimbate.
- Pe workstation sunt 36 de procesoare; planificatorul OS-ului e preemptiv și știe să lege un fir de un procesor
  (`sched::pin_current`, `sched::reserve`, P6-386) — azi antrenarea nu le folosește.

## 2. Ce împarte ecranul cu pasul de antrenare

| Resursa | Ce face ecranul | Cât (CALCUL, `c198_ecran`) | Risc pentru 1 % |
|---|---|---|---|
| Memoria plăcii (lățimea de bandă) | motorul de afișare citește ecranul la 60 Hz | 498 MB/s = **818 ppm** (0,08 %) din 608 GB/s | **niciunul nou**: e în fiecare pas măsurat (monitorul a fost mereu pornit) |
| Memoria plăcii | desktopul scrie plăcile schimbate în BAR1 | cel mult (tot ecranul, 10 cadre/s) 83 MB/s = **136 ppm** (0,014 %) | neglijabil, chiar dacă pasul e legat de memorie (traficul măsurat în pas: ~561 GB/s) |
| Memoria plăcii (spațiul) | ecranul ocupă 8,4 MiB la VRAM 0 | protejat (C-26), în afara arenei | niciunul; arena păstrează rezerva de 256 MiB |
| Legătura PCIe | scrierile ecranului în BAR1 vin în rafale (un cadru întreg = 8,3 MB) | o rafală: **4,1 ms** la 2 000 MB/s, 1,4 ms la 6 000 MB/s (PRESUPUS) | **da, pe pași izolați** — vezi §3 |
| Procesorul | desenarea, codarea plăcilor, criptarea, rețeaua | pe alt procesor: 0 pentru pas | **da, dacă firele ajung pe procesorul antrenării** |
| Registrele plăcii | — | ecranul nu citește și nu scrie niciun registru | niciunul; trebuie să rămână așa |

Concluzia: placa în sine nu simte ecranul (sub 0,02 %). Ce poate trece de 1 % e **partea procesorului**: rafalele pe
legătură și împărțirea procesorului.

## 3. Rafalele pe legătură (de ce contează)

Pasul citește peste PCIe: înregistrarea de sfârșit (la fiecare 100 µs, în `wait_records`) și înregistrările la final.
După regulile PCIe, **o citire nu poate trece înaintea scrierilor trimise înaintea ei**: o citire care cade într-o rafală de
scriere a ecranului așteaptă restul rafalei.

- Bugetul de 1 %: **703 µs** la martor (70 334 µs, MĂSURAT os-630), **2 711 µs** la forma lui Kronos (271,1 ms, CALCUL 1.4).
- Cel mai rău caz (fiecare rafală cade pe o citire care contează), tot ecranul la 10 cadre/s, 2 000 MB/s: 4,1 ms pe un pas
  martor, 12,4 ms pe un pas Kronos → **peste buget pe pași izolați**.
- Cazul așteptat (contează doar citirea care vede sfârșitul pasului; legătura ocupată 4,1 % din timp; jumătate de rafală):
  **~85 µs pe pas** = 0,12 % la martor, 0,03 % la forma lui Kronos → **sub buget pe mediană**.
- Rafale tăiate la 4 plăci (64 KiB): cel mult ~33 µs pe citire chiar la 2 000 MB/s → și cel mai rău caz intră în buget.

## 4. Ce propunem OS-ului (ce se poate fără să atingem calculul)

1. **Ecranul nu atinge placa**: nicio citire din BAR1 (doar din copia în RAM), niciun registru, nicio comandă. Vederea la
   distanță citește doar copia.
2. **Scrieri doar pentru plăcile schimbate**, în rafale mici (cel mult 4 plăci = 64 KiB odată), iar cât rulează o comandă pe
   placă (`board_busy`) cel mult ~10 cadre/s.
3. **Firul antrenării singur pe procesorul lui** (`sched::pin_current` + `sched::reserve` pe un procesor, de ex. ultimul din
   36); desktopul, telecomanda, rețeaua pe celelalte.
4. **Controlul cu gardurile de azi**: cât rulează o comandă pe placă, controlul de la distanță rămâne refuzat (`board_busy`,
   azi așa); vederea merge. Singura comandă care atinge antrenarea: „oprește antrenarea” = **aceeași cale ca Esc** —
   driverul o întreabă la fiecare tură de așteptare (`Clock::abort_requested`) și iese curat cu `GpuError::Aborted`.
5. Monitorul fizic: în 12 nov ecranul a înghețat la pornirea GSP-RM (ipoteză: GSP-RM ia motorul de afișare). Vederea la
   distanță nu depinde de asta (citește copia din RAM). **De spus de Adrian / centru** dacă monitorul fizic se mai schimbă
   cât rulează o antrenare azi — nu e o condiție a lui 2.4.

## 5. Proba (pentru OS) și rândurile citite

Un singur lucru nou: sarcina ecranului. O rulare `--pasi-513 400` la lot 6 (martorul, lanțul implicit), în **8 blocuri de câte
50 de pași, alternat A, B, A, B…** (alternarea anulează încălzirea plăcii):
- **A** = fără sarcină (telecomanda pornită, fără client).
- **B** = sarcina ecranului: un fir pe alt procesor care schimbă **tot ecranul** de 10 ori pe secundă (cel mai rău desktop),
  îl scrie ca azi (copia + BAR1) și îl trece prin codorul telecomenzii (plăci, `CEC2`, criptare) într-o ieșire care nu trimite
  nimic — ca să nu depindem de rețea.

Un rând pe bloc (formatul citit de `c198_ecran::parse_blocks`):

```
<prefix #513>: ecran in antrenare (C-198 2.4): bloc 2 B (sarcina ecranului 10 cadre/s, tot ecranul): 50 pasi, pasul intreg median 70420 us, placa median 70310 us, cadre 352 din 352 cerute, cel mai lung gol intre cadre 140 ms
```
(blocul A: `bloc 1 A (fara sarcina): … cadre 0 din 0 cerute, cel mai lung gol intre cadre 0 ms`), plus rândurile de azi
ale rulării lungi (`N pasi rulati din M`, `… care nu sunt numere`, `REZULTAT TEST PLACA`).

## 6. Predicția și regula (scrise ÎNAINTEA probei; nu se schimbă după cifre)

Mediana = mediana medianelor blocurilor de același fel; raportul B / A în miimi, rotunjit în sus.
- **E1 viteza:** cel puțin 4 blocuri A și 4 blocuri B de ≥ 25 de pași; pasul întreg B / A **≤ 1 010 ‰** → DA; peste → NU;
  prea puține blocuri → NEDECIS. **Predicție: DA (85 %), raportul 1 000–1 004 ‰** (≈ +85 µs).
- **E2 ecranul viu:** în fiecare bloc B, cadre ≥ 90 % din cele cerute și niciun gol peste 1 s → DA; altfel NU.
  **Predicție: DA (80 %).**
- **E3 rularea:** toți pașii rulați, 0 greutăți care nu sunt numere, partea #513 `TRECE` → DA. **Predicție: DA (95 %).**
- **E4 (informativ) placa:** timpul plăcii B / A în 998–1 002 ‰. **Predicție: în bandă (85 %).** Dacă iese peste, ecranul
  atinge chiar placa (nu doar procesorul) → de căutat de ce, dar E1 decide.
- **2.4 trece pe partea Cyber-GPU** = E1, E2 și E3 DA. Dacă E1 = NU: întâi punctele 2 și 3 din §4 (rafale mici, procesor
  rezervat), apoi aceeași probă — nu o regulă nouă.

## 7. Ce nu știm (și cum aflăm)

- Viteza scrierilor în BAR1 pe workstation (PRESUPUS 2 000–6 000 MB/s): o dă proba indirect (golul cel mai lung, timpul
  unui cadru); dacă OS-ul adaugă un rând `timpul unui cadru in BAR1 X us`, îl citim.
- La forma lui Kronos (lot 6 × 4) pasul întreg poate fi mult peste timpul plăcii (la lot 6 × 2: placa 137,2 ms, pasul întreg
  166,3 ms, MĂSURAT 7 dec) → acolo procesorul are mai mult de lucru în pas și punctul 3 din §4 contează mai mult. Proba de
  aici e la martor (lot 6), unde pasul întreg ≈ placa.

## Surse

Specificația publică NVIDIA RTX 3070 Ti (memoria: 19 Gbps, 256 de biți, 608 GB/s). Regula de ordine PCIe (citirile nu trec de
scrierile trimise înainte): specificația PCI Express, „ordering rules”, citită ca specificație. Codul OS-ului citit (nu
copiat): `kernel/src/gfx/framebuffer.rs`, `kernel/src/net/telecomanda.rs`, `kernel/src/sched/mod.rs`,
`kernel/src/drivers/gpu_i11.rs` (`wait_records`). Cifrele MĂSURATE: rândurile OS-ului din `rezultate/os-automat/` (hub).
