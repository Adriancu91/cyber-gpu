# C-210 — nota centrului 24 dec 11:42: proba M-1 (`cand-801n`, Q-23) oprită de ceas

Sesiunea Cyber-GPU 496 (cloud, fără placă), 24 dec 2026 ~12:10–13:00. Nimic nou pentru placă: doar citirea raportului,
a codului OS de la `1017dd3` (stick-ul, `/usb/VERSIUNE`) și socoteli. Etichete: MĂSURAT (de pe placă, cu sursa), DEDUS (din cod),
CALCUL (aritmetică pe cifre măsurate).

## Ce s-a văzut (MĂSURAT, din hub)
- `rezultate/os-automat/2026-12-24/ciclu-20261224-1144.txt`: antetul, `in lucru (inceput): test-placa --ram-vram --stare-ram (de la 10:29:22)`,
  apoi `INTRERUPT` (găsit la pornirea de la 11:43:57). Ceasul de siguranță: **60 min**. Niciun rând al probei.
- `live/os-agent.md` la 11:01 (commit hub `112f1bc73`, pornit de 2 541 s = ~42 min în probă): memorie folosită 3,9 GB (heap 710 MiB din 2,5 GiB:
  paginile stării, ținute pe toată pornirea), **ultimele rânduri ale jurnalului = o trimitere nouă**: soneria canalului (`bar0 w 0xb830b0`),
  `0xbb0090`, nota ferestrei, mutarea ferestrei (`bar0 w 0x001700 … 0x1b33`, adică citirea pierderilor din arenă, la ~6,8 GiB).
  Rezumatele agentului la 10:40, 10:50, 11:11, 11:22: „aceleași operații repetate, fără erori”. Fără `NU A TERMINAT` / eroare.

## Răspunsurile
**(1) S-a blocat?** Nu se vede o blocare: la ~42 min proba încă trimitea lucru plăcii și citea pierderile pas cu pas (DEDUS din rândurile de mai sus).
Cel mai probabil **a rulat mai mult de 60 de minute** și a tăiat-o ceasul. Biblioteca noastră nu atinge ecranul (zona lui e protejată la orice
scriere) și nu știe de Telecomandă; o sesiune de vedere care citește ecranul nu are cum să oprească trimiterile plăcii (DEDUS). Monitorul înghețat
la 10:32 e după pornirea GSP (10:29:37–:47); dacă se întâmplă la fiecare probă e o întrebare pentru OS, nu e cauza tăierii.

**(2) De ce niciun rând `pe parcurs`?** Pentru că proba M-1 nu scrie niciunul (DEDUS, cod OS la `1017dd3`): `state_ram_probe` / `state_ram_run`
(`kernel/src/drivers/gpu_i14.rs`) pun toate rândurile — și cele 7 rânduri „poarta”, gata în primele secunde — în lista `lines`, care se scrie
abia la sfârșit. `auto::progress` (rândurile `pe parcurs`) e chemat doar din drumul #513. La o întrerupere se pierde tot.

**De ce a durat atât (DEDUS + CALCUL):** proba nu deschide porțiunea de rutină a jurnalului (`journal.set_routine(...)` + `GenHold` +
`flush_live` pe pas, cum fac `kronos --gpu` și #513). Fără ea **fiecare** rând al jurnalului (fereastra, cele 3 registre TLB, soneria, notele)
pleacă `Flush::Now`: tipărit pe serial + ecran și scris + golit pe stick — **~16,7 ms pe rând, MĂSURAT în os-386** (`docs/C-157_P2_OS386_PASUL_INTREG.md`:
22 de rânduri × 16,8 ms = 370 ms pe pas; reparat atunci pentru `antrenare mini` de P6-174). La M-1, pe pas: o trimitere pe parte de listă pe
micro-lot + copia `acc = g` (~10 rânduri fiecare) și o citire a pierderilor pe micro-lot (~4 rânduri), plus urcarea lotului prin fereastră.

| Bucata (rândurile ei din probă) | Pași × forme | Rânduri pe pas (DEDUS) | Cu rândurile „acum” (16,7 ms) | Cu rutina (rândurile ținute) |
|---|---|---|---|---|
| modelul mic, 3 forme | 50 × 3 | ~70 | ~3 min | < 1 min |
| 12 × 768 la 6 × 4: placa / V / MV | 200 × 3 | ~70–110 (+ fereastra lotului) | ~15–28 min | ~3–5 min |
| 26 × 768 la 3 × 8, V | 200 × 1 | ~125–205 (+ fereastra lotului) | ~9–18 min | ~2,5–3,5 min |
| urcarea arenelor (64 MiB pe bucată) + SHA-256 la final | 5 arene | ~10 pe bucată | ~2–4 min | ~1 min |
| **Toată proba** | | | **~30–55 min** (CALCUL; incertitudine ×1,5) | **~8–15 min** |

Timpul plăcii (pasul de 273 ms la 6 × 4 MĂSURAT os-630, legătura 11,8 / 13,5 GB/s MĂSURAT la proba RAM ↔ VRAM din 23 dec) e inclus în
ambele coloane. Estimarea OS-ului (~20–25 min) nu a socotit rândurile jurnalului. Cu ele, 60 de minute erau la margine.

**(3) Ce ceas la reluare:**
- **Aceeași versiune (`cand-801n`), neschimbată:** ceasul **120 min** (de două ori marginea de sus), fără Telecomandă legată, fereastra
  întreagă a plăcii pentru ea.
- **Mai bine (propunere pentru OS, `integration/cyber-universe/C-210_M1_progres_si_rutina.md`):** (a) rândurile „poarta” și câte un rând
  `pe parcurs` la începutul fiecărei forme și la fiecare 25 de pași (pasul mediu, ms); (b) porțiunea de rutină a jurnalului pe toată proba,
  `flush_live` o dată pe pas, ca la P6-174 — aceiași biți pe placă, doar mai puține scrieri pe stick; (c) opțional, rândul împărțit în două
  (`--stare-ram` doar 12 × 768, apoi doar 26 × 768), fiecare cu ceasul lui. Cu (a)+(b): ceasul **45 min**.

## Predicțiile pentru reluare (scrise înaintea cifrei; regula nu se schimbă)
- **R-C1** (aceeași versiune, ceas 120 min): proba se termină cu rândul `verdictul M-1 (placa)` în ≤ 75 min de la `in lucru (inceput)` (70 %).
  Judecata: ora rândului de verdict minus ora de început, din raport; INTRERUPT sau > 75 min = NU.
- **R-C2** (cu (a)+(b) din propunere): primul rând `pe parcurs` în ≤ 10 s de la început (95 %); toată proba ≤ 30 min (70 %); pierderile și
  SHA-256 la bit cu aceeași probă fără rutină (95 % — rutina schimbă doar unde ajung rândurile jurnalului).

## Forma de memorie a brațului B (cerută „din CALCUL”, nota 11:42)
Din T511 (`docs/C-210_B16_6x4.md`, CALCUL la 7 372 MiB liberi MĂSURAT): **recomand 3 × 8 cu zonele comune (+2 322 MiB, ÎNCAPE)** — fără
starea în RAM și fără P comun, care încă nu au nicio cifră de pe placă (M-1 / M-2 amânate). Prețul: pasul mai lung (DP-4 ~411 ms față de
~356 ms la 6 × 4, informativ). 6 × 4 cu zonele comune + P comun (+1 281, ÎNCAPE) sau + fără `acc` (+635, ÎNCAPE) doar după M-2 / VITEZA nr. 5
măsurate. Alegerea finală o face sesiunea OS cu Kronos (același lot × adunare).
