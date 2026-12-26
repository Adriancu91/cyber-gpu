# C-210, COADA nr. 44 — proba P626b (rândul nopții cu R-8 + R-3): verdictul R8N și „de ce R-8 costă +3 %”

Sesiunea 519 (26 dec 2026, cloud, fără placă). Ordinul: nota centrului 26 dec 13:48 la C-210 („(Cyber-GPU) de ce R-8 costă +3 % pe faza
a doua (335,3 față de 324,7 ms la L3-B, ambele cu --nefinit-unde), când pe forma de bază costa 0?”). Rezultatul:
`rezultate/2026-12-26-workstation-p626/REZULTAT.md` (hub, MĂSURAT de centru); rapoartele brute citite de noi:
`rezultate/os-automat/2026-12-26/ciclu-auto-20261226-1339.txt` (P626b, `cand-834m`, biblioteca `b6f38fa`) și `-0447.txt` (L3-B,
biblioteca `a35449e`), apoi `-0604` / `-0610` (R8P, forma de bază).

**Etichete:** MĂSURAT = scris de placă; CALCUL = pe procesorul din cloud (nu e workstation-ul); DEDUS = socoteală din cele două.

## 1. Verdictul R8N (regulile din `docs/C-210_R8P_VERDICT.md` §3, scrise la 516, neschimbate)

P626b nu e chiar rândul R8N: n-are paza (`--garda-scara`), iar perechea „fără `--p-impaturit`” e L3-B, de pe alt candidat (aceleași
opțiuni, doar `--p-impaturit` în plus; am verificat lista de opțiuni a ambelor rânduri). Judec totuși după regula scrisă:

| | Regula | Ce a scris placa (MĂSURAT) | Verdict |
|---|---|---|---|
| R8N-1 | liberul după arenă +378 ± 4 MiB față de rândul fără R-8 | rândul `liber dupa arena` lipsește (oprirea la NaN iese înaintea lui; §2.3 din 516 e făcut de OS abia în P6-627 `f27fa26`, după candidatul probei) | **NEDECIS** (cum scria regula) |
| R8N-2 | pierderi și norme la bit (aceeași RP-1) | nicio sumă RP-1 în raport; cele 2 rânduri tipărite (89.000: 2,5463 / 0,4638; 90.000: 2,3469 / 0,4480) identice cu L3-B; NaN la același pas 90.290, pe aceeași greutate (`straturi.1.atentie.in_proj_bias`, 128 NaN) | **NEDECIS** (se potrivește, dar nu e dovadă la bit) |
| R8N-3 | `p-impaturit: DA, rescrise 12/12/12` și niciun `R-8 REFUZAT` | niciun refuz în 2.289 de pași, cele 3 programe cu SHA-256 verificate; rândul `p-impaturit: DA` lipsește (același motiv ca R8N-1) | **NEDECIS** |
| R8N-4 | pasul ± 1 % (informativ) | 324,7 → 335,3 ms = **+3,3 %** | **NU** |

**→ R8N NEDECIS** (nici „trece”, nici „pică”). Nimic nu contrazice R-8: lucrează corect pe rândul nopții. Pentru informare (nu e regula):
`VRAM liber inainte` (rândul pasului pe 8 biți, înaintea zonei de 181 MiB) 2.625 → 3.004 MiB = **+379** și arena 4.836 → 4.458 MiB = **−378**.

## 2. De ce R-8 costă +3 % pe rândul nopții și 0 pe forma de bază

**Placa nu lucrează mai mult** (MĂSURAT): `placa` la pasul 89.000 = 268,2 ms (L3-B) / 268,9 ms (P626b); la 90.000: 269,0 / 268,7.
Costul e **pe procesor**, la pregătirea listelor pasului (`procesorul in pasul N … pregatit aici`, MĂSURAT):

| Rândul | fără R-8 | cu R-8 | diferența |
|---|---|---|---|
| forma de bază R8P (`-0604` → `-0610`), pașii 2–10 | `pasul urmator pregatit` ~13,3 ms | ~26,5 ms | **+13,2 ms**, dar **ascunși**: se fac cât placa lucrează pasul dinainte (`asteptarea partilor` 233 → 220 ms) |
| rândul nopții (L3-B → P626b), pașii 3–10 și 100…2.289 fără vârfuri | `pregatit aici` ~38–45 ms | ~49–57 ms | **+~11 ms**, **pe drumul critic**: aici pasul se pregătește după verdictul celui dinainte (`pasul urmator pregatit` 0–1 µs) |

Deci R-8 a costat **la fel de mult de ambele dăți** (~11–13 ms pe pas pe procesor). Pe forma de bază s-a ascuns sub lucrul plăcii; pe rândul
nopții nu se poate ascunde, pentru că pasul se pregătește abia după ce s-a citit pasul dinainte. Cei +10,6 ms ai pasului întreg sunt
tocmai aceștia.

**De unde vin cele ~11 ms (CALCUL, cloud):** `attn_fold::finish_folded` rulează pe **fiecare** listă finală (4 pe pas, câte una pe
micro-lot; `800 liste finale` la 200 de pași în R8P). Pe lista nopții din T525 (487 + 98 QMD-uri, 585 de zone de constante cercetate,
4 tabele de 15 KiB), o chemare durează **2,38 ms** pe procesorul din cloud (build release, media pe 20). 4 × 2,38 = **9,5 ms** pe pas,
aproape de cei ~11 ms măsurați. Aproape tot timpul e în paza „nimic altceva nu numește o zonă P”: fiecare cuvânt de 8 octeți (din 4 în
4) al fiecărei zone de constante și al fiecărui tabel e comparat cu toate cele 12 zone P, la fiecare listă.

**Ce se poate face fără să schimbăm ce verifică funcția (§3):** aceeași pază, aceleași refuzuri, aceleași cuvinte rescrise, dar
cercetarea mai iute: zonele P sortate, respingerea rapidă a valorilor din afara intervalului lor și o căutare binară în loc de 12
comparații; cuvintele citite o singură dată. Interfața publică rămâne aceeași (doar codul din interior se schimbă).

## 3. Predicția pentru cercetarea mai rapidă (scrisă acum, înaintea codului; regula nu se schimbă după)

- **FS-1** (CALCUL / SIMULARE): pe lista nopții din T525 și pe toate refuzurile din T525d, noua `finish_folded` dă **aceiași octeți** în
  zonă, același `FoldReport` și **același mesaj** de refuz ca cercetarea veche (păstrată ca referință în test) — DA, 95 %.
- **FS-2** (CALCUL, cloud, release): o chemare pe lista nopții **≤ 0,5 ms** (azi 2,38 ms) — DA, 70 %.
- **FS-3** (pentru placă, după ce OS-ul ia biblioteca; informativ): rândul nopții cu `--p-impaturit` are `pregatit aici` cu cel mult
  **+3 ms** peste L3-B (mediana pașilor 3–10 și 100…2.289 fără vârfuri) și pasul întreg cel mult **+1 %** peste 324,7 ms — DA, 60 %.

Trece (pentru predarea către OS) doar cu FS-1 DA; FS-2 și FS-3 spun dacă merită.

## 4. Rezultatul (după cod; sesiunea 519, T528 în `crates/nvidia-ga104/tests/calc_c210_r8_plan_impaturit.rs`)

| | Cifra | Verdict |
|---|---|---|
| FS-1 | lista nopții neschimbată: aceleași 36 de rescrieri, `FoldReport { 12, 12, 12, scanned: 585 }`; **2.000 / 2.000** cuvinte puse la întâmplare (în zona P, la margini, chiar în afara ei, pe pași de 8 și de 4 octeți, în zonele de constante ale celorlalte lansări și în tabele): același răspuns ca vechea cercetare (1.006 refuzuri cu același mesaj și zona neatinsă, 994 trecute); T525a / e / f și T525b / c / d trec neschimbate (SIMULARE la bit pe pasul întreg) | **DA** |
| FS-2 | o chemare pe lista nopții, singur, release, cloud: **0,280 ms** (mediana a 3 rulări: 0,280 / 0,359 / 0,242; vechea cercetare singură 1,8–2,4 ms) | **DA** |
| FS-3 | pe placă, după ce OS-ul ia biblioteca | NETESTAT |

Socoteala pentru noapte (DEDUS, cu raportul cloud ≈ workstation de la §2: 9,5 ms socotiți față de ~11 ms măsurați): 4 × 0,28 ≈ 1,1 ms
pe pas în loc de ~11 → pasul nopții cu R-8 ≈ 324,7 + ~1,3 ≈ **326 ms** (+0,4 %), ~10 ms câștigați pe pas ≈ 13 minute pe o noapte de
80.000 de pași. Nimic nou pentru placă: aceleași programe, aceleași cuvinte scrise în listă; se schimbă doar cât lucrează procesorul.
