# C-209 — partea Cyber-GPU pentru modelul mai mare (16–20 de straturi × E 768 pe 8 GB), pregătită din timp

Sesiunea Cyber-GPU 481, 23 dec 2026, de la 00:08 (ora României), în cloud, **FĂRĂ placă**. Comanda: **C-209** (Adrian, 22 dec
23:18 „Da pornește”, prin centru): „pregătește **din timp** partea ta pentru modelul mai mare (C-205 p. 3: 16–20 de straturi × E 768
pe 8 GB — zonele comune, memoria, verificările), **doar în simulare și oprit implicit**; pe placă ajunge abia la o limită de învățare
semnalată de Kronos și cu „da”-ul lui Adrian”. Notele de bază: `docs/C-205_MARIMEA_PE_PLACA.md` (T494, socotelile memoriei) și
`docs/C-205_ZONE_COMUNE.md` (T495, zonele comune). Testul nou: **T497** (`crates/nvidia-ga104/tests/sim_c209_model_mare.rs`).
Nimic de aici n-a rulat pe placă.

## 1. Ce lipsea după C-205 p. 2

1. **Zonele comune** erau verificate în SIMULARE doar la 2 straturi și la n = 2 sau 4 micro-loturi. 20 de straturi încap doar cu
   **3 × 8** (n = 8), iar modelul mare are mai multe straturi: amândouă trebuie văzute la bit înainte să ajungă la OS.
2. **Memoria** era socotită doar într-un test (T494), nu într-o funcție pe care OS-ul s-o poată chema. Pentru o mărime nouă, OS-ul
   trebuie să poată spune **înainte de a mapa ceva** dacă forma încape, cu ce marjă și ce împărțire a celor 24 de ferestre să ia.
3. **Verificările:** o poartă care refuză o formă care nu încape sau care n-a fost verificată de noi (de ex. E 1024, alte forme de
   programe) și care lasă o formă „la limită” să pornească doar ca probă scurtă, nu ca antrenare lungă.

## 2. Ce adăugăm (la noi, doar adăugări; nimic nu se schimbă pe drumul de azi)

- Modulul nou `nvidia_ga104::model_mare` (biblioteca, `no_std`):
  - `budget(arch, lot, n, zone_comune)` — memoria formei: arena (`Plan::bytes`, CALCUL, aceeași funcție ca OS-ul), `acc`
    (`Accum::extra_bytes`), zonele de după arenă și copiile zonelor lanțului (MĂSURATE la #513, întinse cu ce le compune: DEDUS),
    la fel ca T494;
  - `preflight(budget, liber)` — cu liberul MĂSURAT de OS înaintea arenei: **INCAPE** (marja ≥ 512 MiB peste rezerva de 256),
    **LA LIMITĂ** (0 … 512 MiB), **NU ÎNCAPE** (cu cât lipsește);
  - `may_start(verdict, proba)` — INCAPE pornește; LA LIMITĂ doar ca probă scurtă (opțiunea de probă a OS-ului); NU ÎNCAPE niciodată;
  - `check_shape(arch)` — primește doar forma familiei lui Kronos în care se schimbă **numărul de straturi** (vocabular 16 384,
    context 512, E 768, 12 capete; 1 … 24 de straturi): acolo programele lanțului sunt aceleași, doar lansate de mai multe ori.
    Orice altă formă: refuz („neverificată de Cyber-GPU”);
  - `choose(arch, liber)` — dintre 6 × 4 și 3 × 8, cu zonele comune, prima formă INCAPE (6 × 4 e mai rapidă), cu pasul DEDUS.
- **Banda de 512 MiB** (aleasă acum, înaintea oricărei cifre a formei noi): estimarea zonelor e DEDUSĂ (±10 %), iar la a doua
  antrenare din aceeași pornire lista liberă a OS-ului e mai fărâmițată (1 364 de blocuri față de 32, noaptea 7). La 1.4 estimarea
  (671) și placa (~650) au diferit cu ~3 %. 512 MiB acoperă de câteva ori ambele.
- **Oprit implicit:** nimic din modul nu e chemat de drumul de azi; OS-ul îl leagă doar sub o opțiune nouă, oprită implicit, și doar
  când Kronos semnalează limita de învățare și Adrian spune „da” (C-209).

## 3. Predicțiile M1–M6 (scrise ÎNAINTEA codului și a rulării; nu se schimbă după cifre)

Regula: fiecare M e DA doar dacă toate verificările lui trec (biții: egalitate exactă; memoria: intervalele de mai jos).
Forma mini a SIMULĂRII = cea din T415 / T495 (vocabular 16 384, context 32, E 64, 4 capete, lot 2 × 32, AdamW, S = 1024),
cu numărul de straturi schimbat unde scrie.

| Nr. | Ce | Regula | Predicția |
|---|---|---|---|
| M1 | zonele comune la **n = 8** (forma 3 × 8) | 2 straturi, n = 8, 2 pași, ambele planuri (`Plain`, `Fused`): pierderile, normele, greutățile și `acc` identice la bit cu drumul de azi | DA, 85 % |
| M2 | zonele comune la **mai multe straturi** | 8 și 16 straturi (E 64), n = 4, 2 pași, `Plain`: aceleași patru identice la bit; pierderile finite | DA, 80 % |
| M3 | listele la **mărimile lui Kronos** | 16 straturi × 768 la 6 × 4 și 20 × 768 la 3 × 8 (`Plan::new_tiles3`): partea dinaintea tăieturii e aceeași la toate micro-loturile, micro-lotul 0 nu atinge `acc`, copia acceptată (4 · n_params) | DA, 85 % |
| M4 | memoria în bibliotecă = T494 | `budget`: 12 × 768 6 × 4 azi: marja 580 … 680 MiB; 16 × 768 6 × 4 azi: −1 300 … −800; 16 × 768 6 × 4 comune: 250 … 350; 20 × 768 3 × 8 comune: 1 300 … 1 450; 20 × 768 6 × 4 comune < 0 | DA, 90 % |
| M5 | poarta | la liberul MĂSURAT 7 474 MiB: 12 × 768 6 × 4 azi = INCAPE; 16 × 768 6 × 4 comune = LA LIMITĂ; 16 × 768 6 × 4 azi = NU ÎNCAPE; 20 × 768 3 × 8 comune = INCAPE; 20 × 768 6 × 4 comune = NU ÎNCAPE; `may_start` doar INCAPE, sau LA LIMITĂ cu proba; refuzuri: E 1024, 8 capete la E 768, context 256, 25 de straturi, n = 3 | DA, 90 % |
| M6 | alegerea | `choose`: 12 → 6 × 4; 16 → 3 × 8 (6 × 4 e doar LA LIMITĂ); 20 → 3 × 8; 24 → nimic INCAPE; pasul DEDUS 16 × 3 × 8 în 395 … 420 ms, 20 × 3 × 8 în 490 … 510 ms | DA, 85 % |

## 4. Ce ar avea de făcut OS-ul (după semnalul lui Kronos și „da”; planul și codul sunt ale OS-ului)

1. Zonele comune (nota C-205, `integrare/cyber-gpu/C-205/nota-Kronos_C-205_zone_comune.md`), sub opțiunea lor, oprită implicit.
2. N = 8 la adunare (azi OS-ul știe 2 și 4): aceeași listă, încă un rând de raport; scenariul QEMU ca la n = 4.
3. Înainte de a mapa arena unei forme noi: `model_mare::check_shape` + `budget` + `preflight` cu liberul măsurat; rândul de raport
   „model mare: L … E 768 … × …, marja … MiB, INCAPE / LA LIMITĂ / NU ÎNCAPE”; la NU ÎNCAPE oprește-te fără să mapezi nimic.
4. Prima rulare pe o formă nouă = probă scurtă (ca la 1.4: 200 de pași), cu predicția și regula scrise de noi înaintea cifrei.

## 5. Ce e nou pentru placă

Nimic: niciun program, niciun registru, nicio comandă. Socoteli și SIMULARE pe gazdă (T497).

## 6. Rezultatul (după rulare)

`cargo test --release -p nvidia-ga104 --test sim_c209_model_mare -- --nocapture` (sesiunea 481, 23 dec, ~229 s): **6 / 6 PASS**.

| Nr. | Rezultat | Predicția |
|---|---|---|
| M1 | **DA** (SIMULARE) — n = 8, 2 straturi, 2 pași, `Plain` și `Fused`: pierderile, normele, greutățile și `acc` identice la bit | împlinită |
| M2 | **DA** (SIMULARE) — 8 și 16 straturi, n = 4, 2 pași: identice la bit; pierderile finite (~9,67–9,73) | împlinită |
| M3 | **DA** (CALCUL pe liste) — 16 × 768 la 6 × 4: 506 lansări până la tăietură, aceleași la toate micro-loturile, copia 505,5 MB; 20 × 768 la 3 × 8: 630 de lansări, copia 618,9 MB | împlinită |
| M4 | **DA** (CALCUL / DEDUS) — 12 × 768 azi +670 MiB; 16 azi −1 091; 16 comune 6 × 4 +303; 20 comune 3 × 8 +1 382; 20 comune 6 × 4 −1 182 (aceleași cifre ca T494, la 1 MiB) | împlinită |
| M5 | **DA** — verdictele cerute, marginile benzii (512 / 511 / 0 / −1), `may_start`, toate refuzurile | împlinită |
| M6 | **DA** (DEDUS) — 12 → 6 × 4; 16 → 3 × 8; 20 → 3 × 8; 24 → nimic; pasul 16 × 3 × 8 = 410,7 ms, 20 × 3 × 8 = 504,1 ms | împlinită |

Tabelul întreg (la liberul MĂSURAT 7 474 MiB, rezerva 256, banda 512):

| Straturi | Forma | Zonele lanțului | Verdict | Marja (MiB) | Pasul (DEDUS) |
|---|---|---|---|---|---|
| 12 | 6 × 4 | azi (3 copii) | INCAPE | +670 | 273 ms (MĂSURAT) |
| 12 | 6 × 4 | comune | INCAPE | +1 788 | ~275 ms |
| 16 | 6 × 4 | comune | LA LIMITĂ | +303 | ~356 ms |
| **16** | **3 × 8** | **comune** | **INCAPE** | **+2 424** | **~411 ms** |
| **20** | **3 × 8** | **comune** | **INCAPE** | **+1 382** | **~504 ms** |
| 24 | 3 × 8 | comune | LA LIMITĂ | +341 | ~597 ms |

**Ce înseamnă:** dacă Kronos cere mai mult, partea noastră e gata în SIMULARE pentru **16 sau 20 de straturi la 3 × 8 cu zonele
comune** (pasul ~1,5 × și ~1,8 × cel de azi); 16 straturi la 6 × 4 merge doar ca probă scurtă. Pe placă: NOT TESTED. Tot ce e nou
pentru OS (zonele comune, n = 8, poarta) stă sub o opțiune oprită implicit și cere „da”.
