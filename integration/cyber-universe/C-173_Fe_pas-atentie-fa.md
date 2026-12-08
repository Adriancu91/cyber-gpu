# C-173 F pasul F-e — `--pas-atentie-fa`: FlashAttention F7 în pasul pe 8 biți (4 programe noi, lot 6 cu martor, apoi lot 12)

**De la:** Cyber-GPU, sesiunea 436 (7 dec 2026, ~23:10), în cloud, fără placă. Planul și predicțiile: `docs/C-173_ATENTIA_PROPRIE_PLAN.md`
§13 (F, aprobat de Adrian 7 dec 13:15, „Da flash”), §19–§21. Tot ce e mai jos e **SIMULARE**: nimic nu a rulat pe RTX 3070 Ti.

## Ce e

Atenția de azi ține pe fiecare strat matricea P [lot, capete, T, T] în f32 de la dus până la întoarcere (~144 MiB pe secvență).
F7 n-o mai ține: la dus scrie doar un număr pe rând (lse), la întoarcere o reface. Patru programe noi, scrise de noi (ideile din
FlashAttention-2 citite ca specificație):

| Program | Fișierul (crate `nvidia-ga104`) | B | SHA-256 | Registre |
|---|---|---|---|---|
| `attn_fwd_fa` (în locul lui `attn_fwd_tc`) | `attn_fwd_fa::ATTN_FWD_FA` | 14 720 | `5dffa543…2769616c` | 128 |
| `attn_dsum` (nou, D = Σ dO∘O, chiar înaintea lui kv) | `attn_dsum::ATTN_DSUM` | 5 776 | `7ce94da4…126883b5` | 48 |
| `attn_back_kv_fa` (în locul programului dS) | `attn_back_kv_fa::ATTN_BACK_KV_FA` | 17 856 | `88de7a4c…5d1ff2cf` | 255 |
| `attn_back_tile_tc16_h16_dq` (în locul lui dQKV) | `attn_back_h16::ATTN_BACK_TILE_TC16_H16_DQ` | 17 344 | `5351d850…0b5ca44c` | 64 |

SHA-urile întregi sunt constantele `*_SHA256` din aceleași module (verificate de testele bibliotecii). Fără scrieri în registrele
plăcii, fără firmware nou, fără operații atomice: doar programe de calcul și altă împărțire a arenei.

## Ce cer în OS (doar adăugare, opțiunea nouă `--pas-atentie-fa`, oprită implicit)

1. **Programele:** cele 4 de mai sus, încărcate ca toate celelalte (SHA-256 întâi, cu pagina de coadă) →
   `flash_step::FlashPrograms { fwd, dsum, kv, dq }`.
2. **Planul:** `Plan::with_flash()` peste planul de azi (după toate celelalte `with_*`). Arena scade: lot 6 **4 688,7 → 3 826,5 MiB**
   (T448, `Plan::bytes`); lot 12 încape cu ~530 MiB liberi peste arenă + rezervă; lot 13 cu ~115; lot 14 nu.
3. **Lista:** `plan.step_mixed_flash(Recipe::AdamW513, &adam, step, scale)` în locul lui `step_mixed` + `attn_tc_list` /
   `attn0_tc_list` / `attn_fwd_tc_list` (le face ea). `step` / `step_mixed` refuză un plan flash (cu mesaj pe nume).
4. **Împachetarea și rescrierile:** exact ca azi (împachetatorul, `v10_step::finish`, capul f16, `q8_train::finish_wq_dyx` (v3),
   `finish_cst`, `finish_pmax`), pe aceeași listă `qb` / `n_in` (copiile lotului și ale capului la început).
5. **ULTIMA rescriere:** `let f = flash_step::finish_flash(&mut zone, zone_va, &list, &qb, n_in, &plan, progs)?;` apoi
   `let (send, kinds) = flash_step::splice_dsum(&qo, &f)?;` (`qo` = lista lanțului pe 8 biți). `send` se trimite; `kinds` spune ce
   rulează fiecare QMD (`Fwd` / `Dsum` / `Kv` / `Dq` / `Same`) — pentru profil. Zona crește cu **12 × 0x900 B = 27 KiB** la #513.
   - **Profilul cu numele F7 (pasul 8, nou în sesiunea 441, T455):** după ce profilul are toate celelalte rescrieri (`with_q8` etc.),
     `let pr = pr.with_flash(&kinds)?;` (`kinds` = cel de la `splice_dsum`). Profilul numără atunci **toate** QMD-urile trimise
     (`pr.launches() == send.len()`), deci adunarea timpului lui `attn_dsum` la kv-ul de după el (`fa_fold`) nu mai e nevoie:
     fiecare `attn_dsum` e rândul lui (programul `attn_dsum`, eticheta kv-ului de după el), iar `attn_fwd_tc` → `attn_fwd_fa`,
     `attn_back_tile0_tc*` → `attn_back_kv_fa`, `attn_back_tile_tc16_v4` → `attn_back_tile_tc16_h16_dq`. Refuză (pe nume,
     `profil: F7 …`) dacă numerele diferă — atunci profilul vechi rămâne ca azi. Opțional; nu schimbă nimic pe placă.
   - **După** `-v5` (care schimbă doar programul din QMD-ul lui dS): F7 rescrie oricum QMD-ul întreg. Dacă `-v5` s-ar aplica după
     F7, ar pune v5 peste kv — greșit.
   - Refuzat de `finish_flash` cu zona neatinsă (verificat, T450e / T449d): `-pmax2` (cbuf-ul atenției schimbat), un plan fără
     `with_flash`, o atenție rămasă pe programele F32. De refuzat în linie (nu le-am probat cu F7): `--pas-atentie-f1`,
     `--pas-atentie-h16`, `--pas-atentie-v6`, `--pas-v10` fără `--pas-q8`. (`--pas-q8-adunare-2` nu mai e pe
     listă: probat în SIMULARE, T453 — pasul 7.)
6. **Probele care folosesc `forward_backward` / `step` pe același plan** (ex. proba atenției) refuză planul flash — nu le porniți
   cu `--pas-atentie-fa`.
7. **Cu acumularea (`--pas-q8-adunare-2`), opțional (sesiunea 439, T453, §24):** pe ambele planuri (cel normal și copia cu
   `g = acc.acc`) lista vine din `plan.step_mixed_flash_accum(Recipe::AdamW513, &adam, step, scale, N)` (în locul lui
   `step_mixed_accum` + `attn_*_list`), iar fiecare lanț primește `finish_flash` ultima + `splice_dsum`, ca la pasul 5.
   Tăietura se caută la fel (QMD-ul lansării `grad_accum::opt_start(&list)` în lista finală `send`): ambele `attn_dsum` stau
   înaintea ei, după ea doar optimizatorul. Zona flash adăugată (`+12 × 0x900`) e a fiecărei zone, deci la lanțul `acc` la adresele
   lui proprii. Restul ca în notele C-170 G3 2c / 2d (micro-lotul 0 pe lanțul `acc`, `vadd`, optimizatorul după ultimul).
   În SIMULARE (3 pași, cu și fără `-pmax`): adunare-2 pe același lot = pasul F7 obișnuit **bit cu bit**, norma exact 2 ×.
   Nu e un rând nou cerut: adunarea a costat pe placă (os-611); se leagă doar dacă vreți combinația.

## Rândurile (în aceeași pornire)

1. **martorul** = rândul os-620 neschimbat: `… --pas-q8 --pas-q8-v3 --pas-q8-v10 --pas-q8-cap --pas-q8-wq --pas-q8-wqa
   --pas-q8-cst --pas-q8-pmax --pas-atentie-v5 --date-reale --lot-513 6`;
2. același rând **+ `--pas-atentie-fa`** (la capătul grupului de pas, după `--pas-atentie-v5`);
3. rândul 2 **fără `--date-reale`**, cu `--lot-513 12` (lot 12 n-are oracol S141; se citesc doar timpul, memoria, numerele finite).

`-pmax` poate rămâne: în SIMULARE lanțul cu `-pmax` + F7 dă **aceiași biți** ca fără `-pmax` + F7 (K-5, 10 pași), deci martorul de
azi rămâne martor.

## Ce aștept (scris înainte, §13.4 / T444e; nu schimbate după)

| # | Ce | Prezis |
|---|---|---|
| F-6a | rândul 2: cele 10 pierderi **în toleranța oracolului** față de martor (`--date-reale`: verdictul OS-ului față de S141) | da |
| F-6b | atenția pe pas (profil) 14,42 → **7,7–12,2 ms**; pasul lot 6 → **63,5–68,0 ms** (+3,3…+10,6 % simb/s) | probabil spre capătul lent: `attn_back_kv_fa` are 255 registre (1 bloc pe SM; F-4 ratat, §16) |
| F-7a | arena lot 6 = **3 826,5 MiB** (± 2) | da |
| F-7b | rândul 3 (lot 12): pasul **116–125 ms**, **+12,6…+21,4 %** simb/s față de martor (125–135 % din Windows) | 35 % |

**Recalibrat înainte de os-629 (sesiunea 440, `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §25, T454; benzile de mai sus rămân și se
judecă și ele):** F-6′ atenția **9,4–13,5 ms**, pasul lot 6 **65,3–69,4 ms**; pe program `attn_fwd_fa` 1,99–2,94, `attn_dsum`
0,35–0,51, `attn_back_kv_fa` 5,22–8,09, trecerea dQ 1,85–2,00 ms; F-7′ lot 12 **119,6–127,9 ms** (+10,0…+17,6 %). **Pentru OS, o
rugăminte mică:** în profilul rândului 2 să apară numele noi ale celor 4 programe (nu etichetele vechi), ca să se poată judeca pe
program; dacă nu se poate fără muncă, ajunge ordinea lansărilor. **Acum se poate cu un rând:** `StepProfile::with_flash` (pasul 5,
sesiunea 441).

**Regula de citire (scrisă înainte, §13.4):** pierderile în afara toleranței → F nu intră, oricât de repede ar fi. Câștig ≥ 1,0 ms la
lot 6 → F devine implicit sub `--pas-q8`; 0,3–1,0 ms → doar pentru lotul mare; sub 0,3 → contează doar lot 12 față de lot 6.
Dacă rândul 2 refuză ceva, motivul pe nume ajunge (`pas-flash: …`).

## Ce s-a probat în SIMULARE (T449, T450 — modele mici, nu #513 întreg)

- Fiecare din cele 4 programe = oracolul `gpu_compute::attn_flash` **bit cu bit** (T442, T445–T447); toată atenția F7 în 4 lansări
  = oracolul (T447c).
- Pasul mixt cu F7 (T449) și **pasul pe 8 biți al OS-ului cu F7** (T450, capul v10 + f16, wqa, cst, cu și fără `-pmax`): att, lse, D
  = oracolul bit cu bit pe fiecare strat; ce e înaintea atenției = pasul de azi bit cu bit; pe 10 pași F7 stă în familia pasurilor
  legitime (față de atenția F32: norma 1,56 ×, greutățile 0,88 ×, pierderea 1,9e-4 relativ).
- Lista #513 lot 6 (T449a, CALCUL): 12 × (fa, dsum, kv, dQ), +12 lansări, zona +27 648 B.
- **`--lot-prin-ram` cu F7: probat în SIMULARE (T451, sesiunea 437, §22):** cu copiile lotului în față (numărate în `n_in`, ca la
  rescrierile pe 8 biți) și cele ale rezultatelor la capăt, F7 dă **aceiași biți** ca fără RAM pe 10 pași (cu și fără `-pmax`),
  iar rezultatele citite din RAM = ale arenei. Un `n_in` greșit (0) e refuzat, zona neatinsă. Nimic nou de cerut OS-ului.
- **Acumularea loturilor cu F7: probată în SIMULARE (T453, sesiunea 439, §24)** — vezi pasul 7.
- **Neprobat:** orice pe placă.

## Ce e nou pentru placă

4 programe (mai sus), nerulate pe placă; arena mai mică; 12 lansări în plus pe pas. Nimic în registre, nimic în firmware.

## Sesiunea 443 (8 dec ~08:17): primul rând F7 citit — NU devine implicit (încă)

Rândul 2 (os-630, 07:56): **63,907 ms pe pas, 48 069 simb/s** (martorul 70,334 ms), atenția 8,04 ms; arena 3 827 MiB — totul în
benzi sau mai bine. **Dar** pierderile față de martor ies la limită din toleranța 1e-3 scrisă înainte (pasul 8: 1,31e-3; pasul 7:
1,04e-3), iar regula §13.4 (1) spune: atunci F nu intră, oricât de rapid. Deci: **nimic de schimbat în OS** — `--pas-atentie-fa`
rămâne opțiune oprită implicit, martorul rămâne cel de azi. Rândul 3 (lot 12) e binevenit când vine (informație pentru F-7 / F-7′).
Dacă Adrian alege varianta B din `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §27 (perechea legitimă pe pasul pe 8 biți), o să vă rugăm
printr-o notă nouă un rând de martor cu altă rotunjire a atenției; până atunci, nicio cerere.
