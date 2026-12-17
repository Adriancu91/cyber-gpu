# C-198 pasul 1.9, partea Cyber-GPU — loturile pe bucăți prin RAM și două locuri de lot (sesiunea 469, 17 dec 2026)

Cerut de OS (P6-519, pasul 2; `stare/cyber-universe.md`, 17 dec 10:55): faza „pe bucăți” a lui Kronos (K = 4) nu putea folosi drumul
rapid al lotului, fiindcă `batch_ram::via_ram` și `Plan::with_batch_slots` refuză planul pe bucăți. **Doar SIMULARE.** Pe placă, faza cere
„da” separat al lui Adrian (4 programe noi pentru placă: `emb_fwd_k`, `xent_k`, `emb_back_k`, `xent_ko16`).

## 1. Ce se adaugă (nimic schimbat, nimic redenumit)

- `Plan::with_batch_slots_patches()` — al doilea loc de lot pentru o arenă rezidentă pe bucăți; apoi `slot(0 / 1)`, `rebatch_patches`,
  `slot_uploads` ca până acum. `with_batch_slots` refuză mai departe planul pe bucăți (T425a rămâne neschimbat).
- `batch_ram::via_ram_patches(plan, ferestre, zona)` — perechea lui `via_ram`; întoarce același `ViaRam`, deci `pack_via_ram`,
  `pack_mixed_fast_via_ram_*`, `extra_launches` și `results` merg fără nicio schimbare.

De știut: la bucăți `tgt` = `tok` (o singură zonă de (n + 1) × K × lot simboluri) și sunt **4** copii la intrare, nu 5; rezultatele: 2.

## 2. Predicțiile (scrise înainte de cod)

| # | Predicția | Testul |
|---|---|---|
| Z1 | 4 copii la intrare + 2 la ieșire = 6 lansări în plus (7 la simboluri); octeții din zona de tranzit = `batch_uploads_patches`; refuzurile: plan pe simboluri, plan nerezident, alte ferestre, zonă nealiniată | T485a |
| Z2 | MIC, K = 4, 6 loturi (între ele cel cu locul plin și cel cu 3 simboluri): prin RAM = prin fereastră **bit cu bit** (pierderi, normă, w, m, v) | T485b |
| Z3 | două locuri, lotul următor scris la mijlocul pasului curent = un loc, pas cu pas, **bit cu bit**; greșeala plantată (aceeași ordine, un singur loc) dă alte cifre | T485c |
| Z4 | forma OS-ului, 4 micro-loturi diferite pe pas, fiecare pe zona lui și prin RAM, totul într-o singură trimitere = drumul lui T426 (o zonă, prin fereastră, pe rând) **bit cu bit** | T485d |
| Z5 | CALCUL, forma #513 (lot 6, n = 128, K = 4): zona de tranzit și al doilea loc sunt mai mici decât cele de la simboluri (6 × 512), deci încap în bucățile pe care OS-ul le are deja | T485e |
| Z6 | lanțul OS pe 8 biți (`cap + -wqa -cst -pmax`), MINI, K = 4, pe locul 1 și prin RAM = același lanț cu lotul scris direct, **bit cu bit** | T485f |
| Z7 | nimic nou pentru placă: niciun program, niciun registru, nicio metodă nouă | citirea diferenței |

Regula: o singură diferență de bit la Z2, Z3 (cele două locuri), Z4 sau Z6 = partea nu se predă.

## 3. Rezultatele (sesiunea 469) — doar SIMULARE și CALCUL, nimic rulat pe RTX 3070 Ti

| # | Rezultat | Verdict |
|---|---|---|
| Z1 | 4 + 2 copii; octeții = `batch_uploads_patches`; toate refuzurile; locul 1 după arenă, zonele separate, w / g / m / v neschimbate | **PASS** |
| Z2 | 6 loturi prin RAM = prin fereastră bit cu bit (pierderi, normă, w, m, v); zonele lotului din arenă umplute dinainte cu 0xff, ca o copie lipsă să se vadă | **PASS (SIMULARE)** |
| Z3 | două locuri (prin fereastră și prin RAM) = un loc, bit cu bit; un singur loc în ordinea paralelă: prins | **PASS (SIMULARE)** |
| Z4 | 4 micro-loturi diferite, zone proprii, prin RAM, o singură trimitere = pe rând prin fereastră, bit cu bit (3 pași) | **PASS (SIMULARE)** |
| Z5 | #513, lot 6, cazul cel mai lung: zona de tranzit **52 992 B** (simboluri: 74 240 B); al doilea loc 54 528 B (76 032 B); 4 micro-loturi 212 736 B (307 712 B) | CONFIRMATĂ (CALCUL) |
| Z6 | lanțul OS pe 8 biți, K = 4, două locuri + RAM = un loc, scris direct: bit cu bit (pierderi 9,7186 / 9,7213 / 9,7386; w, m, v: 0 diferențe) | **PASS (SIMULARE)** |
| Z7 | două funcții noi în bibliotecă (și `via_ram` împărțit în două, fără altă schimbare: T209 trece); niciun program, registru sau metodă nouă | CONFIRMATĂ |

**Ce nu spune:** cât câștigă pe placă (modelul nu are timp real) și adunarea cu 4 micro-loturi pe lanțul de 8 biți prin RAM pe bucăți
(Z4 e pe pasul F32; pe 8 biți, adunarea pe bucăți e probată de T430 cu lotul scris direct, iar drumul prin RAM de T485f).

## 4. Proba D pe `cand-739c` (17 dec, 10:33–11:24): verdictul jurnalului (MĂSURAT)

Regula scrisă înainte (`integration/cyber-universe/C-201_jurnalul_de_361_MB.md` §5): pe o rulare 6 × 4, `N ≤ 2 000 000` = reparația merge.
Rândul: `copiat pe stick pentru trimite: /usb/raport/gpu-jurnal-560.txt (777707 octeti)`. **N = 777 707 → DA** (predicția: DA 90 %).
Înainte: 5 036 161 la aceiași 400 de pași. Fișierul e întreg (sub pragul de la care OS-ul taie mijlocul), deci cifra arată chiar jurnalul.
Partea care mai rămâne de văzut la 1.7: capătul unei nopți întregi (N3).

**Observație pentru OS (verdictul 3.2 e al lui):** rularea de 8000 de pași **nu a continuat de la pasul 400**. Antetul `== RELUARE … pasul 400 din
8000 ==` vine din `reluare::decide`, care citește doar pasul punctului de pe disc; antrenarea a refuzat apoi punctul, cum trebuia:
`pornesc de la pasul 1 (punctul de pe disc e al altui rand (… pasi 400; … adunare 4 …))`. Deci greutățile nu s-au amestecat, dar reluarea
după o pană nu s-a văzut încă: proba e „oprită înaintea primului punct”, adică INTRERUPT + repetare după textul cererii lor.
