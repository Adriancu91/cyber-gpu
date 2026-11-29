# C-168 p.3 — unde se duce timpul înmulțirii: proba de diagnostic „trei programe-martor” (P3l): planul și predicțiile

Sesiunea Cyber-GPU 301, 29 nov 2026, în cloud, fără placă. Scris **înainte de cod** și înainte de rezultatul probei
`--mm-tc-100k` (P3j, os-521, pornită pe placă la 07:09). Răspunde cererii centrului de comandă din 29 nov 04:10 (`COMENZI.md`,
C-168): „înainte de un v10, o măsurătoare care să arate unde se duce timpul (ocupare cu 128–168 registre, conflicte în memoria
comună, așteptarea încărcărilor), cu prezicere scrisă înainte”.

## 1. Ce știm și ce nu

- MĂSURAT (os-500 … os-517): toate înmulțirile pe circuitele tensoriale stau între 18,6 și 22,2 TFLOP/s, oricare ar fi blocul
  (128×128 sau 128×64), felia K (16 sau 32), numărul de instrucțiuni întregi (v9: de ~6 ori mai puține) sau ordinea citirilor.
- P3j (în curs) desparte **ocuparea**: aceleași programe v9 cu 8 sau 12–16 grupuri de fire pe SM.
- Nu știm cât din fiecare felie K e: (a) **așteptarea citirilor din memoria plăcii** (operanzii sunt f32 = 4 octeți pe valoare,
  dublu față de f16; v8n și v9n trag ~0,9–1,0 TB/s din L2 — CALCUL pe octeții citiți și timpii măsurați), (b) **conversia
  f32 → f16 și scrierea în memoria comună**, (c) **citirile `ldsm`** din memoria comună, (d) **circuitele tensoriale** însele
  (cu bariera de la capătul feliei). Din cloud nu se vede ce așteaptă firele; nu avem contoare de performanță.

## 2. Proba: același `mm_tc_v9n_nt`, cu câte o bucată scoasă (doar timp; biții NU se judecă)

Trei programe noi din **aceeași sursă** `tools/nak/mm_tc_v9.comp` (cu `-DV9N -DOPB_T` ca `mm_tc_v9n_nt`), fiecare cu încă un
`-D`; programul obișnuit (fără `-DDIAG_…`) iese **octet cu octet** cum era (suma SHA-256 verificată la recompilare).

| Program | Ce rămâne în bucla K | Ce dispare față de `v9n_nt` |
|---|---|---|
| `mm_tc_v9n_nt` (martorul) | citiri din memoria plăcii + conversie + scriere în memoria comună + `ldsm` + `hmma` + barieră | — |
| `mm_tc_d1_noldg` | conversie + scriere în memoria comună + `ldsm` + `hmma` + barieră | citirile din memoria plăcii (valorile citite o dată la început; pe felie doar o adunare f32 cu numărul feliei, ca să nu poată fi scoasă conversia din buclă) |
| `mm_tc_d2_nosts` | `ldsm` + `hmma` + barieră | și conversia + scrierea în memoria comună (bucla citește mereu treapta 0, scrisă la început) |
| `mm_tc_d3_hmma` | `hmma` + barieră | și `ldsm` (fragmentele citite o dată, înaintea buclei) |

Toate: aceeași grilă, același bloc (128 de fire), aceeași memorie comună (30 720 B), același număr de `hmma` pe felie (32 pe grup
de fire), aceleași scrieri ale lui C la capăt (rezultatul e **greșit** — doar timpul contează). Citesc și scriu **numai** în
interiorul matricelor A, B, C (citirile la început = adresele primei felii, valide; nicio adresă nouă). Registrele: verificate pe
listare să nu schimbe ocuparea (≤ 168 pe fir → aceleași blocuri pe SM ca `v9n_nt`, la ambele trepte).

## 3. Predicțiile (scrise înainte de cod și înainte de P3j)

Forma: qkv-513 (ca la os-517; v9n_nt @64k = 1,135 ms). Procentele = cât de sigur sunt.

| # | Ce | Prezis | Sigur |
|---|---|---|---|
| E0 | CALCUL pe listare: d1 fără `ldg` în buclă; d2 fără `ldg`, fără `f2fp`/`sts` în buclă; d3 doar `hmma` + barieră în buclă; registrele ≤ 168 la toate; programul obișnuit = aceeași sumă SHA-256 | 90 % |
| E1 | placa: toate trei rulează fără eroare și fără blocaj, la @64k (și @100k dacă Z4 din P3j a ieșit) | 90 % |
| E2 | **d1 față de martor: −15…−35 %** (așteptarea citirilor f32 e cea mai mare bucată) | 50 % |
| E3 | d2 față de d1: −5…−20 % (conversia + scrierea) | 45 % |
| E4 | d3 ≤ 0,57 ms (≥ ×2 față de martor, ≥ 38 TFLOP/s echivalent): circuitele tensoriale nu sunt plafonul | 50 % |

Cum se citește (regula scrisă acum, ca să nu potrivim explicația după cifre):
- **d1 mult mai rapid (E2)** → frâna e drumul operanzilor din memoria plăcii: v10 = operanzi **f16 în memoria plăcii** (jumătate
  din octeți, fără conversie în buclă) și/sau mai multe trepte de citire înainte; P3j la 100 KiB ajută doar dacă și martorul câștigă.
- **d1 ≈ martor, d2 mult mai rapid (E3 mare)** → frâna e conversia + scrierea în memoria comună: același leac f16 (conversia o dată,
  la scrierea operanzilor în pas), fără trepte noi.
- **d1 ≈ d2 ≈ martor, d3 mult mai rapid** → frâna e `ldsm` → `hmma` (latența citirilor din memoria comună sau conflictele):
  fragmente citite cu o felie înainte (dublu în registre), nu operanzi f16.
- **d3 ≈ martor** (sub −10 %) → nici memoria, nici citirile: circuitele tensoriale cu doar 8 grupuri pe SM / ordinea `hmma`
  sunt plafonul; atunci P3j (ocuparea) e singurul răspuns, iar v10 ar însemna mai multe acumulatoare independente pe grup.
- Același set și la @100k (dacă Z4 a ieșit): diferența d-uri @64k față de @100k arată cât ascunde ocuparea din fiecare bucată.

## 4. Ce e nou pentru placă
Trei programe noi (aceleași instrucțiuni ca `mm_tc_v9n_nt`, cu bucăți scoase). Nicio scriere în registrele plăcii, niciun firmware,
nicio valoare nouă în QMD (treptele 64 KiB și, după Z4, 100 KiB). Nimic legat în pas; nimic schimbat în interfața crate-urilor
(doar adăugări: modulul `nvidia_ga104::mm_tc_diag`).

## 5. Rezultatul — E0 (sesiunea 301, CALCUL pe listări + SIMULARE); E1–E4 așteaptă placa

**Ce s-a schimbat față de §2 la scrierea codului (înainte de orice cifră de pe placă; predicțiile din §3 rămân neschimbate).**
Prima variantă din §2 (bucăți **scoase** din sursă) a ieșit proastă pe listarea NAK: fără citiri / fără scrieri, compilatorul a
reîmpărțit registrele și a mutat acumulatoarele prin același grup de registre în jurul fiecărui `hmma` (d2: 323 de `mov` în buclă
față de 18 la martor; d1: 208 registre → altă ocupare). Timpii ar fi măsurat compilatorul, nu bucățile. Am schimbat metoda: codul
buclei rămâne **instrucțiune cu instrucțiune** al martorului, iar bucata e făcută **inertă la rulare** cu o valoare pe care
compilatorul n-o poate ști (`dz = m / (m + 1)` = 0):

| Program | Cum | Instrucțiuni care rulează pe felie | Ce lipsește la rulare față de martor |
|---|---|---|---|
| `mm_tc_v9n_nt` (martorul) | neschimbat (aceeași sumă SHA-256 la recompilare) | 205 | — |
| `mm_tc_d1_l1` | pasul K înmulțit cu `dz` → fiecare felie recitește prima felie (din L1) | 205 (bucla = a martorului, aceleași operații în aceeași ordine) | citirile din L2 / memoria plăcii (rămân cele din L1) |
| `mm_tc_d2_nosts` | + conversia și scrierea în memoria comună în spatele `if (dz != 0)`; prima felie scrisă în ambele trepte înainte de buclă | 156 | + 24 `f2fp`, 24 `st.shared` |
| `mm_tc_d3_noldg` | + citirile în spatele aceluiași test | 97 (32 `hmma`, 16 `ldsm`, bariera, contorul) | + 12 citiri `ld.global.b128` și adresele lor |

Deci față de §2: „d1 fără citiri” a devenit „d1 citiri doar din L1” (rămân instrucțiunile de citire, dispare drumul lung), iar
fostul „d3 doar `hmma`” nu se poate face curat (fără `ldsm`, NAK mută iar acumulatoarele) → noul d3 = `ldsm` + `hmma` + barieră.
Citirea din §3 rămâne: E2 = martor față de d1, E3 = d1 față de d2, E4 = d3.

| # | Rezultat | Stare |
|---|---|---|
| E0 | toate trei: 160 de registre (= martorul → aceleași blocuri pe SM la 64 și 100 KiB, `mm_tc_diag::tests`), 30 720 B memorie comună, 0 spill; bucla conține toate operațiile martorului; pe drumul care rulează: 205 / 156 / 97 de instrucțiuni, mereu 32 `hmma` + 16 `ldsm` + 1 barieră + 18 `mov` (nicio mutare în plus a acumulatoarelor); programul obișnuit `mm_tc_v9n_nt` iese cu aceeași sumă SHA-256 (`a301ef69…`) și SPIR-V-ul celor șase v9 e identic octet cu octet | **CONFIRMAT** (CALCUL, T317a) |
| Rezultatul celor trei | același: produsul primei felii K repetate (`mm_tc_diag::tiled_operands`) = `mm_tc` pe operanzii repetați, aceiași biți, la 64 și 100 KiB, cu și fără BIAS; ≠ `mm_tc` pe operanzii reali când k > 32; refuzuri ca `v9n_nt` | **PASS în SIMULARE** (T317b, 36 de seturi) |
| E1–E4 | nota `integration/cyber-universe/C-168_P3l_diag-timp.md` | NOT TESTED (placa) |

Pe placă, verificarea că bucla a rulat întreagă: `mm_tc` pe operanzii repetați = aceiași biți ca fiecare `mm_tc_d*`.
