# C-210, COADA nr. 41 — probele L-3 pe placă (26 dec 04:08–04:48): închiderea G4 și răspunsul la întrebarea centrului

Sesiunea 515 (26 dec 2026, cloud, fără placă). Ordinul: nota centrului 26 dec 05:06 la C-210 („ÎNTREBARE pentru Cyber-GPU și revizii: în
raportul L3-B nu apare rândul `check … DA` și nici `liber dupa arena` — e fiindcă rularea s-a oprit la NaN sau lipsește verificarea pe drumul
reluat?”). Rezultatul: `rezultate/2026-12-26-workstation-l3/REZULTAT.md` (hub, MĂSURAT de centru); rapoartele brute
`rezultate/os-automat/2026-12-26/ciclu-auto-20261226-0418` (martorul), `-0429` (R-3 pe bucăți), `-0447` (L3-B).

**Etichete:** MĂSURAT = scris de placă / citit de centru; CITIT = cod OS citit de noi (`cyber-universe`, commit-ul probei `dec23d7` =
`cand-834i`); DEDUS = socoteală din cele două. Nimic de aici nu a rulat din nou; nicio cifră nouă de pe placă.

## 1. Răspunsul (pe scurt)

**Lipsa e firească: rularea s-a oprit la NaN, iar cele două rânduri se scriu doar la capătul rulării. Verificarea însăși a rulat pe drumul
reluat (pe lista pasului 88.001) și a trecut** — altfel rândul nu ar fi trimis niciun pas.

## 2. De unde știm (CITIT pe `dec23d7`, `kernel/src/drivers/gpu_i14.rs`)

1. **Unde se face verificarea.** În `prepare` (pregătirea listei unui pas), `dead_now = dead_on && k < start + (1 sau 2)` (r. 19635), iar
   `start = resume.done` (r. 18444) = **88.000** la o rulare reluată (R25-1, comentariul de la r. 18871: „pasul 1” = primul pas al ACESTEI
   rulări). Deci `dead_zones::check` rulează pe lista finală a pasului **88.001** (și a locului 2 de lot, dacă e cerut), înainte de orice trimitere.
2. **Ce face un refuz.** Un `check` care pică pe prima listă întoarce eroarea `antrenare-513: NU A RULAT: R-3: dead_zones::check a refuzat
   lista; nimic trimis` (la a doua: `OPRIT: R-3 …`). În L3-B nu apare niciun `NU A RULAT`, `R-3 REFUZAT` sau `OPRIT: R-3` (0 potriviri în
   `-0447`), iar pașii 88.001–90.289 au rulat → **verificarea a trecut** (DEDUS). Fereastra fără pagini se probează tot acolo (aceeași cale).
3. **Unde se scrie rândul.** `check … DA (liber dupa arena … MiB; … dead_zones::check: DA)` se adaugă abia în blocul rezumatului, **după
   bucla pașilor** (r. 21493). La un pas care nu e număr, bucla pune `stopped` (r. 20658) și iese (`return Ok(())`, r. 20715, după rândurile
   `unde e primul nefinit` și `nefinit (pasul 90290)`, care apar în raport); apoi `if let Some(why) = &stopped` (r. 21250) scrie
   `…; proba oprita, fara reincercare` (rândul 1240 din `-0447`) și `NU A TERMINAT`, și **iese din funcție** (r. 21257) → rezumatul nu se mai scrie.
4. **Martorul acestei explicații (MĂSURAT):** rândul `greutati o data (--greutati-o-data …)` stă în același bloc al rezumatului. Rândul L3-B
   are `--greutati-o-data`, iar rândul lipsește și el din `-0447` (0 potriviri), deși apare în `-0418` și `-0429` (câte 1). Același
   lucru lipsește din același motiv.

**Ce rămâne neprobat:** cifra `liber dupa arena` pe faza a doua (−228 MiB e socotit din plan, rândul de la r. 216 al raportului) — nu
s-a scris niciun număr de VRAM liber pe faza a doua. Se vede la prima rulare cu `--fara-zone-moarte` pe faza a doua care ajunge la capăt
(sau cu schimbarea de mai jos).

## 3. Propunerea pentru OS (cod OS, nota `integration/cyber-universe/C-210_L3_check_la_NaN.md`)

Rândul R-3 (și „greutăți o dată”) se scrie **imediat după verificarea primei liste**, nu la capăt — sau se scrie și pe drumul `return Ok(())`
al opririi la NaN / `Stop` al pazei. Motiv: proba scurtă cerută acum (rândul nopții cu economiile + paza în forma de noapte, ≤ 26.000 de pași
sau `--nefinit-unde`) se poate opri la fel înainte de capăt, și atunci iar nu se vede nimic. Nu schimbă nimic din ce se trimite la placă.

## 4. G4 al probei pazei (`docs/C-210_GARDA_PROBA_VERDICT.md`, regula din 25 dec 08:10, `935645f`, neschimbată)

Regula G4: „0 puncte scrise + `sha256 e01eb2b4…` al punctului 88.000 **la capăt**”. La proba pazei (02:53) partea „0 puncte” era DA, a doua
citire nu rulase. Probele L-3 (04:08) au citit `punct.ck` (pasul 88000) cu `sha256 e01eb2b4f55cdf0f4742b96915f6f1e6f843b75ad76dbd164c2d8a35794fde9a`
**la ambele citiri** (MĂSURAT, citit de centru), iar între proba pazei și L-3 nu a rulat nimic care să scrie acolo (L3-A pe alt rând, L3-B
`puncte de control scrise: 0`). → **G4 DA.** Verdictul întreg al probei pazei: **G1 DA, G2 NU, G3 DA, G4 DA.**

**Greșeală a mea, de corectat la citire:** în `verdict_C-210_reluare_P123.md` (hub, sesiunea 512) am scris sfârșitul sumei „…5fde9a”;
suma întreagă (aceeași în toate cele 10 rezultate din hub) se termină în **„…94fde9a”**. E o greșeală de copiere a prescurtării, nu altă sumă.

## 5. R3b (propunerea mea din nota L-3, 25 dec, `9f871de`)

R3b cerea **o singură** rulare nouă care trece de la bucăți la simboluri. L-3 a rulat altă formă (L3-A bucăți separat, L3-B faza a doua
reluată din 88.000), deci R3b rămâne **NEDECIS** în forma ei; nu o judec pe alte rânduri. Ce se vede: pe bucăți −57,0 MiB și `check` DA
(1 949 QMD, 4 tăcute) — cum prezisese L3-1 (57,0005 MiB); pe faza a doua −228,0 MiB anunțat, `check` trecut (DEDUS, §2), cifra VRAM nescrisă.
Cele 4 tăcute pe bucăți (nu 1, ca în T522 la MINI) = câte una pe micro-lot la n = 4 — se potrivește cu `xent_ko16` o dată pe micro-lot (DEDUS).
