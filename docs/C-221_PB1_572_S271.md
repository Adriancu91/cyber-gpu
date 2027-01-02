# C-221 (D) — PB-1: ce face regula când lipsește o cifră (`e25-revizie-motor` `PB1-572-S271.md` §3), sesiunea 573, 2 ian 2027

**De unde vine:** `stare/e25-revizie-motor.md` (sesiunea 90, 2 ian 02:28): „PREDARE → cyber-gpu (prin centru): `PB1-572-S271.md`
§3 (R90-1, R90-2, R90-3) — de hotărât înaintea cifrelor PB-1”.

**Doar o regulă în cod și teste (T573, CALCUL).** Nimic pe placă, nimic simulat. Nicio cifră PB-1 nu există încă, deci regula se
poate întregi acum. **Pragurile nu se schimbă** (0,15 %; [0,90; 1,10]; 0 valori nefinite) și **nici predicțiile** (a noastră din
571 §5, a reviziei din `N2-RAND2` §5). Se schimbă doar ce se întâmplă când o cifră lipsește sau nu e un număr.

## 1. Cele trei găuri: primite, toate trei
Am refăcut tabelul reviziei (§3) pe codul de la `54e7f80`: cele cinci rânduri ieșeau cum scrie revizia (sigur, T573-4 le reia).

- **R90-1 (luat):** martorul pozitiv C era socotit „văzut de măsură” și când mediana lui `v_C / v_f32` lipsea sau era NaN
  (`pb1b_ok` e fals atunci, iar pasul 2 citea „fals” ca „C a picat”). Acum C contează ca văzut **doar** cu o mediană citită,
  finită și în afara [0,90; 1,10]. Lipsă / NaN / ±inf → **NEDECIS**, motiv nou `Why::ControlUnread`, textul
  „NEDECIS (v la C necitit: nu s-a aratat ca masura vede)”.
- **R90-2 (luat):** o pierdere nefinită nu mai e „a tuturor”. La **M** → NEDECIS (ca înainte, `BadLoss`, textul acum
  „pierderea martorului M nefinita”); la **B sau B′** → **NU** (PB-1c, `Why::NonFinite`, textul
  „NU (PB-1c: valori sau pierdere nefinite la B sau B')”); la **C** pierderea nu se citește (pasul 2 citește doar mediana lui C).
- **R90-3 (luat, cum a propus revizia):** B sau B′ fără mediană citită (lipsă / NaN / inf), dar fără valori nefinite → **NEDECIS**,
  motiv nou `Why::VUnread`, textul „NEDECIS (v la B sau B' necitit: PB-1b nemasurat)”. Înainte ieșea NU „v a plecat” — ales
  dinadins în 570, dar spunea ceva ce nu s-a măsurat. Un braț cu valori nefinite rămâne NU (PB-1c vine înaintea citirii lui v).

**Unde ne-am abătut de la propunere (varianta mai strictă):** revizia scria „probabil: C divergent = C a picat, proba valabilă”.
Noi cerem și atunci **mediana citită**: dacă C a divergent, dar v-ul lui se citește în afara benzii, proba e valabilă (T573-1); dacă
C a divergent și v-ul nu se citește, **NEDECIS**. Motivul: C e acolo ca să arate că **măsura v** (PB-1b) vede brațul stricat; o
pierdere care explodează arată că brațul s-a stricat, nu că măsura v vede. Costul: în cazul rar în care C diverge fără v citit,
~97 min de placă dau NEDECIS. Revizia poate contesta; se hotărăște înaintea cifrelor.

## 2. Regula întreagă PB-1 (după 573)
1. toate brațele 4.000 de pași; pierderea lui M finită și pozitivă — altfel NEDECIS;
1b. M fără valori nefinite — altfel NEDECIS (R89-3);
2. mediana lui C citită și finită — altfel NEDECIS (R90-1); în afara [0,90; 1,10] — altfel NEDECIS (măsura nu vede);
3. PB-1c la B și B′ (zero nefinite, pierdere finită) — altfel NU (R90-2); mediana citită la B și B′ — altfel NEDECIS (R90-3);
   PB-1b la B și B′ — altfel NU;
4. paza a refăcut la fel în M, B, B′ — altfel NEDECIS;
5. |d(B) − d(B′)| ≤ 0,15 % — altfel NEDECIS;
6. |d(B)| ≤ 0,15 % → TRECE, altfel NU.

## 3. Compatibilitatea
Prin adăugare: două variante noi în `Why` (`ControlUnread`, `VUnread`), două funcții private. Semnăturile `judge`, `text`, `Arm`,
`Pb1Arms` neschimbate. Se schimbă, dinadins, **verdictul** în cele cinci cazuri de mai sus și **două texte** (`BadLoss`, `NonFinite`),
ca să spună ce s-a măsurat. Nimeni din afara bibliotecii nu citește încă aceste texte (căutat în repo). Un test vechi (T571-3, B fără v
→ NU) e îndreptat dinadins la NEDECIS, cu comentariu.

## 4. Teste
T573 (CALCUL) 4 / 4: T573-1 C necitit (None, NaN, ±inf) → NEDECIS, C divergent cu v citit → TRECE, fără v → NEDECIS, marginea 0,90
înăuntru; T573-2 pierderea nefinită la B / B′ → NU, la M → NEDECIS, la C necitită, „incomplet” tot primul; T573-3 B / B′ fără v →
NEDECIS, cu nefinite → NU, v citit în afara benzii → NU; T573-4 tabelul reviziei rând cu rând + cazurile care erau bune rămân la fel.
T571 3 / 3, T572 2 / 2, `nvidia-ga104 --lib` 635 / 635; fmt, clippy `-D warnings`, no_std pe tot spațiul de lucru trec local.
Pe placă: nimic nou. Proba rămâne la comanda rândului 3 (C-221), ~97 min, după forma OS „start din punct, încălzire 200, rată fixă”.
